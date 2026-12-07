"""Rank persisted chunks with the same local encoder used during indexing."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, StrictInt, StrictStr, StringConstraints, field_validator

from .embeddings import TextEmbedder
from .metadata import MetadataStore
from .scanner import SOURCE, TEXT
from .vector_store import TextChunkStore

SUPPORTED_KINDS = ("text", "source")
SUPPORTED_EXTENSIONS = TEXT | SOURCE


def _ensure_items(value, label: str) -> list:
    if isinstance(value, list):
        if not value:
            raise ValueError(f"{label} filter list must not be empty")
        return value
    return [value]


def _normalize_projects(value) -> list[int | Path | str] | None:
    if value is None:
        return None
    normalized: list[int | Path | str] = []
    for item in _ensure_items(value, "project"):
        if type(item) is int:
            if item < 1:
                raise ValueError("project ID must be positive")
            normalized.append(item)
            continue
        if not isinstance(item, str):
            raise ValueError("project must be a positive integer ID or a project name/path")
        text = item.strip()
        if not text or "\x00" in text:
            raise ValueError("project must not be empty")
        path = Path(text)
        if ".." in path.parts or (path.drive and not path.is_absolute()):
            raise ValueError("project path must not contain '..' or drive-relative segments")
        if path.is_absolute():
            normalized.append(path)
            continue
        if text == "." or len(path.parts) != 1 or "/" in text or "\\" in text:
            raise ValueError("project name must be a single folder name or an absolute path")
        normalized.append(text)
    return normalized


def _normalize_file_types(value) -> list[str] | None:
    if value is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for item in _ensure_items(value, "file_type"):
        if not isinstance(item, str):
            raise ValueError("file_type must be a string or list of strings")
        text = item.strip().casefold()
        if not text or "\x00" in text or "/" in text or "\\" in text or any(c.isspace() for c in text):
            raise ValueError("file_type must be a valid kind or file extension")
        if text in SUPPORTED_KINDS:
            resolved = text
        else:
            ext = text if text.startswith(".") else f".{text}"
            if ext not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"unsupported file_type: {item!r}")
            resolved = ext
        if resolved not in seen:
            seen.add(resolved)
            normalized.append(resolved)
    return normalized


def _normalize_directories(value) -> list[Path | tuple[str, ...]] | None:
    if value is None:
        return None
    normalized: list[Path | tuple[str, ...]] = []
    for item in _ensure_items(value, "directory"):
        if not isinstance(item, str):
            raise ValueError("directory must be a string or list of strings")
        text = item.strip()
        if not text or "\x00" in text:
            raise ValueError("directory must not be empty")
        path = Path(text)
        if ".." in path.parts or (path.drive and not path.is_absolute()):
            raise ValueError("directory must not contain '..' or drive-relative segments")
        if os.name == "nt" and path.drive.startswith(("\\\\?", "\\\\.")):
            raise ValueError("directory must be a regular filesystem path")
        if path.is_absolute():
            normalized.append(path)
        else:
            if not path.parts:
                raise ValueError("directory must not be empty or '.'")
            normalized.append(path.parts)
    return normalized


def _build_chroma_where(file_ids: list[str] | None, file_types: list[str] | None) -> dict | None:
    clauses: list[dict] = []
    if file_ids is not None:
        clauses.append({"file_id": file_ids[0]} if len(file_ids) == 1 else {"file_id": {"$in": file_ids}})
    if file_types:
        kinds = [ft for ft in file_types if ft in SUPPORTED_KINDS]
        exts = [ft for ft in file_types if ft not in SUPPORTED_KINDS]
        type_clauses: list[dict] = []
        if kinds:
            type_clauses.append({"kind": kinds[0]} if len(kinds) == 1 else {"kind": {"$in": kinds}})
        if exts:
            type_clauses.append({"extension": exts[0]} if len(exts) == 1 else {"extension": {"$in": exts}})
        clauses.append(type_clauses[0] if len(type_clauses) == 1 else {"$or": type_clauses})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=5, ge=1, le=100, strict=True)
    offset: int = Field(default=0, ge=0, le=100_000, strict=True)
    project: StrictInt | StrictStr | list[StrictInt | StrictStr] | None = None
    file_type: StrictStr | list[StrictStr] | None = None
    directory: StrictStr | list[StrictStr] | None = None

    @field_validator("project", mode="before")
    @classmethod
    def _validate_project(cls, value):
        _normalize_projects(value)
        return value

    @field_validator("file_type", mode="before")
    @classmethod
    def _validate_file_type(cls, value):
        _normalize_file_types(value)
        return value

    @field_validator("directory", mode="before")
    @classmethod
    def _validate_directory(cls, value):
        _normalize_directories(value)
        return value


class SearchResult(BaseModel):
    file_id: str
    directory_id: int
    path: str
    relative_path: str
    kind: str
    extension: str
    modified_ns: int
    chunk_number: int
    start_char: int
    end_char: int
    snippet: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchResult]


class PaginatedSearchResponse(BaseModel):
    results: list[SearchResult]
    limit: int
    offset: int
    has_more: bool


class ProjectInfo(BaseModel):
    directory_id: int
    name: str
    path: str
    status: str
    error: str | None = None
    indexed_files: int


class ProjectsResponse(BaseModel):
    projects: list[ProjectInfo]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int


def _execute_search(request: SearchRequest, get_encoder: Callable[[], TextEmbedder],
                    catalog: MetadataStore, vectors: TextChunkStore) -> PaginatedSearchResponse:
    count = vectors.count()
    if not count:
        return PaginatedSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)
    projects = _normalize_projects(request.project)
    directories = _normalize_directories(request.directory)
    file_types = _normalize_file_types(request.file_type)
    file_ids = None
    if projects is not None or directories is not None:
        file_ids = catalog.filter_file_ids(projects=projects or (), directories=directories or ())
        if not file_ids:
            return PaginatedSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)
    where = _build_chroma_where(file_ids, file_types)
    vector = get_encoder().embed_query(request.query)
    needed = request.offset + request.limit + 1
    candidates = min(needed, count)
    while True:
        hits = vectors.search(vector, limit=candidates) if where is None else vectors.search(
            vector, limit=candidates, where=where
        )
        files = catalog.indexed_files(hit.chunk.file_id for hit in hits) if hits else {}
        results = []
        for hit in hits:
            chunk = hit.chunk
            row = files.get(chunk.file_id)
            if row is None or chunk.file.modified_ns != row["modified_ns"]:
                continue
            results.append(SearchResult(
                file_id=row["id"], directory_id=row["directory_id"],
                path=str(Path(row["root_path"]) / row["relative_path"]),
                relative_path=row["relative_path"], kind=chunk.file.kind,
                extension=chunk.file.extension, modified_ns=row["modified_ns"],
                chunk_number=chunk.chunk_number, start_char=chunk.start_char,
                end_char=chunk.end_char, snippet=chunk.text[:320],
                score=1.0 - hit.distance,
            ))
            if len(results) == needed:
                return PaginatedSearchResponse(
                    results=results[request.offset:request.offset + request.limit],
                    limit=request.limit,
                    offset=request.offset,
                    has_more=True,
                )
        if candidates >= count or len(hits) < candidates:
            return PaginatedSearchResponse(
                results=results[request.offset:request.offset + request.limit],
                limit=request.limit,
                offset=request.offset,
                has_more=False,
            )
        # Stale or unmanaged vectors can occupy the first nearest-neighbor slots.
        candidates = min(2 * candidates, count)


def search(request: SearchRequest, get_encoder: Callable[[], TextEmbedder], catalog: MetadataStore,
           vectors: TextChunkStore) -> SearchResponse:
    return SearchResponse(results=_execute_search(request, get_encoder, catalog, vectors).results)


def search_paginated(request: SearchRequest, get_encoder: Callable[[], TextEmbedder],
                     catalog: MetadataStore, vectors: TextChunkStore) -> PaginatedSearchResponse:
    return _execute_search(request, get_encoder, catalog, vectors)
