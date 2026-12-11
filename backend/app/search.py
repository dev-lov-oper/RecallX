"""Rank persisted chunks with the same local encoder used during indexing."""

import os
import re
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, StrictInt, StrictStr, StringConstraints, field_validator, model_validator

from .clip_embeddings import ClipEmbedder
from .embeddings import TextEmbedder
from .extraction_types import DocxBlock
from .files import UnsafeFilePathError, resolve_catalog_path
from .keyword_store import KeywordChunkStore, KeywordHit
from .metadata import MetadataStore
from .ranking import (
    FusionStrategy,
    HybridConfig,
    RankingConfig,
    RankingStrategy,
    apply_ranking_signals,
    fuse_results,
    group_by_file,
    rank_chunks,
)
from .scanner import IMAGE, SOURCE, TEXT
from .snippets import SnippetConfig, generate_snippet
from .vector_store import TextChunkStore
from .visual_store import VisualImageStore, VisualSearchHit

SUPPORTED_KINDS = ("text", "source", "image")
SUPPORTED_EXTENSIONS = TEXT | SOURCE | IMAGE | {".pdf", ".docx"}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def _normalize_extensions(value) -> list[str] | None:
    if value is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for item in _ensure_items(value, "extension"):
        if not isinstance(item, str):
            raise ValueError("extension must be a string or list of strings")
        text = item.strip().casefold()
        if not text or "\x00" in text or "/" in text or "\\" in text or any(c.isspace() for c in text):
            raise ValueError("extension must be a valid file extension")
        ext = text if text.startswith(".") else f".{text}"
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported extension: {item!r}")
        if ext not in seen:
            seen.add(ext)
            normalized.append(ext)
    return normalized


def _normalize_categories(value) -> list[str] | None:
    if value is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for item in _ensure_items(value, "category"):
        if not isinstance(item, str):
            raise ValueError("category must be a string or list of strings")
        text = item.strip().casefold()
        if text not in SUPPORTED_KINDS:
            raise ValueError(f"unsupported category: {item!r} (expected 'text', 'source', or 'image')")
        if text not in seen:
            seen.add(text)
            normalized.append(text)
    return normalized


def _parse_modified_timestamp(value, *, end_of_day: bool, label: str) -> int | None:
    if value is None:
        return None
    if type(value) is int:
        if value < 0:
            raise ValueError(f"{label} timestamp must be non-negative")
        return value
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO-8601 date/datetime string or nanosecond integer")
    text = value.strip()
    if not text or "\x00" in text:
        raise ValueError(f"{label} must not be empty")
    if _DATE_ONLY_RE.match(text):
        parsed_date = date.fromisoformat(text)
        dt = datetime(
            parsed_date.year, parsed_date.month, parsed_date.day,
            23 if end_of_day else 0, 59 if end_of_day else 0, 59 if end_of_day else 0,
            tzinfo=timezone.utc,
        )
        delta = dt - _EPOCH
        ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000
        if end_of_day:
            ns += 999_999_999
    else:
        iso = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        delta = dt - _EPOCH
        ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
    if ns < 0:
        raise ValueError(f"{label} must not be before 1970-01-01T00:00:00Z")
    return ns


def _build_chroma_where(
    file_ids: list[str] | None,
    file_types: list[str] | None,
    extensions: list[str] | None = None,
    categories: list[str] | None = None,
    modified_after_ns: int | None = None,
    modified_before_ns: int | None = None,
) -> dict | None:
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
    if extensions:
        clauses.append({"extension": extensions[0]} if len(extensions) == 1 else {"extension": {"$in": extensions}})
    if categories:
        clauses.append({"kind": categories[0]} if len(categories) == 1 else {"kind": {"$in": categories}})
    if modified_after_ns is not None:
        clauses.append({"modified_ns": {"$gte": modified_after_ns}})
    if modified_before_ns is not None:
        clauses.append({"modified_ns": {"$lte": modified_before_ns}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _validate_non_bool_float(value):
    if isinstance(value, bool):
        raise ValueError("numeric field must be a number, not a boolean")
    return value


class _FilterFieldsMixin(BaseModel):
    project: StrictInt | StrictStr | list[StrictInt | StrictStr] | None = None
    extension: StrictStr | list[StrictStr] | None = None
    directory: StrictStr | list[StrictStr] | None = None
    modified_after: StrictInt | StrictStr | None = None
    modified_before: StrictInt | StrictStr | None = None

    @field_validator("project", mode="before")
    @classmethod
    def _validate_project(cls, value):
        _normalize_projects(value)
        return value

    @field_validator("extension", mode="before")
    @classmethod
    def _validate_extension(cls, value):
        _normalize_extensions(value)
        return value

    @field_validator("directory", mode="before")
    @classmethod
    def _validate_directory(cls, value):
        _normalize_directories(value)
        return value

    @field_validator("modified_after", mode="before")
    @classmethod
    def _validate_modified_after(cls, value):
        _parse_modified_timestamp(value, end_of_day=False, label="modified_after")
        return value

    @field_validator("modified_before", mode="before")
    @classmethod
    def _validate_modified_before(cls, value):
        _parse_modified_timestamp(value, end_of_day=True, label="modified_before")
        return value

    @model_validator(mode="after")
    def _validate_modified_order(self):
        after_ns = _parse_modified_timestamp(self.modified_after, end_of_day=False, label="modified_after")
        before_ns = _parse_modified_timestamp(self.modified_before, end_of_day=True, label="modified_before")
        if after_ns is not None and before_ns is not None and after_ns > before_ns:
            raise ValueError("modified_after must not be later than modified_before")
        return self


class SearchRequest(_FilterFieldsMixin):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=5, ge=1, le=100, strict=True)
    offset: int = Field(default=0, ge=0, le=100_000, strict=True)
    file_type: StrictStr | list[StrictStr] | None = None
    category: StrictStr | list[StrictStr] | None = None
    group_by_file: bool = Field(default=False, strict=True)
    max_chunks_per_file: int | None = Field(default=None, ge=1, le=100, strict=True)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    ranking_strategy: RankingStrategy | None = None
    snippet_length: int = Field(default=320, ge=40, le=1000, strict=True)
    fusion_strategy: FusionStrategy = "rrf"
    rrf_k: int = Field(default=60, ge=1, le=1000, strict=True)
    semantic_weight: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    keyword_weight: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    metadata_weight: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    recency_weight: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    diversity_penalty: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    suppress_duplicates: bool = Field(default=False, strict=True)

    @field_validator(
        "min_score", "semantic_weight", "keyword_weight",
        "metadata_weight", "recency_weight", "diversity_penalty",
        mode="before",
    )
    @classmethod
    def _check_non_bool_float(cls, value):
        return _validate_non_bool_float(value)

    @field_validator("file_type", mode="before")
    @classmethod
    def _validate_file_type(cls, value):
        _normalize_file_types(value)
        return value

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value):
        _normalize_categories(value)
        return value

    @model_validator(mode="after")
    def _validate_hybrid_weights(self):
        if self.semantic_weight + self.keyword_weight <= 0.0:
            raise ValueError("semantic_weight + keyword_weight must be positive")
        return self


class VisualSearchRequest(_FilterFieldsMixin):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=5, ge=1, le=100, strict=True)
    offset: int = Field(default=0, ge=0, le=100_000, strict=True)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    deduplicate: bool = Field(default=True, strict=True)

    @field_validator("min_score", mode="before")
    @classmethod
    def _check_min_score(cls, value):
        return _validate_non_bool_float(value)


class HighlightSpan(BaseModel):
    start: int
    end: int
    text: str


class SearchResult(BaseModel):
    page_number: int | None = None
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_metadata: dict[str, str | int] | None = None
    docx_block: DocxBlock | None = None
    ocr_confidence: float | None = None
    ocr_metadata: dict[str, str | int | float] | None = None
    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    kind: str
    extension: str
    modified_ns: int
    chunk_number: int
    start_char: int
    end_char: int
    snippet: str
    highlighted_snippet: str
    highlights: list[HighlightSpan]
    snippet_start_char: int
    snippet_end_char: int
    score: float
    retrieval_sources: list[str] | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]


class PaginatedSearchResponse(BaseModel):
    results: list[SearchResult]
    limit: int
    offset: int
    has_more: bool


class FileChunkMatch(BaseModel):
    page_number: int | None = None
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_metadata: dict[str, str | int] | None = None
    docx_block: DocxBlock | None = None
    ocr_confidence: float | None = None
    ocr_metadata: dict[str, str | int | float] | None = None
    chunk_number: int
    start_char: int
    end_char: int
    snippet: str
    highlighted_snippet: str
    highlights: list[HighlightSpan]
    snippet_start_char: int
    snippet_end_char: int
    score: float
    retrieval_sources: list[str] | None = None


class FileSearchResult(BaseModel):
    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    kind: str
    extension: str
    modified_ns: int
    score: float
    matched_chunks: int
    chunks: list[FileChunkMatch]


class FileSearchResponse(BaseModel):
    results: list[FileSearchResult]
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


class VisualSearchResult(BaseModel):
    file_id: str
    directory_id: int
    project_id: int
    project: str
    path: str
    file_uri: str
    relative_path: str
    file_name: str
    kind: str
    extension: str
    format: str
    width: int
    height: int
    dimensions: str
    size_bytes: int
    modified_ns: int
    sha256: str
    duplicate_of: str | None = None
    score: float


class VisualSearchResponse(BaseModel):
    results: list[VisualSearchResult]
    limit: int
    offset: int
    has_more: bool


def _resolve_ranking_config(request: SearchRequest, *, for_files: bool,
                            ranking: RankingConfig | None = None) -> RankingConfig:
    if ranking is not None:
        return ranking
    strategy = request.ranking_strategy or ("boosted_max" if (for_files or request.group_by_file) else "max")
    return RankingConfig(
        strategy=strategy,
        min_score=request.min_score,
        max_chunks_per_file=request.max_chunks_per_file,
        metadata_weight=request.metadata_weight,
        recency_weight=request.recency_weight,
        diversity_penalty=request.diversity_penalty,
        suppress_duplicates=request.suppress_duplicates,
    )


def _row_project(row) -> str:
    explicit = row["project_name"] if "project_name" in row.keys() else None
    return explicit or Path(row["root_path"]).name or row["root_path"]


def _build_search_result(
    *,
    file_id: str,
    directory_id: int,
    project: str,
    path: str,
    relative_path: str,
    kind: str,
    extension: str,
    modified_ns: int,
    chunk_number: int,
    start_char: int,
    end_char: int,
    text: str,
    score: float,
    query: str,
    snippet_config: SnippetConfig,
    page_number: int | None,
    pdf_metadata: dict | None,
    docx_block: DocxBlock | None,
    docx_metadata: dict | None,
    retrieval_sources: list[str] | None = None,
    ocr_confidence: float | None = None,
    ocr_metadata: dict | None = None,
) -> SearchResult:
    contextual = generate_snippet(text, query, base_char=start_char, config=snippet_config)
    return SearchResult(
        docx_block=docx_block, docx_metadata=docx_metadata,
        ocr_confidence=ocr_confidence, ocr_metadata=ocr_metadata,
        page_number=page_number, pdf_metadata=pdf_metadata,
        file_id=file_id,
        directory_id=directory_id,
        project=project,
        path=path,
        relative_path=relative_path,
        kind=kind,
        extension=extension,
        modified_ns=modified_ns,
        chunk_number=chunk_number,
        start_char=start_char,
        end_char=end_char,
        snippet=contextual.text,
        highlighted_snippet=contextual.highlighted_text,
        highlights=[HighlightSpan(start=h.start, end=h.end, text=h.text) for h in contextual.highlights],
        snippet_start_char=contextual.start_char,
        snippet_end_char=contextual.end_char,
        score=score,
        retrieval_sources=retrieval_sources,
    )


def _hit_to_result(hit, row, query: str, snippet_config: SnippetConfig) -> SearchResult:
    chunk = hit.chunk
    safe_path = resolve_catalog_path(row["root_path"], row["relative_path"], require_absolute_root=False)
    return _build_search_result(
        file_id=row["id"],
        directory_id=row["directory_id"],
        project=_row_project(row),
        path=str(safe_path),
        relative_path=row["relative_path"],
        kind=chunk.file.kind,
        extension=chunk.file.extension,
        modified_ns=row["modified_ns"],
        page_number=chunk.page_number, pdf_metadata=chunk.pdf_metadata,
        docx_block=chunk.docx_block, docx_metadata=chunk.docx_metadata,
        ocr_confidence=chunk.ocr_confidence, ocr_metadata=chunk.ocr_metadata,
        chunk_number=chunk.chunk_number,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        text=chunk.text,
        score=1.0 - hit.distance,
        retrieval_sources=["semantic"],
        query=query,
        snippet_config=snippet_config,
    )


def _keyword_hit_to_result(hit: KeywordHit, query: str, snippet_config: SnippetConfig) -> SearchResult:
    safe_path = resolve_catalog_path(hit.root_path, hit.relative_path, require_absolute_root=False)
    return _build_search_result(
        file_id=hit.file_id,
        directory_id=hit.directory_id,
        project=hit.project,
        path=str(safe_path),
        relative_path=hit.relative_path,
        kind=hit.kind,
        extension=hit.extension,
        modified_ns=hit.modified_ns,
        docx_block=hit.docx_block, docx_metadata=hit.docx_metadata,
        ocr_confidence=hit.ocr_confidence, ocr_metadata=hit.ocr_metadata,
        page_number=hit.page_number, pdf_metadata=hit.pdf_metadata,
        chunk_number=hit.chunk_number,
        start_char=hit.start_char,
        end_char=hit.end_char,
        text=hit.text,
        score=hit.score,
        retrieval_sources=["keyword"],
        query=query,
        snippet_config=snippet_config,
    )


def _resolve_filters(request: SearchRequest, catalog: MetadataStore) -> tuple[bool, dict]:
    projects = _normalize_projects(request.project)
    directories = _normalize_directories(request.directory)
    file_types = _normalize_file_types(request.file_type)
    extensions = _normalize_extensions(request.extension)
    categories = _normalize_categories(request.category)
    modified_after_ns = _parse_modified_timestamp(request.modified_after, end_of_day=False, label="modified_after")
    modified_before_ns = _parse_modified_timestamp(request.modified_before, end_of_day=True, label="modified_before")
    file_ids = None
    if projects is not None or directories is not None:
        file_ids = catalog.filter_file_ids(projects=projects or (), directories=directories or ())
        if not file_ids:
            return True, {}
    return False, {
        "file_ids": file_ids,
        "file_types": file_types,
        "extensions": extensions,
        "categories": categories,
        "modified_after_ns": modified_after_ns,
        "modified_before_ns": modified_before_ns,
    }


def _below_min_score(hits: list, min_score: float | None) -> bool:
    if min_score is None or not hits:
        return False
    sorted_by_distance = all(hits[i].distance <= hits[i + 1].distance for i in range(len(hits) - 1))
    return sorted_by_distance and (1.0 - hits[-1].distance) < min_score


def _rank_batch(raw_results: list, config: RankingConfig, *, for_files: bool, group_files: bool,
                query: str = "") -> list:
    scored = apply_ranking_signals(raw_results, query, config) if query else raw_results
    if for_files:
        return group_by_file(scored, config)
    return rank_chunks(scored, config, group_files=group_files)


def _should_stop_batch(ranked: list, *, needed: int, need_file_pool: bool,
                       config: RankingConfig, fetch_limit: int, count: int,
                       hits_count: int, min_score_cutoff: bool) -> bool:
    enough = (
        len(ranked) >= needed
        and not (need_file_pool and config.strategy != "max" and fetch_limit < count and hits_count == fetch_limit)
    )
    return enough or fetch_limit >= count or hits_count < fetch_limit or min_score_cutoff


def _collect_ranked_results(request: SearchRequest, get_encoder: Callable[[], TextEmbedder],
                            catalog: MetadataStore, vectors: TextChunkStore, *,
                            config: RankingConfig, snippet_config: SnippetConfig,
                            for_files: bool, needed_override: int | None = None,
                            resolved_filters: tuple[bool, dict] | None = None) -> list:
    count = vectors.count()
    if not count:
        return []
    early_empty, filter_args = resolved_filters if resolved_filters is not None else _resolve_filters(request, catalog)
    if early_empty:
        return []
    where = _build_chroma_where(**filter_args)
    vector = get_encoder().embed_query(request.query)
    needed = needed_override or (request.offset + request.limit + 1)
    need_file_pool = (needed_override is None) and (
        for_files or request.group_by_file or config.max_chunks_per_file is not None
    )
    initial = max(needed * 4, 20) if need_file_pool else needed
    candidates = min(initial, count)
    while True:
        hits = vectors.search(vector, limit=candidates) if where is None else vectors.search(
            vector, limit=candidates, where=where
        )
        files = catalog.indexed_files(hit.chunk.file_id for hit in hits) if hits else {}
        raw_results = []
        for hit in hits:
            row = files.get(hit.chunk.file_id)
            if row is None or hit.chunk.file.modified_ns != row["modified_ns"]:
                continue
            try:
                raw_results.append(_hit_to_result(hit, row, request.query, snippet_config))
            except UnsafeFilePathError:
                continue
        group_files = False if needed_override is not None else request.group_by_file
        ranked = _rank_batch(
            raw_results, config, for_files=for_files, group_files=group_files, query=request.query
        )
        if _should_stop_batch(
            ranked, needed=needed, need_file_pool=need_file_pool, config=config,
            fetch_limit=candidates, count=count, hits_count=len(hits),
            min_score_cutoff=_below_min_score(hits, config.min_score),
        ):
            return ranked
        # Stale, duplicate, or same-file chunks can occupy the nearest-neighbor slots.
        candidates = min(2 * candidates, count)


def _paginate(items: list, request: SearchRequest) -> tuple[list, bool]:
    end = request.offset + request.limit
    return items[request.offset:end], len(items) > end


def _to_file_result(group) -> FileSearchResult:
    head = group.chunks[0]
    return FileSearchResult(
        file_id=head.file_id,
        directory_id=head.directory_id,
        project=head.project,
        path=head.path,
        relative_path=head.relative_path,
        kind=head.kind,
        extension=head.extension,
        modified_ns=head.modified_ns,
        score=group.score,
        matched_chunks=len(group.chunks),
        chunks=[
            FileChunkMatch(
                page_number=chunk.page_number, pdf_metadata=chunk.pdf_metadata,
                docx_block=chunk.docx_block, docx_metadata=chunk.docx_metadata,
                ocr_confidence=chunk.ocr_confidence, ocr_metadata=chunk.ocr_metadata,
                chunk_number=chunk.chunk_number,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                snippet=chunk.snippet,
                highlighted_snippet=chunk.highlighted_snippet,
                highlights=chunk.highlights,
                snippet_start_char=chunk.snippet_start_char,
                snippet_end_char=chunk.snippet_end_char,
                score=chunk.score,
                retrieval_sources=chunk.retrieval_sources,
            )
            for chunk in group.chunks
        ],
    )


def _resolve_snippet_config(request: SearchRequest, snippet: SnippetConfig | None = None) -> SnippetConfig:
    if snippet is not None:
        return snippet
    return SnippetConfig(
        max_length=request.snippet_length,
        context_padding=min(120, request.snippet_length // 3),
    )


def search(request: SearchRequest, get_encoder: Callable[[], TextEmbedder], catalog: MetadataStore,
           vectors: TextChunkStore, *, ranking: RankingConfig | None = None,
           snippet: SnippetConfig | None = None) -> SearchResponse:
    return SearchResponse(results=search_paginated(
        request, get_encoder, catalog, vectors, ranking=ranking, snippet=snippet
    ).results)


def search_paginated(request: SearchRequest, get_encoder: Callable[[], TextEmbedder],
                     catalog: MetadataStore, vectors: TextChunkStore, *,
                     ranking: RankingConfig | None = None,
                     snippet: SnippetConfig | None = None) -> PaginatedSearchResponse:
    config = _resolve_ranking_config(request, for_files=False, ranking=ranking)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    ranked = _collect_ranked_results(
        request, get_encoder, catalog, vectors,
        config=config, snippet_config=snippet_config, for_files=False,
    )
    page, has_more = _paginate(ranked, request)
    return PaginatedSearchResponse(results=page, limit=request.limit, offset=request.offset, has_more=has_more)


def _collect_keyword_results(request: SearchRequest, catalog: MetadataStore,
                             keywords: KeywordChunkStore, *, config: RankingConfig,
                             snippet_config: SnippetConfig, for_files: bool,
                             needed_override: int | None = None,
                             resolved_filters: tuple[bool, dict] | None = None) -> list:
    count = keywords.count()
    if not count:
        return []
    early_empty, filter_args = resolved_filters if resolved_filters is not None else _resolve_filters(request, catalog)
    if early_empty:
        return []
    needed = needed_override or (request.offset + request.limit + 1)
    need_file_pool = (needed_override is None) and (
        for_files or request.group_by_file or config.max_chunks_per_file is not None
    )
    fetch_limit = min(max(needed * 4, 50) if need_file_pool else needed, count)
    while True:
        hits = keywords.search(request.query, limit=fetch_limit, **filter_args)
        raw_results = []
        for hit in hits:
            try:
                raw_results.append(_keyword_hit_to_result(hit, request.query, snippet_config))
            except UnsafeFilePathError:
                continue
        group_files = False if needed_override is not None else request.group_by_file
        ranked = _rank_batch(
            raw_results, config, for_files=for_files, group_files=group_files, query=request.query
        )
        below_min = bool(hits and config.min_score is not None and hits[-1].score < config.min_score)
        if _should_stop_batch(
            ranked, needed=needed, need_file_pool=need_file_pool, config=config,
            fetch_limit=fetch_limit, count=count, hits_count=len(hits), min_score_cutoff=below_min,
        ):
            return ranked
        fetch_limit = min(2 * fetch_limit, count)


def keyword_search(request: SearchRequest, catalog: MetadataStore, keywords: KeywordChunkStore, *,
                   ranking: RankingConfig | None = None,
                   snippet: SnippetConfig | None = None) -> PaginatedSearchResponse:
    """Execute exact SQLite FTS5 keyword search independently of vector retrieval."""
    config = _resolve_ranking_config(request, for_files=False, ranking=ranking)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    ranked = _collect_keyword_results(
        request, catalog, keywords, config=config, snippet_config=snippet_config, for_files=False
    )
    page, has_more = _paginate(ranked, request)
    return PaginatedSearchResponse(results=page, limit=request.limit, offset=request.offset, has_more=has_more)


def keyword_search_files(request: SearchRequest, catalog: MetadataStore, keywords: KeywordChunkStore, *,
                         ranking: RankingConfig | None = None,
                         snippet: SnippetConfig | None = None) -> FileSearchResponse:
    """Execute exact SQLite FTS5 keyword search grouped and prioritized by file."""
    config = _resolve_ranking_config(request, for_files=True, ranking=ranking)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    groups = _collect_keyword_results(
        request, catalog, keywords, config=config, snippet_config=snippet_config, for_files=True
    )
    page, has_more = _paginate(groups, request)
    return FileSearchResponse(
        results=[_to_file_result(group) for group in page],
        limit=request.limit,
        offset=request.offset,
        has_more=has_more,
    )


def _resolve_hybrid_config(request: SearchRequest, hybrid: HybridConfig | None = None) -> HybridConfig:
    if hybrid is not None:
        return hybrid
    return HybridConfig(
        strategy=request.fusion_strategy,
        rrf_k=request.rrf_k,
        semantic_weight=request.semantic_weight,
        keyword_weight=request.keyword_weight,
    )


def _collect_hybrid_results(
    request: SearchRequest,
    get_encoder: Callable[[], TextEmbedder],
    catalog: MetadataStore,
    vectors: TextChunkStore,
    keywords: KeywordChunkStore,
    *,
    config: RankingConfig,
    hybrid_config: HybridConfig,
    snippet_config: SnippetConfig,
    for_files: bool,
) -> list:
    resolved = _resolve_filters(request, catalog)
    if resolved[0]:
        return []
    needed = request.offset + request.limit + 1
    pool_needed = max(needed * 4, 40)
    candidate_ranking = RankingConfig(strategy="max", deduplicate_chunks=config.deduplicate_chunks)

    semantic_items = (
        _collect_ranked_results(
            request, get_encoder, catalog, vectors,
            config=candidate_ranking, snippet_config=snippet_config,
            for_files=False, needed_override=pool_needed, resolved_filters=resolved,
        )
        if hybrid_config.semantic_weight > 0.0
        else []
    )
    keyword_items = (
        _collect_keyword_results(
            request, catalog, keywords,
            config=candidate_ranking, snippet_config=snippet_config,
            for_files=False, needed_override=pool_needed, resolved_filters=resolved,
        )
        if hybrid_config.keyword_weight > 0.0
        else []
    )
    fused = fuse_results(semantic_items, keyword_items, hybrid_config)
    return _rank_batch(fused, config, for_files=for_files, group_files=request.group_by_file, query=request.query)


def hybrid_search(
    request: SearchRequest,
    get_encoder: Callable[[], TextEmbedder],
    catalog: MetadataStore,
    vectors: TextChunkStore,
    keywords: KeywordChunkStore,
    *,
    ranking: RankingConfig | None = None,
    hybrid: HybridConfig | None = None,
    snippet: SnippetConfig | None = None,
) -> PaginatedSearchResponse:
    """Combine semantic vector retrieval and SQLite FTS5 keyword retrieval using configurable fusion."""
    config = _resolve_ranking_config(request, for_files=False, ranking=ranking)
    hybrid_config = _resolve_hybrid_config(request, hybrid=hybrid)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    ranked = _collect_hybrid_results(
        request, get_encoder, catalog, vectors, keywords,
        config=config, hybrid_config=hybrid_config, snippet_config=snippet_config, for_files=False,
    )
    page, has_more = _paginate(ranked, request)
    return PaginatedSearchResponse(results=page, limit=request.limit, offset=request.offset, has_more=has_more)


def hybrid_search_files(
    request: SearchRequest,
    get_encoder: Callable[[], TextEmbedder],
    catalog: MetadataStore,
    vectors: TextChunkStore,
    keywords: KeywordChunkStore,
    *,
    ranking: RankingConfig | None = None,
    hybrid: HybridConfig | None = None,
    snippet: SnippetConfig | None = None,
) -> FileSearchResponse:
    """Combine semantic and keyword retrieval and group fused results by file."""
    config = _resolve_ranking_config(request, for_files=True, ranking=ranking)
    hybrid_config = _resolve_hybrid_config(request, hybrid=hybrid)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    groups = _collect_hybrid_results(
        request, get_encoder, catalog, vectors, keywords,
        config=config, hybrid_config=hybrid_config, snippet_config=snippet_config, for_files=True,
    )
    page, has_more = _paginate(groups, request)
    return FileSearchResponse(
        results=[_to_file_result(group) for group in page],
        limit=request.limit,
        offset=request.offset,
        has_more=has_more,
    )


def search_files(request: SearchRequest, get_encoder: Callable[[], TextEmbedder],
                 catalog: MetadataStore, vectors: TextChunkStore, *,
                 ranking: RankingConfig | None = None,
                 snippet: SnippetConfig | None = None) -> FileSearchResponse:
    config = _resolve_ranking_config(request, for_files=True, ranking=ranking)
    snippet_config = _resolve_snippet_config(request, snippet=snippet)
    groups = _collect_ranked_results(
        request, get_encoder, catalog, vectors,
        config=config, snippet_config=snippet_config, for_files=True,
    )
    page, has_more = _paginate(groups, request)
    return FileSearchResponse(
        results=[_to_file_result(group) for group in page],
        limit=request.limit,
        offset=request.offset,
        has_more=has_more,
    )


def _visual_hit_to_result(hit: VisualSearchHit, row) -> VisualSearchResult:
    rec = hit.record
    safe_path = resolve_catalog_path(row["root_path"], row["relative_path"], require_absolute_root=False)
    return VisualSearchResult(
        file_id=row["id"],
        directory_id=row["directory_id"],
        project_id=row["directory_id"],
        project=_row_project(row),
        path=str(safe_path),
        file_uri=safe_path.as_uri() if safe_path.is_absolute() else str(safe_path),
        relative_path=row["relative_path"],
        file_name=safe_path.name,
        kind="image",
        extension=rec.extension,
        format=rec.image_format,
        width=rec.width,
        height=rec.height,
        dimensions=f"{rec.width}x{rec.height}",
        size_bytes=rec.size_bytes,
        modified_ns=row["modified_ns"],
        sha256=rec.sha256,
        duplicate_of=rec.duplicate_of,
        score=1.0 - hit.distance,
    )


def search_images(
    request: VisualSearchRequest,
    get_clip_encoder: Callable[[], ClipEmbedder],
    catalog: MetadataStore,
    visual_store: VisualImageStore,
) -> VisualSearchResponse:
    """Convert a natural-language query to a CLIP embedding and retrieve images from image_visual."""
    count = visual_store.count()
    if not count:
        return VisualSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)

    projects = _normalize_projects(request.project)
    directories = _normalize_directories(request.directory)
    extensions = _normalize_extensions(request.extension)
    modified_after_ns = _parse_modified_timestamp(request.modified_after, end_of_day=False, label="modified_after")
    modified_before_ns = _parse_modified_timestamp(request.modified_before, end_of_day=True, label="modified_before")
    file_ids = None
    if projects is not None or directories is not None:
        file_ids = catalog.filter_file_ids(projects=projects or (), directories=directories or ())
        if not file_ids:
            return VisualSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)

    where = _build_chroma_where(
        file_ids=file_ids,
        file_types=None,
        extensions=extensions,
        categories=None,
        modified_after_ns=modified_after_ns,
        modified_before_ns=modified_before_ns,
    )
    query_vector = get_clip_encoder().embed_query(request.query)
    needed = request.offset + request.limit + 1
    candidates = min(max(needed * 2, 20), count)

    while True:
        hits = visual_store.search(
            query_vector,
            limit=candidates,
            where=where,
            deduplicate=request.deduplicate,
        )
        files = catalog.indexed_files(hit.record.file_id for hit in hits) if hits else {}
        results: list[VisualSearchResult] = []
        for hit in hits:
            score = 1.0 - hit.distance
            if request.min_score is not None and score < request.min_score:
                continue
            row = files.get(hit.record.file_id)
            if row is None or hit.record.modified_ns != row["modified_ns"]:
                continue
            try:
                results.append(_visual_hit_to_result(hit, row))
            except UnsafeFilePathError:
                continue

        below_min = bool(hits and request.min_score is not None and (1.0 - hits[-1].distance) < request.min_score)
        if len(results) >= needed or candidates >= count or len(hits) < candidates or below_min:
            page, has_more = _paginate(results, request)
            return VisualSearchResponse(
                results=page,
                limit=request.limit,
                offset=request.offset,
                has_more=has_more,
            )
        candidates = min(2 * candidates, count)
