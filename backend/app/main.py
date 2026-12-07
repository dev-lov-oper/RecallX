import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, StrictStr, ValidationError, field_validator

from .embeddings import TextEmbedder
from .indexing import index_directory
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore, normalize_project_name
from .search import (
    FileSearchResponse,
    HealthResponse,
    PaginatedSearchResponse,
    ProjectInfo,
    ProjectsResponse,
    SearchRequest,
    SearchResponse,
    keyword_search,
    keyword_search_files,
    search,
    search_files,
    search_paginated,
)
from .vector_store import TextChunkStore


def _parse_query_int_or_str(raw: str) -> int | str:
    stripped = raw.strip()
    digits = stripped[1:] if stripped.startswith(("-", "+")) else stripped
    if digits.isdigit() and digits.isascii():
        return int(stripped)
    return raw


def _collapse_query_param(values: list | None):
    if values is None:
        return None
    return values[0] if len(values) == 1 else values


def _build_query_request(
    query: str,
    limit: int,
    offset: int,
    project: list[str] | None,
    file_type: list[str] | None,
    extension: list[str] | None,
    category: list[str] | None,
    directory: list[str] | None,
    modified_after: str | None,
    modified_before: str | None,
    group_by_file: bool,
    max_chunks_per_file: int | None,
    min_score: float | None,
    ranking_strategy: str | None,
    snippet_length: int,
) -> SearchRequest:
    parsed_projects = (
        None if project is None else _collapse_query_param([_parse_query_int_or_str(p) for p in project])
    )
    parsed_after = None if modified_after is None else _parse_query_int_or_str(modified_after)
    parsed_before = None if modified_before is None else _parse_query_int_or_str(modified_before)
    try:
        return SearchRequest(
            query=query,
            limit=limit,
            offset=offset,
            project=parsed_projects,
            file_type=_collapse_query_param(file_type),
            extension=_collapse_query_param(extension),
            category=_collapse_query_param(category),
            directory=_collapse_query_param(directory),
            modified_after=parsed_after,
            modified_before=parsed_before,
            group_by_file=group_by_file,
            max_chunks_per_file=max_chunks_per_file,
            min_score=min_score,
            ranking_strategy=ranking_strategy,
            snippet_length=snippet_length,
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _run_backend(call):
    try:
        return call()
    except HTTPException:
        raise
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(503, "RecallX search storage is currently unavailable.") from exc


class IndexProjectRequest(BaseModel):
    path: StrictStr
    project: StrictStr | None = None

    @field_validator("path", mode="before")
    @classmethod
    def _validate_path(cls, value):
        if not isinstance(value, str):
            raise ValueError("path must be a string")
        text = value.strip()
        if not text or "\x00" in text:
            raise ValueError("path must not be empty")
        target = Path(text)
        if not target.is_absolute() or ".." in target.parts:
            raise ValueError("Select an absolute directory path without '..' components")
        return text

    @field_validator("project", mode="before")
    @classmethod
    def _validate_project(cls, value):
        return normalize_project_name(value)


class IndexProjectResponse(ProjectInfo):
    errors: int


def _row_to_project_info(row: sqlite3.Row) -> ProjectInfo:
    return ProjectInfo(
        directory_id=row["id"],
        name=row["project"] or Path(row["path"]).name or row["path"],
        path=row["path"],
        status=row["status"],
        error=row["error"],
        indexed_files=row["indexed_files"],
    )


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = Path(data_dir or os.environ.get("RECALLX_DATA_DIR") or "data")
        catalog = MetadataStore(directory / "catalog.sqlite3")
        keywords = KeywordChunkStore(directory / "catalog.sqlite3")
        embedder = None
        lock = Lock()

        def get_encoder():
            nonlocal embedder
            with lock:
                if embedder is None:
                    try:
                        embedder = TextEmbedder(local_files_only=True)
                    except OSError as exc:
                        raise HTTPException(503, "The cached RecallX embedding model is unavailable.") from exc
                return embedder

        with closing(TextChunkStore(directory / "chroma")) as vectors:
            app.state.search_resources = (get_encoder, catalog, vectors)
            app.state.keyword_store = keywords
            yield

    app = FastAPI(title="RecallX API", lifespan=lifespan)

    def resources():
        state = getattr(app.state, "search_resources", None)
        if state is None:
            raise HTTPException(503, "RecallX search service is not initialized.")
        return state

    def keyword_store() -> KeywordChunkStore:
        store = getattr(app.state, "keyword_store", None)
        if store is None:
            raise HTTPException(503, "RecallX keyword search service is not initialized.")
        return store

    @app.get("/health")
    def health() -> HealthResponse:
        _, _, vectors = resources()
        return _run_backend(lambda: HealthResponse(status="ok", indexed_chunks=vectors.count()))

    @app.get("/projects")
    def list_projects() -> ProjectsResponse:
        _, catalog, _ = resources()
        return _run_backend(lambda: ProjectsResponse(
            projects=[_row_to_project_info(row) for row in catalog.project_summaries()]
        ))

    @app.get("/projects/{directory_id}")
    def get_project(directory_id: int = ApiPath(..., ge=1)) -> ProjectInfo:
        _, catalog, _ = resources()

        def load():
            rows = catalog.project_summaries(directory_id)
            if not rows:
                raise HTTPException(404, f"Project {directory_id} was not found.")
            return _row_to_project_info(rows[0])

        return _run_backend(load)

    @app.post("/projects/index")
    def index_project(request: IndexProjectRequest) -> IndexProjectResponse:
        get_encoder, catalog, vectors = resources()
        target = Path(request.path)
        if not target.is_dir():
            raise HTTPException(422, f"Directory does not exist: {request.path}")
        errors = 0

        def track(event):
            nonlocal errors
            errors = event.errors

        def execute():
            try:
                directory_id = index_directory(
                    target, catalog, get_encoder(), vectors,
                    project=request.project, keywords=keyword_store(), on_progress=track,
                )
            except (ValueError, NotADirectoryError, PermissionError) as exc:
                raise HTTPException(422, str(exc)) from exc
            row, = catalog.project_summaries(directory_id)
            info = _row_to_project_info(row)
            return IndexProjectResponse(**info.model_dump(), errors=errors)

        return _run_backend(execute)

    @app.post("/search")
    def search_chunks(request: SearchRequest) -> SearchResponse:
        return _run_backend(lambda: search(request, *resources()))

    @app.get("/search")
    def search_chunks_get(
        query: str = Query(...),
        limit: int = Query(default=5),
        offset: int = Query(default=0),
        project: list[str] | None = Query(default=None),
        file_type: list[str] | None = Query(default=None),
        extension: list[str] | None = Query(default=None),
        category: list[str] | None = Query(default=None),
        directory: list[str] | None = Query(default=None),
        modified_after: str | None = Query(default=None),
        modified_before: str | None = Query(default=None),
        group_by_file: bool = Query(default=False),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> PaginatedSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, extension, category, directory,
            modified_after, modified_before, group_by_file, max_chunks_per_file,
            min_score, ranking_strategy, snippet_length,
        )
        return _run_backend(lambda: search_paginated(request, *resources()))

    @app.post("/search/files")
    def search_grouped_files(request: SearchRequest) -> FileSearchResponse:
        return _run_backend(lambda: search_files(request, *resources()))

    @app.get("/search/files")
    def search_grouped_files_get(
        query: str = Query(...),
        limit: int = Query(default=5),
        offset: int = Query(default=0),
        project: list[str] | None = Query(default=None),
        file_type: list[str] | None = Query(default=None),
        extension: list[str] | None = Query(default=None),
        category: list[str] | None = Query(default=None),
        directory: list[str] | None = Query(default=None),
        modified_after: str | None = Query(default=None),
        modified_before: str | None = Query(default=None),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> FileSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, extension, category, directory,
            modified_after, modified_before, True, max_chunks_per_file,
            min_score, ranking_strategy, snippet_length,
        )
        return _run_backend(lambda: search_files(request, *resources()))

    @app.post("/search/keyword")
    def search_keyword_chunks(request: SearchRequest) -> PaginatedSearchResponse:
        _, catalog, _ = resources()
        return _run_backend(lambda: keyword_search(request, catalog, keyword_store()))

    @app.get("/search/keyword")
    def search_keyword_chunks_get(
        query: str = Query(...),
        limit: int = Query(default=5),
        offset: int = Query(default=0),
        project: list[str] | None = Query(default=None),
        file_type: list[str] | None = Query(default=None),
        extension: list[str] | None = Query(default=None),
        category: list[str] | None = Query(default=None),
        directory: list[str] | None = Query(default=None),
        modified_after: str | None = Query(default=None),
        modified_before: str | None = Query(default=None),
        group_by_file: bool = Query(default=False),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> PaginatedSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, extension, category, directory,
            modified_after, modified_before, group_by_file, max_chunks_per_file,
            min_score, ranking_strategy, snippet_length,
        )
        _, catalog, _ = resources()
        return _run_backend(lambda: keyword_search(request, catalog, keyword_store()))

    @app.post("/search/keyword/files")
    def search_keyword_files(request: SearchRequest) -> FileSearchResponse:
        _, catalog, _ = resources()
        return _run_backend(lambda: keyword_search_files(request, catalog, keyword_store()))

    @app.get("/search/keyword/files")
    def search_keyword_files_get(
        query: str = Query(...),
        limit: int = Query(default=5),
        offset: int = Query(default=0),
        project: list[str] | None = Query(default=None),
        file_type: list[str] | None = Query(default=None),
        extension: list[str] | None = Query(default=None),
        category: list[str] | None = Query(default=None),
        directory: list[str] | None = Query(default=None),
        modified_after: str | None = Query(default=None),
        modified_before: str | None = Query(default=None),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> FileSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, extension, category, directory,
            modified_after, modified_before, True, max_chunks_per_file,
            min_score, ranking_strategy, snippet_length,
        )
        _, catalog, _ = resources()
        return _run_backend(lambda: keyword_search_files(request, catalog, keyword_store()))

    return app


app = create_app()
