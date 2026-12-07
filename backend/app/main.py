import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from .embeddings import TextEmbedder
from .metadata import MetadataStore
from .search import (
    FileSearchResponse,
    HealthResponse,
    PaginatedSearchResponse,
    ProjectInfo,
    ProjectsResponse,
    SearchRequest,
    SearchResponse,
    search,
    search_files,
    search_paginated,
)
from .vector_store import TextChunkStore


def _parse_query_project(raw: str) -> int | str:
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
    directory: list[str] | None,
    group_by_file: bool,
    max_chunks_per_file: int | None,
    min_score: float | None,
    ranking_strategy: str | None,
    snippet_length: int,
) -> SearchRequest:
    parsed_projects = (
        None if project is None else _collapse_query_param([_parse_query_project(p) for p in project])
    )
    try:
        return SearchRequest(
            query=query,
            limit=limit,
            offset=offset,
            project=parsed_projects,
            file_type=_collapse_query_param(file_type),
            directory=_collapse_query_param(directory),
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


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = Path(data_dir or os.environ.get("RECALLX_DATA_DIR") or "data")
        catalog = MetadataStore(directory / "catalog.sqlite3")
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
            yield

    app = FastAPI(title="RecallX API", lifespan=lifespan)

    def resources():
        state = getattr(app.state, "search_resources", None)
        if state is None:
            raise HTTPException(503, "RecallX search service is not initialized.")
        return state

    @app.get("/health")
    def health() -> HealthResponse:
        _, _, vectors = resources()
        return _run_backend(lambda: HealthResponse(status="ok", indexed_chunks=vectors.count()))

    @app.get("/projects")
    def list_projects() -> ProjectsResponse:
        _, catalog, _ = resources()

        def load():
            rows = catalog.project_summaries()
            return ProjectsResponse(projects=[
                ProjectInfo(
                    directory_id=row["id"],
                    name=Path(row["path"]).name or row["path"],
                    path=row["path"],
                    status=row["status"],
                    error=row["error"],
                    indexed_files=row["indexed_files"],
                )
                for row in rows
            ])

        return _run_backend(load)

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
        directory: list[str] | None = Query(default=None),
        group_by_file: bool = Query(default=False),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> PaginatedSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, directory,
            group_by_file, max_chunks_per_file, min_score, ranking_strategy, snippet_length,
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
        directory: list[str] | None = Query(default=None),
        max_chunks_per_file: int | None = Query(default=None),
        min_score: float | None = Query(default=None),
        ranking_strategy: str | None = Query(default=None),
        snippet_length: int = Query(default=320),
    ) -> FileSearchResponse:
        request = _build_query_request(
            query, limit, offset, project, file_type, directory,
            True, max_chunks_per_file, min_score, ranking_strategy, snippet_length,
        )
        return _run_backend(lambda: search_files(request, *resources()))

    return app


app = create_app()
