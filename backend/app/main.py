import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Lock
from uuid import uuid4

from dataclasses import asdict

from fastapi import Body, Depends, FastAPI, HTTPException, Path as ApiPath, Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, StrictBool, StrictStr, StringConstraints, ValidationError, field_validator
from typing import Annotated, Literal

from .clip_embeddings import ClipEmbedder
from .embeddings import TextEmbedder
from .files import CatalogFileNotFoundError, UnsafeFilePathError, get_file_metadata, get_file_preview
from .history import DuplicateQueryNameError, SearchHistoryStore, SearchMode
from .indexing import index_directory
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore, normalize_project_name
from .recovery import check_and_repair_consistency
from .multimodal import (
    MultimodalSearchRequest,
    MultimodalSearchResponse,
    search_multimodal,
)
from .search import (
    FileSearchResponse,
    HealthResponse,
    PaginatedSearchResponse,
    ProjectInfo,
    ProjectsResponse,
    SearchRequest,
    SearchResponse,
    VisualSearchRequest,
    VisualSearchResponse,
    HighlightSpan,
    _normalize_projects,
    hybrid_search,
    hybrid_search_files,
    keyword_search,
    keyword_search_files,
    search,
    search_files,
    search_images,
    search_paginated,
)
from .vector_store import TextChunkStore
from .visual_store import VisualImageStore
from .watcher import DirectoryWatcherService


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


def _query_search_request(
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
    fusion_strategy: str = Query(default="rrf"),
    rrf_k: int = Query(default=60),
    semantic_weight: float = Query(default=1.0),
    keyword_weight: float = Query(default=1.0),
    metadata_weight: float = Query(default=0.0),
    recency_weight: float = Query(default=0.0),
    diversity_penalty: float = Query(default=0.0),
    suppress_duplicates: bool = Query(default=False),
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
            fusion_strategy=fusion_strategy,
            rrf_k=rrf_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            metadata_weight=metadata_weight,
            recency_weight=recency_weight,
            diversity_penalty=diversity_penalty,
            suppress_duplicates=suppress_duplicates,
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _query_multimodal_search_request(
    query: str = Query(...),
    limit: int = Query(default=10),
    offset: int = Query(default=0),
    project: list[str] | None = Query(default=None),
    file_type: list[str] | None = Query(default=None),
    extension: list[str] | None = Query(default=None),
    category: list[str] | None = Query(default=None),
    result_type: list[str] | None = Query(default=None),
    collections: list[str] | None = Query(default=None),
    directory: list[str] | None = Query(default=None),
    modified_after: str | None = Query(default=None),
    modified_before: str | None = Query(default=None),
    include_keyword: bool = Query(default=True),
    deduplicate_images: bool = Query(default=True),
    min_score: float | None = Query(default=None),
    snippet_length: int = Query(default=320),
    rrf_k: int = Query(default=60),
    text_weight: float = Query(default=1.0),
    ocr_weight: float = Query(default=1.0),
    visual_weight: float = Query(default=1.0),
    keyword_weight: float = Query(default=0.75),
) -> MultimodalSearchRequest:
    parsed_projects = (
        None if project is None else _collapse_query_param([_parse_query_int_or_str(p) for p in project])
    )
    parsed_after = None if modified_after is None else _parse_query_int_or_str(modified_after)
    parsed_before = None if modified_before is None else _parse_query_int_or_str(modified_before)
    try:
        return MultimodalSearchRequest(
            query=query,
            limit=limit,
            offset=offset,
            project=parsed_projects,
            file_type=_collapse_query_param(file_type),
            extension=_collapse_query_param(extension),
            category=_collapse_query_param(category),
            result_type=_collapse_query_param(result_type),
            collections=_collapse_query_param(collections),
            directory=_collapse_query_param(directory),
            modified_after=parsed_after,
            modified_before=parsed_before,
            include_keyword=include_keyword,
            deduplicate_images=deduplicate_images,
            min_score=min_score,
            snippet_length=snippet_length,
            rrf_k=rrf_k,
            text_weight=text_weight,
            ocr_weight=ocr_weight,
            visual_weight=visual_weight,
            keyword_weight=keyword_weight,
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _query_visual_search_request(
    query: str = Query(...),
    limit: int = Query(default=5),
    offset: int = Query(default=0),
    project: list[str] | None = Query(default=None),
    extension: list[str] | None = Query(default=None),
    directory: list[str] | None = Query(default=None),
    modified_after: str | None = Query(default=None),
    modified_before: str | None = Query(default=None),
    min_score: float | None = Query(default=None),
    deduplicate: bool = Query(default=True),
) -> VisualSearchRequest:
    parsed_projects = (
        None if project is None else _collapse_query_param([_parse_query_int_or_str(p) for p in project])
    )
    parsed_after = None if modified_after is None else _parse_query_int_or_str(modified_after)
    parsed_before = None if modified_before is None else _parse_query_int_or_str(modified_before)
    try:
        return VisualSearchRequest(
            query=query,
            limit=limit,
            offset=offset,
            project=parsed_projects,
            extension=_collapse_query_param(extension),
            directory=_collapse_query_param(directory),
            modified_after=parsed_after,
            modified_before=parsed_before,
            min_score=min_score,
            deduplicate=deduplicate,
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


class HistoryItemResponse(BaseModel):
    id: int
    query: str
    mode: SearchMode
    grouped: bool
    filters: dict
    request: dict
    result_count: int
    use_count: int
    created_ns: int
    last_used_ns: int


class HistoryListResponse(BaseModel):
    history: list[HistoryItemResponse]


class ClearHistoryResponse(BaseModel):
    deleted: int


class SavedQueryCreateRequest(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    mode: SearchMode = "hybrid"
    grouped: StrictBool = False
    description: StrictStr | None = None
    request: SearchRequest


class SavedQueryResponse(BaseModel):
    id: int
    name: str
    description: str | None = None
    query: str
    mode: SearchMode
    grouped: bool
    request: dict
    use_count: int
    created_ns: int
    last_used_ns: int | None = None


class SavedQueriesListResponse(BaseModel):
    queries: list[SavedQueryResponse]


class RunQueryOverrides(BaseModel):
    limit: int | None = Field(default=None, ge=1, le=100, strict=True)
    offset: int | None = Field(default=None, ge=0, le=100_000, strict=True)


class SuggestionResponse(BaseModel):
    text: str
    source: Literal["history", "saved", "filename", "term"]
    mode: SearchMode | None = None
    history_id: int | None = None
    saved_query_id: int | None = None


class SuggestionsListResponse(BaseModel):
    suggestions: list[SuggestionResponse]


class WatcherStatusResponse(BaseModel):
    running: bool
    watched_directories: list[str]
    pending_debounce: int
    queued_tasks: int
    active_tasks: int
    processed_events: int
    errors: int
    last_error: str | None = None


class IndexJobStatusResponse(BaseModel):
    job_id: str
    path: str
    project: str | None = None
    status: Literal["queued", "running", "completed", "completed_with_errors", "failed"]
    directory_id: int | None = None
    completed: int = 0
    total: int = 0
    errors: int = 0
    new: int = 0
    modified: int = 0
    deleted: int = 0
    unchanged: int = 0
    error: str | None = None


class RecoveryLogResponse(BaseModel):
    id: int
    created_ns: int
    event_type: str
    directory_id: int | None = None
    file_id: str | None = None
    path: str | None = None
    outcome: str
    details: str | None = None


class RecoveryStatusResponse(BaseModel):
    consistent: bool
    interrupted_directories: int
    unavailable_directories: int
    pending_files: int
    orphaned_vector_ids: int
    orphaned_visual_ids: int
    orphaned_fts_ids: int
    missing_vector_ids: int
    missing_fts_ids: int
    missing_visual_ids: int
    repaired_actions: int
    warnings: list[str]
    recent_logs: list[RecoveryLogResponse]


class FileMetadataResponse(BaseModel):
    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    file_name: str
    file_uri: str
    kind: str
    extension: str
    size_bytes: int
    modified_ns: int
    sha256: str | None = None
    status: str
    exists_on_disk: bool


class FilePreviewResponse(BaseModel):
    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    file_name: str
    kind: str
    extension: str
    modified_ns: int
    chunk_number: int | None = None
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    target_line: int
    total_chars: int
    total_lines: int
    truncated_before: bool
    truncated_after: bool
    stale: bool
    content: str
    highlighted_content: str
    highlights: list[HighlightSpan]


def _row_to_project_info(row: sqlite3.Row) -> ProjectInfo:
    return ProjectInfo(
        directory_id=row["id"],
        name=row["project"] or Path(row["path"]).name or row["path"],
        path=row["path"],
        status=row["status"],
        error=row["error"],
        indexed_files=row["indexed_files"],
    )


def create_app(data_dir: Path | str | None = None, *, enable_watcher: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = Path(data_dir or os.environ.get("RECALLX_DATA_DIR") or "data")
        catalog = MetadataStore(directory / "catalog.sqlite3")
        keywords = KeywordChunkStore(directory / "catalog.sqlite3")
        history = SearchHistoryStore(directory / "catalog.sqlite3")
        embedder = None
        clip_embedder = None
        lock = Lock()
        clip_lock = Lock()

        def get_encoder():
            nonlocal embedder
            with lock:
                if embedder is None:
                    try:
                        embedder = TextEmbedder(local_files_only=True)
                    except OSError as exc:
                        raise HTTPException(503, "The cached RecallX embedding model is unavailable.") from exc
                return embedder

        def get_clip():
            nonlocal clip_embedder
            with clip_lock:
                if clip_embedder is None:
                    try:
                        clip_embedder = ClipEmbedder(local_files_only=True)
                    except OSError as exc:
                        raise HTTPException(503, "The cached RecallX CLIP model is unavailable.") from exc
                return clip_embedder

        with closing(TextChunkStore(directory / "chroma")) as vectors:
            visual_store = VisualImageStore(client=vectors._client)
            app.state.search_resources = (get_encoder, catalog, vectors)
            app.state.keyword_store = keywords
            app.state.history_store = history
            app.state.visual_store = visual_store
            app.state.clip_encoder = get_clip
            watcher = DirectoryWatcherService(
                catalog,
                get_encoder,
                vectors,
                keywords=keywords,
                get_clip=get_clip,
                visual_store=visual_store,
            )
            app.state.watcher = watcher
            app.state.index_jobs = {}
            app.state.index_jobs_lock = Lock()
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RecallX-IndexJob")
            app.state.index_executor = executor
            if enable_watcher:
                watcher.start()
            try:
                yield
            finally:
                watcher.stop()
                executor.shutdown(wait=True, cancel_futures=False)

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

    def history_store() -> SearchHistoryStore:
        store = getattr(app.state, "history_store", None)
        if store is None:
            raise HTTPException(503, "RecallX search history service is not initialized.")
        return store

    def visual_resources():
        store = getattr(app.state, "visual_store", None)
        get_clip = getattr(app.state, "clip_encoder", None)
        if store is None or get_clip is None:
            raise HTTPException(503, "RecallX visual indexing service is not initialized.")
        return get_clip, store

    def execute_search(request: SearchRequest, *, mode: SearchMode, grouped: bool,
                       legacy_post: bool = False):
        get_encoder, catalog, vectors = resources()
        if mode == "semantic":
            if grouped:
                response = search_files(request, get_encoder, catalog, vectors)
            elif legacy_post:
                response = search(request, get_encoder, catalog, vectors)
            else:
                response = search_paginated(request, get_encoder, catalog, vectors)
        elif mode == "keyword":
            kw = keyword_store()
            response = (
                keyword_search_files(request, catalog, kw)
                if grouped
                else keyword_search(request, catalog, kw)
            )
        else:
            kw = keyword_store()
            response = (
                hybrid_search_files(request, get_encoder, catalog, vectors, kw)
                if grouped
                else hybrid_search(request, get_encoder, catalog, vectors, kw)
            )
        history_store().record(
            request.model_dump(exclude_none=True),
            mode=mode,
            grouped=grouped,
            result_count=len(response.results),
        )
        return response

    def apply_overrides(stored_request: dict, overrides: RunQueryOverrides | None) -> SearchRequest:
        data = dict(stored_request)
        if overrides is not None:
            if overrides.limit is not None:
                data["limit"] = overrides.limit
            if overrides.offset is not None:
                data["offset"] = overrides.offset
        return SearchRequest(**data)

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
        if not target.is_absolute() or ".." in target.parts or target.is_symlink() or not target.is_dir():
            raise HTTPException(422, f"Directory must be an existing non-symlink absolute path: {request.path}")
        errors = 0

        def track(event):
            nonlocal errors
            errors = event.errors

        def execute():
            get_clip, visual = visual_resources()
            watcher = getattr(app.state, "watcher", None)
            lock = watcher.root_lock(target) if watcher is not None else Lock()
            with lock:
                try:
                    directory_id = index_directory(
                        target, catalog, get_encoder(), vectors,
                        project=request.project, keywords=keyword_store(),
                        clip_embedder=get_clip, visual_store=visual, on_progress=track,
                    )
                except (ValueError, NotADirectoryError, PermissionError) as exc:
                    raise HTTPException(422, str(exc)) from exc
            if watcher is not None and getattr(watcher, "_running", False):
                watcher.watch_directory(target)
            row, = catalog.project_summaries(directory_id)
            info = _row_to_project_info(row)
            return IndexProjectResponse(**info.model_dump(), errors=errors)

        return _run_backend(execute)

    @app.get("/watcher/status")
    def watcher_status() -> WatcherStatusResponse:
        watcher = getattr(app.state, "watcher", None)
        if watcher is None:
            raise HTTPException(503, "RecallX directory watcher service is not initialized.")
        return WatcherStatusResponse(**watcher.status())

    @app.get("/recovery/status")
    def recovery_status() -> RecoveryStatusResponse:
        _, catalog, vectors = resources()
        _, visual = visual_resources()

        def load():
            report = check_and_repair_consistency(
                catalog, vectors, keywords=keyword_store(), visual_store=visual, repair=False
            )
            logs = [RecoveryLogResponse(**dict(row)) for row in catalog.recovery_logs(limit=25)]
            return RecoveryStatusResponse(
                **{**asdict(report), "warnings": list(report.warnings), "recent_logs": logs}
            )

        return _run_backend(load)

    @app.post("/recovery/repair")
    def recovery_repair() -> RecoveryStatusResponse:
        _, catalog, vectors = resources()
        _, visual = visual_resources()

        def repair():
            report = check_and_repair_consistency(
                catalog, vectors, keywords=keyword_store(), visual_store=visual, repair=True
            )
            logs = [RecoveryLogResponse(**dict(row)) for row in catalog.recovery_logs(limit=25)]
            return RecoveryStatusResponse(
                **{**asdict(report), "warnings": list(report.warnings), "recent_logs": logs}
            )

        return _run_backend(repair)

    @app.post("/projects/index/async", status_code=202)
    def index_project_async(request: IndexProjectRequest) -> IndexJobStatusResponse:
        get_encoder, catalog, vectors = resources()
        get_clip, visual = visual_resources()
        target = Path(request.path)
        if not target.is_absolute() or ".." in target.parts or target.is_symlink() or not target.is_dir():
            raise HTTPException(422, f"Directory must be an existing non-symlink absolute path: {request.path}")
        executor = getattr(app.state, "index_executor", None)
        jobs = getattr(app.state, "index_jobs", None)
        jobs_lock = getattr(app.state, "index_jobs_lock", None)
        if executor is None or jobs is None or jobs_lock is None:
            raise HTTPException(503, "RecallX background indexing service is not initialized.")

        job_id = uuid4().hex
        initial = {
            "job_id": job_id,
            "path": str(target),
            "project": request.project,
            "status": "queued",
            "directory_id": None,
            "completed": 0,
            "total": 0,
            "errors": 0,
            "new": 0,
            "modified": 0,
            "deleted": 0,
            "unchanged": 0,
            "error": None,
        }
        with jobs_lock:
            jobs[job_id] = dict(initial)

        def run_job() -> None:
            watcher = getattr(app.state, "watcher", None)
            lock = watcher.root_lock(target) if watcher is not None else Lock()

            def track(event) -> None:
                with jobs_lock:
                    entry = jobs[job_id]
                    entry["status"] = (
                        "completed_with_errors"
                        if event.stage == "completed_with_errors"
                        else "completed"
                        if event.stage == "completed"
                        else "failed"
                        if event.stage in ("failed", "superseded")
                        else "running"
                    )
                    entry["directory_id"] = event.directory_id
                    entry["completed"] = event.completed
                    entry["total"] = event.total
                    entry["errors"] = event.errors
                    entry["new"] = event.new
                    entry["modified"] = event.modified
                    entry["deleted"] = event.deleted
                    entry["unchanged"] = event.unchanged
                    if event.error is not None:
                        entry["error"] = event.error

            with lock:
                try:
                    directory_id = index_directory(
                        target,
                        catalog,
                        get_encoder(),
                        vectors,
                        project=request.project,
                        keywords=keyword_store(),
                        clip_embedder=get_clip,
                        visual_store=visual,
                        on_progress=track,
                    )
                    with jobs_lock:
                        jobs[job_id]["directory_id"] = directory_id
                        if jobs[job_id]["status"] in ("queued", "running"):
                            jobs[job_id]["status"] = (
                                "completed_with_errors" if jobs[job_id]["errors"] else "completed"
                            )
                except Exception as exc:
                    with jobs_lock:
                        jobs[job_id]["status"] = "failed"
                        jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
                    return
            if watcher is not None and getattr(watcher, "_running", False):
                watcher.watch_directory(target)

        executor.submit(run_job)
        return IndexJobStatusResponse(**initial)

    @app.get("/projects/index/jobs/{job_id}")
    def get_index_job(
        job_id: str = ApiPath(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
    ) -> IndexJobStatusResponse:
        jobs = getattr(app.state, "index_jobs", None)
        jobs_lock = getattr(app.state, "index_jobs_lock", None)
        if jobs is None or jobs_lock is None:
            raise HTTPException(503, "RecallX background indexing service is not initialized.")
        with jobs_lock:
            entry = jobs.get(job_id)
            if entry is None:
                raise HTTPException(404, f"Indexing job {job_id} was not found.")
            return IndexJobStatusResponse(**entry)

    @app.post("/search")
    def search_chunks(request: SearchRequest) -> SearchResponse:
        return _run_backend(lambda: execute_search(request, mode="semantic", grouped=False, legacy_post=True))

    @app.get("/search")
    def search_chunks_get(request: SearchRequest = Depends(_query_search_request)) -> PaginatedSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="semantic", grouped=False))

    @app.post("/search/files")
    def search_grouped_files(request: SearchRequest) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="semantic", grouped=True))

    @app.get("/search/files")
    def search_grouped_files_get(request: SearchRequest = Depends(_query_search_request)) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="semantic", grouped=True))

    @app.post("/search/keyword")
    def search_keyword_chunks(request: SearchRequest) -> PaginatedSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="keyword", grouped=False))

    @app.get("/search/keyword")
    def search_keyword_chunks_get(
        request: SearchRequest = Depends(_query_search_request),
    ) -> PaginatedSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="keyword", grouped=False))

    @app.post("/search/keyword/files")
    def search_keyword_files(request: SearchRequest) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="keyword", grouped=True))

    @app.get("/search/keyword/files")
    def search_keyword_files_get(
        request: SearchRequest = Depends(_query_search_request),
    ) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="keyword", grouped=True))

    @app.post("/search/hybrid")
    def search_hybrid_chunks(request: SearchRequest) -> PaginatedSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="hybrid", grouped=False))

    @app.get("/search/hybrid")
    def search_hybrid_chunks_get(
        request: SearchRequest = Depends(_query_search_request),
    ) -> PaginatedSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="hybrid", grouped=False))

    @app.post("/search/hybrid/files")
    def search_hybrid_files(request: SearchRequest) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="hybrid", grouped=True))

    @app.get("/search/hybrid/files")
    def search_hybrid_files_get(
        request: SearchRequest = Depends(_query_search_request),
    ) -> FileSearchResponse:
        return _run_backend(lambda: execute_search(request, mode="hybrid", grouped=True))

    @app.post("/search/images")
    def search_visual_images(request: VisualSearchRequest) -> VisualSearchResponse:
        _, catalog, _ = resources()
        get_clip, visual = visual_resources()
        return _run_backend(lambda: search_images(request, get_clip, catalog, visual))

    @app.get("/search/images")
    def search_visual_images_get(
        request: VisualSearchRequest = Depends(_query_visual_search_request),
    ) -> VisualSearchResponse:
        _, catalog, _ = resources()
        get_clip, visual = visual_resources()
        return _run_backend(lambda: search_images(request, get_clip, catalog, visual))

    @app.post("/search/multimodal")
    def search_unified_multimodal(request: MultimodalSearchRequest) -> MultimodalSearchResponse:
        get_encoder, catalog, vectors = resources()
        get_clip, visual = visual_resources()
        return _run_backend(
            lambda: search_multimodal(
                request,
                get_encoder,
                get_clip,
                catalog,
                vectors,
                visual_store=visual,
                keywords=keyword_store(),
            )
        )

    @app.get("/search/multimodal")
    def search_unified_multimodal_get(
        request: MultimodalSearchRequest = Depends(_query_multimodal_search_request),
    ) -> MultimodalSearchResponse:
        get_encoder, catalog, vectors = resources()
        get_clip, visual = visual_resources()
        return _run_backend(
            lambda: search_multimodal(
                request,
                get_encoder,
                get_clip,
                catalog,
                vectors,
                visual_store=visual,
                keywords=keyword_store(),
            )
        )

    @app.get("/history")
    def list_search_history(
        limit: int = Query(default=20, ge=1, le=100),
        mode: SearchMode | None = Query(default=None),
    ) -> HistoryListResponse:
        store = history_store()
        return _run_backend(lambda: HistoryListResponse(
            history=[HistoryItemResponse(**asdict(entry)) for entry in store.list_history(limit=limit, mode=mode)]
        ))

    @app.post("/history/{history_id}/run")
    def rerun_history_query(
        history_id: int = ApiPath(..., ge=1),
        overrides: RunQueryOverrides | None = Body(default=None),
    ) -> PaginatedSearchResponse | FileSearchResponse:
        store = history_store()

        def run():
            entry = store.get_history(history_id)
            if entry is None:
                raise HTTPException(404, f"History entry {history_id} was not found.")
            req = apply_overrides(entry.request, overrides)
            return execute_search(req, mode=entry.mode, grouped=entry.grouped)

        return _run_backend(run)

    @app.delete("/history/{history_id}")
    def delete_history_entry(history_id: int = ApiPath(..., ge=1)) -> ClearHistoryResponse:
        store = history_store()

        def remove():
            if not store.delete_history(history_id):
                raise HTTPException(404, f"History entry {history_id} was not found.")
            return ClearHistoryResponse(deleted=1)

        return _run_backend(remove)

    @app.delete("/history")
    def clear_search_history() -> ClearHistoryResponse:
        store = history_store()
        return _run_backend(lambda: ClearHistoryResponse(deleted=store.clear_history()))

    @app.get("/queries")
    def list_saved_queries() -> SavedQueriesListResponse:
        store = history_store()
        return _run_backend(lambda: SavedQueriesListResponse(
            queries=[SavedQueryResponse(**asdict(entry)) for entry in store.list_saved_queries()]
        ))

    @app.post("/queries")
    def create_saved_query(payload: SavedQueryCreateRequest) -> SavedQueryResponse:
        store = history_store()

        def create():
            try:
                entry = store.save_query(
                    name=payload.name,
                    mode=payload.mode,
                    grouped=payload.grouped,
                    description=payload.description,
                    request_data=payload.request.model_dump(exclude_none=True),
                )
            except DuplicateQueryNameError as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return SavedQueryResponse(**asdict(entry))

        return _run_backend(create)

    @app.get("/queries/{query_id}")
    def get_saved_query(query_id: int = ApiPath(..., ge=1)) -> SavedQueryResponse:
        store = history_store()

        def load():
            entry = store.get_saved_query(query_id)
            if entry is None:
                raise HTTPException(404, f"Saved query {query_id} was not found.")
            return SavedQueryResponse(**asdict(entry))

        return _run_backend(load)

    @app.post("/queries/{query_id}/run")
    def run_saved_query(
        query_id: int = ApiPath(..., ge=1),
        overrides: RunQueryOverrides | None = Body(default=None),
    ) -> PaginatedSearchResponse | FileSearchResponse:
        store = history_store()

        def run():
            entry = store.get_saved_query(query_id)
            if entry is None:
                raise HTTPException(404, f"Saved query {query_id} was not found.")
            req = apply_overrides(entry.request, overrides)
            result = execute_search(req, mode=entry.mode, grouped=entry.grouped)
            store.mark_saved_query_used(query_id)
            return result

        return _run_backend(run)

    @app.delete("/queries/{query_id}")
    def delete_saved_query(query_id: int = ApiPath(..., ge=1)) -> ClearHistoryResponse:
        store = history_store()

        def remove():
            if not store.delete_saved_query(query_id):
                raise HTTPException(404, f"Saved query {query_id} was not found.")
            return ClearHistoryResponse(deleted=1)

        return _run_backend(remove)

    @app.get("/suggestions")
    def get_search_suggestions(
        q: str = Query(default=""),
        limit: int = Query(default=10, ge=1, le=50),
        project: list[str] | None = Query(default=None),
    ) -> SuggestionsListResponse:
        _, catalog, _ = resources()
        store = history_store()
        if "\x00" in q:
            raise HTTPException(422, "Query prefix must not contain null bytes.")
        try:
            projects = None if project is None else _normalize_projects(
                _collapse_query_param([_parse_query_int_or_str(p) for p in project])
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        def load():
            file_ids = catalog.filter_file_ids(projects=projects) if projects is not None else None
            items = store.suggestions(q, limit=limit, file_ids=file_ids)
            return SuggestionsListResponse(
                suggestions=[SuggestionResponse(**asdict(item)) for item in items]
            )

        return _run_backend(load)

    @app.get("/files/{file_id}")
    def read_file_metadata(file_id: str) -> FileMetadataResponse:
        _, catalog, _ = resources()

        def load():
            try:
                meta = get_file_metadata(catalog, file_id)
            except CatalogFileNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            except (UnsafeFilePathError, ValueError) as exc:
                raise HTTPException(422, str(exc)) from exc
            return FileMetadataResponse(**asdict(meta))

        return _run_backend(load)

    @app.get("/files/{file_id}/preview")
    def read_file_preview(
        file_id: str,
        chunk_number: int | None = Query(default=None, ge=1),
        start_char: int | None = Query(default=None, ge=0),
        end_char: int | None = Query(default=None, ge=0),
        query: str | None = Query(default=None),
        max_chars: int = Query(default=1500, ge=100, le=8000),
        context_chars: int = Query(default=400, ge=0, le=4000),
    ) -> FilePreviewResponse:
        _, catalog, _ = resources()

        def load():
            try:
                preview = get_file_preview(
                    catalog,
                    file_id,
                    chunk_number=chunk_number,
                    start_char=start_char,
                    end_char=end_char,
                    query=query,
                    max_chars=max_chars,
                    context_chars=context_chars,
                )
            except CatalogFileNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            except (UnsafeFilePathError, ValueError) as exc:
                raise HTTPException(422, str(exc)) from exc
            data = asdict(preview)
            data["highlights"] = [HighlightSpan(**h) for h in data["highlights"]]
            return FilePreviewResponse(**data)

        return _run_backend(load)

    return app


app = create_app()
