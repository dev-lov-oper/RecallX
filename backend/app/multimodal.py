"""Unified multimodal search across text_chunks, image_ocr, image_visual, and optional FTS5."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictBool, StrictStr, StringConstraints, field_validator, model_validator

from .clip_embeddings import ClipEmbedder
from .embeddings import TextEmbedder
from .extraction_types import DocxBlock
from .files import UnsafeFilePathError, resolve_catalog_path
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore
from .scanner import IMAGE
from .search import (
    HighlightSpan,
    SUPPORTED_KINDS,
    _FilterFieldsMixin,
    _build_chroma_where,
    _ensure_items,
    _normalize_categories,
    _normalize_directories,
    _normalize_extensions,
    _normalize_file_types,
    _normalize_projects,
    _paginate,
    _parse_modified_timestamp,
    _row_project,
    _validate_non_bool_float,
)
from .snippets import SnippetConfig, generate_snippet
from .vector_store import TextChunkStore
from .visual_store import VisualImageStore

SearchCollection = Literal["text_chunks", "image_ocr", "image_visual", "keyword"]
ResultType = Literal["document", "code", "image"]
_RESULT_TYPE_TO_KIND: dict[str, str] = {
    "document": "text",
    "code": "source",
    "image": "image",
}
_KIND_TO_RESULT_TYPE: dict[str, ResultType] = {
    "text": "document",
    "source": "code",
    "image": "image",
}
_ALLOWED_COLLECTIONS = frozenset({"text_chunks", "image_ocr", "image_visual", "keyword"})
_MIN_VECTOR_SIGNAL = 0.15


def _normalize_result_types(value) -> list[str] | None:
    if value is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for item in _ensure_items(value, "result_type"):
        if not isinstance(item, str):
            raise ValueError("result_type must be a string or list of strings")
        text = item.strip().casefold()
        if text not in _RESULT_TYPE_TO_KIND:
            raise ValueError(f"unsupported result_type: {item!r} (expected 'document', 'code', or 'image')")
        kind = _RESULT_TYPE_TO_KIND[text]
        if kind not in seen:
            seen.add(kind)
            normalized.append(kind)
    return normalized


def _normalize_collections(value) -> list[str] | None:
    if value is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for item in _ensure_items(value, "collections"):
        if not isinstance(item, str):
            raise ValueError("collections must be a collection name or list of collection names")
        text = item.strip().casefold()
        if text not in _ALLOWED_COLLECTIONS:
            raise ValueError(
                f"unsupported collection: {item!r} (expected 'text_chunks', 'image_ocr', 'image_visual', or 'keyword')"
            )
        if text not in seen:
            seen.add(text)
            normalized.append(text)
    return normalized


class MultimodalSearchRequest(_FilterFieldsMixin):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=10, ge=1, le=100, strict=True)
    offset: int = Field(default=0, ge=0, le=100_000, strict=True)
    file_type: StrictStr | list[StrictStr] | None = None
    category: StrictStr | list[StrictStr] | None = None
    result_type: StrictStr | list[StrictStr] | None = None
    collections: StrictStr | list[StrictStr] | None = None
    include_keyword: StrictBool = True
    deduplicate_images: StrictBool = True
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    snippet_length: int = Field(default=320, ge=40, le=1000, strict=True)
    rrf_k: int = Field(default=60, ge=1, le=1000, strict=True)
    text_weight: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    ocr_weight: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    visual_weight: float = Field(default=1.0, ge=0.0, le=100.0, allow_inf_nan=False)
    keyword_weight: float = Field(default=0.75, ge=0.0, le=100.0, allow_inf_nan=False)

    @field_validator("min_score", "text_weight", "ocr_weight", "visual_weight", "keyword_weight", mode="before")
    @classmethod
    def _check_floats(cls, value):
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

    @field_validator("result_type", mode="before")
    @classmethod
    def _validate_result_type(cls, value):
        _normalize_result_types(value)
        return value

    @field_validator("collections", mode="before")
    @classmethod
    def _validate_collections(cls, value):
        _normalize_collections(value)
        return value

    @model_validator(mode="after")
    def _validate_weights(self):
        total = self.text_weight + self.ocr_weight + self.visual_weight + (
            self.keyword_weight if self.include_keyword else 0.0
        )
        if total <= 0.0:
            raise ValueError("at least one retrieval weight must be positive")
        return self


class MultimodalSearchResult(BaseModel):
    file_id: str
    directory_id: int
    project_id: int
    project: str
    path: str
    file_uri: str
    relative_path: str
    file_name: str
    kind: str
    result_type: ResultType
    extension: str
    modified_ns: int
    source_collection: SearchCollection
    matched_sources: list[SearchCollection]
    source_scores: dict[str, float]
    score: float
    chunk_number: int | None = None
    start_char: int | None = None
    end_char: int | None = None
    snippet: str = ""
    highlighted_snippet: str = ""
    highlights: list[HighlightSpan] = Field(default_factory=list)
    snippet_start_char: int | None = None
    snippet_end_char: int | None = None
    page_number: int | None = None
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_metadata: dict[str, str | int] | None = None
    docx_block: DocxBlock | None = None
    ocr_confidence: float | None = None
    ocr_metadata: dict[str, str | int | float] | None = None
    image_format: str | None = None
    width: int | None = None
    height: int | None = None
    dimensions: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    duplicate_of: str | None = None


class MultimodalSearchResponse(BaseModel):
    results: list[MultimodalSearchResult]
    limit: int
    offset: int
    has_more: bool


def _allowed_kinds_for_request(file_types: list[str] | None, categories: list[str] | None,
                               extensions: list[str] | None, result_kinds: list[str] | None) -> set[str]:
    allowed = set(SUPPORTED_KINDS)
    if result_kinds is not None:
        allowed &= set(result_kinds)
    if categories is not None:
        allowed &= set(categories)
    if file_types:
        ft_kinds = {ft for ft in file_types if ft in SUPPORTED_KINDS}
        ft_exts = {ft for ft in file_types if ft not in SUPPORTED_KINDS}
        inferred = set(ft_kinds)
        for ext in ft_exts:
            inferred.add("image" if ext in IMAGE else "source" if ext not in {".pdf", ".docx", ".md", ".txt"} else "text")
        if ft_exts:
            # Extensions outside text/source classification might belong to either text or source,
            # so only rule out "image" if no image extension was specified.
            if not (ft_exts & IMAGE) and not ft_kinds:
                inferred = {"text", "source"}
            elif (ft_exts & IMAGE) and len(ft_exts) == len(ft_exts & IMAGE) and not ft_kinds:
                inferred = {"image"}
            elif not ft_kinds:
                inferred = set(SUPPORTED_KINDS)
        allowed &= inferred
    if extensions:
        ext_set = set(extensions)
        if not (ext_set & IMAGE):
            allowed.discard("image")
        elif ext_set <= IMAGE:
            allowed &= {"image"}
    return allowed


def _result_type_for_kind(kind: str) -> ResultType:
    return _KIND_TO_RESULT_TYPE.get(kind, "document")


def _safe_uri(path: Path) -> str:
    return path.as_uri() if path.is_absolute() else str(path)


def _merge_key(file_id: str, kind: str, chunk_number: int | None) -> tuple:
    # Keep OCR and visual hits for the same image file unified into one result entry,
    # while keeping distinct document/code chunks individually addressable.
    if kind == "image":
        return ("image", file_id)
    return ("chunk", file_id, chunk_number or 1)


def _chunk_candidate_payload(
    *,
    source: SearchCollection,
    raw_score: float,
    file_id: str,
    directory_id: int,
    project: str,
    root_path: str,
    relative_path: str,
    kind: str,
    extension: str,
    modified_ns: int,
    chunk_number: int,
    start_char: int,
    end_char: int,
    text: str,
    query: str,
    snippet_config: SnippetConfig,
    page_number: int | None,
    pdf_metadata: dict | None,
    docx_block: DocxBlock | None,
    docx_metadata: dict | None,
    ocr_confidence: float | None,
    ocr_metadata: dict | None,
) -> tuple[tuple, dict]:
    safe_path = resolve_catalog_path(root_path, relative_path, require_absolute_root=False)
    contextual = generate_snippet(text, query, base_char=start_char, config=snippet_config)
    payload = {
        "file_id": file_id,
        "directory_id": directory_id,
        "project_id": directory_id,
        "project": project,
        "path": str(safe_path),
        "file_uri": _safe_uri(safe_path),
        "relative_path": relative_path,
        "file_name": safe_path.name,
        "kind": kind,
        "result_type": _result_type_for_kind(kind),
        "extension": extension,
        "modified_ns": modified_ns,
        "chunk_number": chunk_number,
        "start_char": start_char,
        "end_char": end_char,
        "snippet": contextual.text,
        "highlighted_snippet": contextual.highlighted_text,
        "highlights": [HighlightSpan(start=h.start, end=h.end, text=h.text) for h in contextual.highlights],
        "snippet_start_char": contextual.start_char,
        "snippet_end_char": contextual.end_char,
        "page_number": page_number,
        "pdf_metadata": pdf_metadata,
        "docx_block": docx_block,
        "docx_metadata": docx_metadata,
        "ocr_confidence": ocr_confidence,
        "ocr_metadata": ocr_metadata,
    }
    return _merge_key(file_id, kind, chunk_number), {"source": source, "raw_score": raw_score, "fields": payload}


def _collect_text_lane(
    collection_name: Literal["text_chunks", "image_ocr"],
    query_vector: list[float],
    where: dict | None,
    pool_limit: int,
    query_text: str,
    snippet_config: SnippetConfig,
    catalog: MetadataStore,
    vectors: TextChunkStore,
) -> list[tuple[tuple, dict]]:
    hits = (
        vectors.search_text_chunks(query_vector, limit=pool_limit, where=where)
        if collection_name == "text_chunks"
        else vectors.search_image_ocr(query_vector, limit=pool_limit, where=where)
    )
    if not hits:
        return []
    files = catalog.indexed_files(hit.chunk.file_id for hit in hits)
    candidates: list[tuple[tuple, dict]] = []
    for hit in hits:
        chunk = hit.chunk
        row = files.get(chunk.file_id)
        if row is None or chunk.file.modified_ns != row["modified_ns"]:
            continue
        try:
            candidates.append(
                _chunk_candidate_payload(
                    source=collection_name,
                    raw_score=1.0 - hit.distance,
                    file_id=row["id"],
                    directory_id=row["directory_id"],
                    project=_row_project(row),
                    root_path=row["root_path"],
                    relative_path=row["relative_path"],
                    kind=chunk.file.kind,
                    extension=chunk.file.extension,
                    modified_ns=row["modified_ns"],
                    chunk_number=chunk.chunk_number,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    text=chunk.text,
                    query=query_text,
                    snippet_config=snippet_config,
                    page_number=chunk.page_number,
                    pdf_metadata=chunk.pdf_metadata,
                    docx_block=chunk.docx_block,
                    docx_metadata=chunk.docx_metadata,
                    ocr_confidence=chunk.ocr_confidence,
                    ocr_metadata=chunk.ocr_metadata,
                )
            )
        except UnsafeFilePathError:
            continue
    return candidates


def _collect_visual_lane(
    query_vector: list[float],
    where: dict | None,
    pool_limit: int,
    deduplicate: bool,
    catalog: MetadataStore,
    visual_store: VisualImageStore,
) -> list[tuple[tuple, dict]]:
    hits = visual_store.search(query_vector, limit=pool_limit, where=where, deduplicate=deduplicate)
    if not hits:
        return []
    files = catalog.indexed_files(hit.record.file_id for hit in hits)
    candidates: list[tuple[tuple, dict]] = []
    for hit in hits:
        rec = hit.record
        row = files.get(rec.file_id)
        if row is None or rec.modified_ns != row["modified_ns"]:
            continue
        try:
            safe_path = resolve_catalog_path(row["root_path"], row["relative_path"], require_absolute_root=False)
        except UnsafeFilePathError:
            continue
        payload = {
            "file_id": row["id"],
            "directory_id": row["directory_id"],
            "project_id": row["directory_id"],
            "project": _row_project(row),
            "path": str(safe_path),
            "file_uri": _safe_uri(safe_path),
            "relative_path": row["relative_path"],
            "file_name": safe_path.name,
            "kind": "image",
            "result_type": "image",
            "extension": rec.extension,
            "modified_ns": row["modified_ns"],
            "image_format": rec.image_format,
            "width": rec.width,
            "height": rec.height,
            "dimensions": f"{rec.width}x{rec.height}",
            "size_bytes": rec.size_bytes,
            "sha256": rec.sha256,
            "duplicate_of": rec.duplicate_of,
        }
        candidates.append((_merge_key(row["id"], "image", None), {
            "source": "image_visual",
            "raw_score": 1.0 - hit.distance,
            "fields": payload,
        }))
    return candidates


def _collect_keyword_lane(
    query_text: str,
    pool_limit: int,
    filter_args: dict,
    snippet_config: SnippetConfig,
    keywords: KeywordChunkStore,
) -> list[tuple[tuple, dict]]:
    if not keywords.count():
        return []
    hits = keywords.search(query_text, limit=pool_limit, **filter_args)
    candidates: list[tuple[tuple, dict]] = []
    for hit in hits:
        try:
            candidates.append(
                _chunk_candidate_payload(
                    source="keyword",
                    raw_score=hit.score,
                    file_id=hit.file_id,
                    directory_id=hit.directory_id,
                    project=hit.project,
                    root_path=hit.root_path,
                    relative_path=hit.relative_path,
                    kind=hit.kind,
                    extension=hit.extension,
                    modified_ns=hit.modified_ns,
                    chunk_number=hit.chunk_number,
                    start_char=hit.start_char,
                    end_char=hit.end_char,
                    text=hit.text,
                    query=query_text,
                    snippet_config=snippet_config,
                    page_number=hit.page_number,
                    pdf_metadata=hit.pdf_metadata,
                    docx_block=hit.docx_block,
                    docx_metadata=hit.docx_metadata,
                    ocr_confidence=hit.ocr_confidence,
                    ocr_metadata=hit.ocr_metadata,
                )
            )
        except UnsafeFilePathError:
            continue
    return candidates


def _fuse_multimodal_lanes(
    lane_entries: list[tuple[SearchCollection, float, list[tuple[tuple, dict]]]],
    *,
    rrf_k: int,
) -> list[MultimodalSearchResult]:
    active_weights = [weight for _, weight, items in lane_entries if weight > 0.0 and items]
    if not active_weights:
        return []
    max_rrf = sum(active_weights) / (rrf_k + 1)

    merged: dict[tuple, dict] = {}
    for source_name, weight, items in lane_entries:
        if weight <= 0.0 or not items:
            continue
        seen_keys: set[tuple] = set()
        rank = 0
        for key, candidate in items:
            if key in seen_keys:
                continue
            seen_keys.add(key)
            rank += 1
            raw_score = candidate["raw_score"]
            # Avoid letting weak noise candidates from a dense vector lane outrank
            # genuine matches in another modality, while keeping exact keyword hits eligible.
            min_signal = 0.0 if source_name == "keyword" else _MIN_VECTOR_SIGNAL
            effective_weight = weight if raw_score >= min_signal and raw_score > 0.0 else weight * 1e-4
            contribution = effective_weight / (rrf_k + rank)
            entry = merged.get(key)
            if entry is None:
                merged[key] = {
                    "rrf": contribution,
                    "contributions": {source_name: contribution},
                    "matched_sources": [source_name],
                    "source_scores": {source_name: candidate["raw_score"]},
                    "fields": dict(candidate["fields"]),
                }
            else:
                entry["rrf"] += contribution
                entry["contributions"][source_name] = entry["contributions"].get(source_name, 0.0) + contribution
                if source_name not in entry["matched_sources"]:
                    entry["matched_sources"].append(source_name)
                entry["source_scores"][source_name] = candidate["raw_score"]
                # Preserve non-empty metadata fields from all contributing modalities.
                for field_name, field_value in candidate["fields"].items():
                    if field_value is not None and (field_name not in entry["fields"] or entry["fields"][field_name] in (None, "", [])):
                        entry["fields"][field_name] = field_value

    results: list[MultimodalSearchResult] = []
    for entry in merged.values():
        primary = max(entry["contributions"].items(), key=lambda pair: pair[1])[0]
        score = entry["rrf"] / max_rrf
        results.append(
            MultimodalSearchResult(
                **entry["fields"],
                source_collection=primary,
                matched_sources=entry["matched_sources"],
                source_scores=entry["source_scores"],
                score=score,
            )
        )
    results.sort(
        key=lambda item: (
            -round(item.score, 12),
            -max(item.source_scores.values(), default=0.0),
            item.directory_id,
            item.file_id,
            item.chunk_number or 0,
        )
    )
    return results


def search_multimodal(
    request: MultimodalSearchRequest,
    get_encoder: Callable[[], TextEmbedder],
    get_clip_encoder: Callable[[], ClipEmbedder] | None,
    catalog: MetadataStore,
    vectors: TextChunkStore,
    visual_store: VisualImageStore | None = None,
    keywords: KeywordChunkStore | None = None,
) -> MultimodalSearchResponse:
    """Search text_chunks, image_ocr, and image_visual separately and combine ranks without mixing vector spaces."""
    projects = _normalize_projects(request.project)
    directories = _normalize_directories(request.directory)
    file_types = _normalize_file_types(request.file_type)
    extensions = _normalize_extensions(request.extension)
    categories = _normalize_categories(request.category)
    result_kinds = _normalize_result_types(request.result_type)
    modified_after_ns = _parse_modified_timestamp(request.modified_after, end_of_day=False, label="modified_after")
    modified_before_ns = _parse_modified_timestamp(request.modified_before, end_of_day=True, label="modified_before")

    allowed_kinds = _allowed_kinds_for_request(file_types, categories, extensions, result_kinds)
    if not allowed_kinds:
        return MultimodalSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)

    requested_collections = set(_normalize_collections(request.collections) or _ALLOWED_COLLECTIONS)
    file_ids = None
    if projects is not None or directories is not None:
        file_ids = catalog.filter_file_ids(projects=projects or (), directories=directories or ())
        if not file_ids:
            return MultimodalSearchResponse(results=[], limit=request.limit, offset=request.offset, has_more=False)

    effective_categories = sorted(allowed_kinds) if len(allowed_kinds) < len(SUPPORTED_KINDS) else None
    text_kinds = sorted(allowed_kinds & {"text", "source"})
    text_where = _build_chroma_where(
        file_ids=file_ids,
        file_types=file_types,
        extensions=extensions,
        categories=text_kinds if len(text_kinds) < 2 else None,
        modified_after_ns=modified_after_ns,
        modified_before_ns=modified_before_ns,
    )
    image_where = _build_chroma_where(
        file_ids=file_ids,
        file_types=[ft for ft in file_types if ft not in ("text", "source")] if file_types else None,
        extensions=[ext for ext in extensions if ext in IMAGE] if extensions else None,
        categories=None,
        modified_after_ns=modified_after_ns,
        modified_before_ns=modified_before_ns,
    )

    pool_limit = max((request.offset + request.limit + 1) * 4, 25)
    snippet_config = SnippetConfig(
        max_length=request.snippet_length,
        context_padding=min(120, request.snippet_length // 3),
    )

    run_text = (
        "text_chunks" in requested_collections
        and request.text_weight > 0.0
        and bool(text_kinds)
        and vectors.text_count() > 0
    )
    run_ocr = (
        "image_ocr" in requested_collections
        and request.ocr_weight > 0.0
        and "image" in allowed_kinds
        and vectors.image_ocr_count() > 0
    )
    run_visual = (
        "image_visual" in requested_collections
        and request.visual_weight > 0.0
        and "image" in allowed_kinds
        and visual_store is not None
        and get_clip_encoder is not None
        and visual_store.count() > 0
    )
    run_keyword = (
        request.include_keyword
        and "keyword" in requested_collections
        and request.keyword_weight > 0.0
        and keywords is not None
        and keywords.count() > 0
    )

    minilm_vector = get_encoder().embed_query(request.query) if (run_text or run_ocr) else None
    clip_vector = get_clip_encoder().embed_query(request.query) if run_visual else None

    lane_entries: list[tuple[SearchCollection, float, list[tuple[tuple, dict]]]] = []
    if run_text and minilm_vector is not None:
        lane_entries.append((
            "text_chunks",
            request.text_weight,
            _collect_text_lane(
                "text_chunks", minilm_vector, text_where, pool_limit,
                request.query, snippet_config, catalog, vectors,
            ),
        ))
    if run_ocr and minilm_vector is not None:
        lane_entries.append((
            "image_ocr",
            request.ocr_weight,
            _collect_text_lane(
                "image_ocr", minilm_vector, image_where, pool_limit,
                request.query, snippet_config, catalog, vectors,
            ),
        ))
    if run_visual and clip_vector is not None and visual_store is not None:
        lane_entries.append((
            "image_visual",
            request.visual_weight,
            _collect_visual_lane(
                clip_vector, image_where, pool_limit, request.deduplicate_images, catalog, visual_store,
            ),
        ))
    if run_keyword and keywords is not None:
        kw_filter_args = {
            "file_ids": file_ids,
            "file_types": file_types,
            "extensions": extensions,
            "categories": effective_categories,
            "modified_after_ns": modified_after_ns,
            "modified_before_ns": modified_before_ns,
        }
        lane_entries.append((
            "keyword",
            request.keyword_weight,
            _collect_keyword_lane(request.query, pool_limit, kw_filter_args, snippet_config, keywords),
        ))

    fused = _fuse_multimodal_lanes(lane_entries, rrf_k=request.rrf_k)
    if request.min_score is not None:
        fused = [item for item in fused if item.score >= request.min_score]
    page, has_more = _paginate(fused, request)
    return MultimodalSearchResponse(
        results=page,
        limit=request.limit,
        offset=request.offset,
        has_more=has_more,
    )
