"""Rank persisted chunks with the same local encoder used during indexing."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from .embeddings import TextEmbedder
from .metadata import MetadataStore
from .vector_store import TextChunkStore


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    limit: int = Field(default=5, ge=1, le=100, strict=True)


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


def search(request: SearchRequest, get_encoder: Callable[[], TextEmbedder], catalog: MetadataStore,
           vectors: TextChunkStore) -> SearchResponse:
    count = vectors.count()
    if not count:
        return SearchResponse(results=[])
    vector = get_encoder().embed_query(request.query)
    candidates = min(request.limit, count)
    while True:
        hits = vectors.search(vector, limit=candidates)
        files = catalog.indexed_files(hit.chunk.file_id for hit in hits)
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
            if len(results) == request.limit:
                return SearchResponse(results=results)
        if candidates >= count or len(hits) < candidates:
            return SearchResponse(results=results)
        # Stale or unmanaged vectors can occupy the first nearest-neighbor slots.
        candidates = min(2 * candidates, count)
