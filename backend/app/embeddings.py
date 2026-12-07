"""Local CPU embeddings for RecallX documents and search queries."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched

from sentence_transformers import SentenceTransformer

from .chunking import TextChunk


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: TextChunk
    vector: list[float]


class TextEmbedder:
    """Reuse one instance for indexing and search. Weights are cached on first use."""

    def __init__(self, batch_size: int = 32, *, local_files_only: bool = False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._batch_size = batch_size
        self._model = SentenceTransformer(
            MODEL_ID, revision=MODEL_REVISION, device="cpu", local_files_only=local_files_only
        )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).tolist()

    def embed_chunks(self, chunks: Iterable[TextChunk]) -> Iterator[EmbeddedChunk]:
        """Yield one normalized vector per chunk, retaining input order and metadata."""
        for batch in batched(chunks, self._batch_size):
            vectors = self._encode([chunk.text for chunk in batch])
            for chunk, vector in zip(batch, vectors, strict=True):
                yield EmbeddedChunk(chunk, vector)

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("query must contain text")
        return self._encode([query])[0]
