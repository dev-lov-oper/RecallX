"""Persistent local vector storage for RecallX text chunks."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import batched
from math import isfinite
from pathlib import Path

import chromadb

from .chunking import TextChunk
from .extraction_types import DocxBlock
from .embeddings import MODEL_ID, MODEL_REVISION, EmbeddedChunk
from .scanner import ScannedFile


def _id(file_id: int | str, number: int) -> str:
    # JSON preserves the distinction between a numeric ID and a string ID.
    return json.dumps([file_id, number], ensure_ascii=True, separators=(",", ":"))


def _metadata(chunk: TextChunk) -> dict:
    file = chunk.file
    metadata = {
        "file_id": chunk.file_id, "chunk_number": chunk.chunk_number,
        "path": str(file.path), "relative_path": str(file.relative_path),
        "kind": file.kind, "extension": file.extension, "size_bytes": file.size_bytes,
        "modified_ns": file.modified_ns, "start_char": chunk.start_char,
        "end_char": chunk.end_char, "extraction_status": chunk.extraction_status,
        "encoding": chunk.encoding or "",
    }
    if chunk.page_number is not None:
        metadata.update(page_number=chunk.page_number, pdf_metadata=json.dumps(chunk.pdf_metadata))
    if chunk.docx_block is not None:
        metadata.update(docx_block=json.dumps(asdict(chunk.docx_block)),
                        docx_metadata=json.dumps(chunk.docx_metadata))
    if chunk.ocr_metadata is not None:
        metadata["ocr_metadata"] = json.dumps(chunk.ocr_metadata)
    if chunk.ocr_confidence is not None:
        metadata["ocr_confidence"] = chunk.ocr_confidence
    return metadata


def _restore_chunk(document: str, metadata: dict) -> TextChunk:
    file = ScannedFile(
        Path(metadata["path"]), Path(metadata["relative_path"]), metadata["kind"],
        metadata["extension"], metadata["size_bytes"], metadata["modified_ns"],
    )
    return TextChunk(
        file_id=metadata["file_id"], file=file, chunk_number=metadata["chunk_number"],
        start_char=metadata["start_char"], end_char=metadata["end_char"], text=document,
        encoding=metadata["encoding"] or None, extraction_status=metadata["extraction_status"],
        page_number=metadata.get("page_number"),
        docx_block=DocxBlock(**json.loads(metadata["docx_block"])) if "docx_block" in metadata else None,
        docx_metadata=json.loads(metadata["docx_metadata"]) if "docx_metadata" in metadata else None,
        pdf_metadata=json.loads(metadata["pdf_metadata"]) if "pdf_metadata" in metadata else None,
        ocr_confidence=metadata.get("ocr_confidence"),
        ocr_metadata=json.loads(metadata["ocr_metadata"]) if "ocr_metadata" in metadata else None,
    )


def _check_vector(vector: list[float]) -> None:
    if len(vector) != 384 or not all(map(isfinite, vector)) or not any(vector):
        raise ValueError("MiniLM requires a nonzero vector of 384 finite values")


@dataclass(frozen=True)
class SearchHit:
    chunk: TextChunk
    distance: float


class TextChunkStore:
    def __init__(self, directory: Path | str):
        self._client = chromadb.PersistentClient(path=str(Path(directory).resolve()))
        model = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION}
        self._collection = self._client.get_or_create_collection(
            name="text_chunks", embedding_function=None, metadata=model,
            configuration={"hnsw": {"space": "cosine"}},
        )
        if self._collection.metadata != model:
            self._client.close()
            raise ValueError("The text_chunks collection uses a different embedding model")
        self._batch_size = min(256, self._client.get_max_batch_size())

    def close(self) -> None:
        self._client.close()

    def count(self) -> int:
        return self._collection.count()

    def upsert(self, items: Iterable[EmbeddedChunk]) -> None:
        """Insert or update by (file ID, chunk number). Completed batches can be retried."""
        for batch in batched(items, self._batch_size):
            for item in batch:
                _check_vector(item.vector)
            self._collection.upsert(
                ids=[_id(item.chunk.file_id, item.chunk.chunk_number) for item in batch],
                documents=[item.chunk.text for item in batch],
                embeddings=[item.vector for item in batch],
                metadatas=[_metadata(item.chunk) for item in batch],
            )

    def get(self, file_id: int | str, chunk_number: int) -> EmbeddedChunk | None:
        rows = self._collection.get(ids=[_id(file_id, chunk_number)],
                                    include=["documents", "metadatas", "embeddings"])
        if not rows["ids"]:
            return None
        chunk = _restore_chunk(rows["documents"][0], rows["metadatas"][0])
        return EmbeddedChunk(chunk, rows["embeddings"][0].tolist())

    def search(self, vector: list[float], limit: int = 5, *,
               where: dict | None = None) -> list[SearchHit]:
        """Retrieve nearest chunks in ascending cosine-distance order."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if where is not None and (not isinstance(where, dict) or not where):
            raise ValueError("where must be a non-empty dictionary")
        _check_vector(vector)
        kwargs = {} if where is None else {"where": where}
        rows = self._collection.query(query_embeddings=[vector], n_results=limit,
                                      include=["documents", "metadatas", "distances"], **kwargs)
        return [
            SearchHit(_restore_chunk(document, metadata), distance)
            for document, metadata, distance in zip(
                rows["documents"][0], rows["metadatas"][0], rows["distances"][0], strict=True
            )
        ]

    def delete(self, file_id: int | str, chunk_number: int) -> None:
        self._collection.delete(ids=[_id(file_id, chunk_number)])

    def delete_file(self, file_id: int | str) -> None:
        self._collection.delete(where={"file_id": file_id})
