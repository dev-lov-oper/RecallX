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
from .scanner import IMAGE, ScannedFile

TEXT_COLLECTION = "text_chunks"
IMAGE_OCR_COLLECTION = "image_ocr"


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
        if "image_path" in chunk.ocr_metadata:
            metadata["image_path"] = str(chunk.ocr_metadata["image_path"])
    if chunk.file.kind == "image" and "image_path" not in metadata:
        metadata["image_path"] = str(file.path)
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


def open_collection(client: chromadb.ClientAPI, name: str, model: dict, *, close_on_mismatch: bool = True):
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=None,
        metadata=model,
        configuration={"hnsw": {"space": "cosine"}},
    )
    if collection.metadata != model:
        if close_on_mismatch:
            client.close()
        raise ValueError(f"The {name} collection uses a different embedding model")
    return collection


def _collections_for_where(where: dict | None) -> tuple[bool, bool]:
    """Determine which Chroma collections (text_chunks, image_ocr) can satisfy a filter."""
    if not where:
        return True, True
    if "$and" in where:
        results = [_collections_for_where(clause) for clause in where["$and"]]
        return all(r[0] for r in results), all(r[1] for r in results)
    if "$or" in where:
        results = [_collections_for_where(clause) for clause in where["$or"]]
        return any(r[0] for r in results), any(r[1] for r in results)
    if "kind" in where:
        spec = where["kind"]
        allowed = set(spec["$in"]) if isinstance(spec, dict) and "$in" in spec else {spec} if isinstance(spec, str) else None
        if allowed is not None:
            return bool(allowed - {"image"}), "image" in allowed
    if "extension" in where:
        spec = where["extension"]
        allowed = set(spec["$in"]) if isinstance(spec, dict) and "$in" in spec else {spec} if isinstance(spec, str) else None
        if allowed is not None:
            return bool(allowed - IMAGE), bool(allowed & IMAGE)
    return True, True


def _query_collection(collection, vector: list[float], limit: int, where: dict | None) -> list[SearchHit]:
    col_count = collection.count()
    if col_count == 0:
        return []
    kwargs = {} if where is None else {"where": where}
    rows = collection.query(
        query_embeddings=[vector],
        n_results=min(limit, col_count),
        include=["documents", "metadatas", "distances"],
        **kwargs,
    )
    return [
        SearchHit(_restore_chunk(document, metadata), distance)
        for document, metadata, distance in zip(
            rows["documents"][0], rows["metadatas"][0], rows["distances"][0], strict=True
        )
    ]


class TextChunkStore:
    def __init__(self, directory: Path | str):
        self._client = chromadb.PersistentClient(path=str(Path(directory).resolve()))
        model = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION}
        self._collection = open_collection(self._client, TEXT_COLLECTION, model)
        self._ocr_collection = open_collection(self._client, IMAGE_OCR_COLLECTION, model)
        self._batch_size = min(256, self._client.get_max_batch_size())

    @property
    def text_collection(self):
        return self._collection

    @property
    def image_ocr_collection(self):
        return self._ocr_collection

    def close(self) -> None:
        self._client.close()

    def text_count(self) -> int:
        return self._collection.count()

    def image_ocr_count(self) -> int:
        return self._ocr_collection.count()

    def count(self) -> int:
        return self._collection.count() + self._ocr_collection.count()

    def upsert(self, items: Iterable[EmbeddedChunk], *, sha256: str | dict[str, str] | None = None) -> None:
        """Insert or update chunks, routing image OCR chunks to the dedicated image_ocr collection."""
        for batch in batched(items, self._batch_size):
            text_batch: list[EmbeddedChunk] = []
            ocr_batch: list[EmbeddedChunk] = []
            for item in batch:
                _check_vector(item.vector)
                if item.chunk.file.kind == "image":
                    ocr_batch.append(item)
                else:
                    text_batch.append(item)
            for collection, target_batch in (
                (self._collection, text_batch),
                (self._ocr_collection, ocr_batch),
            ):
                if target_batch:
                    metadatas = []
                    for item in target_batch:
                        meta = _metadata(item.chunk)
                        digest = sha256.get(str(item.chunk.file_id)) if isinstance(sha256, dict) else sha256
                        if digest:
                            meta = {**meta, "sha256": digest}
                        metadatas.append(meta)
                    collection.upsert(
                        ids=[_id(item.chunk.file_id, item.chunk.chunk_number) for item in target_batch],
                        documents=[item.chunk.text for item in target_batch],
                        embeddings=[item.vector for item in target_batch],
                        metadatas=metadatas,
                    )

    def file_ids(self) -> set[str]:
        """Return distinct file_ids present across text_chunks and image_ocr."""
        ids: set[str] = set()
        for collection in (self._collection, self._ocr_collection):
            if collection.count() == 0:
                continue
            rows = collection.get(include=["metadatas"])
            for meta in rows.get("metadatas") or ():
                if meta and meta.get("file_id") is not None:
                    ids.add(str(meta["file_id"]))
        return ids

    def get_by_sha256(self, sha256_digest: str, *, kind: str | None = None) -> list[EmbeddedChunk]:
        """Return stored embedded chunks for the first indexed file matching sha256_digest."""
        if not sha256_digest:
            return []
        collection = self._ocr_collection if kind == "image" else self._collection
        if collection.count() == 0:
            return []
        rows = collection.get(
            where={"sha256": sha256_digest},
            include=["documents", "metadatas", "embeddings"],
        )
        ids = rows.get("ids") or []
        if not ids:
            return []
        target_file_id: str | None = None
        matched: list[EmbeddedChunk] = []
        for doc, meta, vec in zip(rows["documents"], rows["metadatas"], rows["embeddings"]):
            if not meta:
                continue
            row_file_id = str(meta.get("file_id", ""))
            if target_file_id is None:
                target_file_id = row_file_id
            if row_file_id != target_file_id:
                continue
            chunk = _restore_chunk(doc, meta)
            vector = vec.tolist() if hasattr(vec, "tolist") else list(vec)
            matched.append(EmbeddedChunk(chunk, vector))
        matched.sort(key=lambda item: item.chunk.chunk_number)
        return matched

    def get(self, file_id: int | str, chunk_number: int) -> EmbeddedChunk | None:
        record_id = _id(file_id, chunk_number)
        for collection in (self._collection, self._ocr_collection):
            if collection.count() == 0:
                continue
            try:
                rows = collection.get(ids=[record_id], include=["documents", "metadatas", "embeddings"])
            except Exception as exc:
                if "hnsw segment reader" in str(exc).casefold():
                    continue
                raise
            if rows["ids"]:
                chunk = _restore_chunk(rows["documents"][0], rows["metadatas"][0])
                return EmbeddedChunk(chunk, rows["embeddings"][0].tolist())
        return None

    def _search_one(self, collection, vector: list[float], limit: int, where: dict | None) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if where is not None and (not isinstance(where, dict) or not where):
            raise ValueError("where must be a non-empty dictionary")
        _check_vector(vector)
        return _query_collection(collection, vector, limit, where)

    def search_text_chunks(self, vector: list[float], limit: int = 5, *,
                           where: dict | None = None) -> list[SearchHit]:
        """Retrieve nearest chunks exclusively from the text_chunks collection."""
        return self._search_one(self._collection, vector, limit, where)

    def search_image_ocr(self, vector: list[float], limit: int = 5, *,
                         where: dict | None = None) -> list[SearchHit]:
        """Retrieve nearest chunks exclusively from the image_ocr collection."""
        return self._search_one(self._ocr_collection, vector, limit, where)

    def search(self, vector: list[float], limit: int = 5, *,
               where: dict | None = None) -> list[SearchHit]:
        """Retrieve nearest chunks across active collections in ascending cosine-distance order."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if where is not None and (not isinstance(where, dict) or not where):
            raise ValueError("where must be a non-empty dictionary")
        _check_vector(vector)
        use_text, use_ocr = _collections_for_where(where)
        hits: list[SearchHit] = []
        if use_text:
            hits.extend(_query_collection(self._collection, vector, limit, where))
        if use_ocr:
            hits.extend(_query_collection(self._ocr_collection, vector, limit, where))
        hits.sort(key=lambda hit: (hit.distance, str(hit.chunk.file_id), hit.chunk.chunk_number))
        return hits[:limit]

    def _delete_where_present(self, collection, file_id: int | str) -> None:
        if collection.count() == 0:
            return
        rows = collection.get(where={"file_id": file_id}, include=[])
        if rows["ids"]:
            collection.delete(ids=rows["ids"])

    def delete(self, file_id: int | str, chunk_number: int) -> None:
        record_id = _id(file_id, chunk_number)
        if self._collection.count():
            self._collection.delete(ids=[record_id])
        if self._ocr_collection.count():
            self._ocr_collection.delete(ids=[record_id])

    def delete_file(self, file_id: int | str) -> None:
        self._delete_where_present(self._collection, file_id)
        self._delete_where_present(self._ocr_collection, file_id)
