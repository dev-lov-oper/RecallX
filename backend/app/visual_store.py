"""Persistent local ChromaDB storage for CLIP visual image embeddings."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import chromadb

from .clip_embeddings import (
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL_ID,
    CLIP_MODEL_REVISION,
    validate_clip_vector,
)
from .vector_store import open_collection

IMAGE_VISUAL_COLLECTION = "image_visual"


@dataclass(frozen=True)
class VisualImageRecord:
    """Indexed visual image record paired with path, dimension, project, and hash metadata."""

    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    extension: str
    image_format: str
    width: int
    height: int
    size_bytes: int
    modified_ns: int
    sha256: str
    duplicate_of: str | None = None


@dataclass(frozen=True)
class VisualSearchHit:
    record: VisualImageRecord
    distance: float


def _visual_document(record: VisualImageRecord) -> str:
    return (
        f"{Path(record.relative_path).as_posix()} "
        f"({record.width}x{record.height} {record.image_format})"
    )


def _visual_metadata(record: VisualImageRecord) -> dict[str, str | int]:
    return {
        "file_id": record.file_id,
        "directory_id": record.directory_id,
        "project_id": record.directory_id,
        "project": record.project,
        "path": record.path,
        "image_path": record.path,
        "relative_path": record.relative_path,
        "file_name": Path(record.path).name,
        "kind": "image",
        "extension": record.extension,
        "format": record.image_format,
        "width": record.width,
        "height": record.height,
        "dimensions": f"{record.width}x{record.height}",
        "size_bytes": record.size_bytes,
        "modified_ns": record.modified_ns,
        "sha256": record.sha256,
        "duplicate_of": record.duplicate_of or "",
    }


def _restore_record(metadata: dict) -> VisualImageRecord:
    return VisualImageRecord(
        file_id=metadata["file_id"],
        directory_id=int(metadata["directory_id"]),
        project=metadata["project"],
        path=metadata["path"],
        relative_path=metadata["relative_path"],
        extension=metadata["extension"],
        image_format=metadata["format"],
        width=int(metadata["width"]),
        height=int(metadata["height"]),
        size_bytes=int(metadata["size_bytes"]),
        modified_ns=int(metadata["modified_ns"]),
        sha256=metadata["sha256"],
        duplicate_of=metadata.get("duplicate_of") or None,
    )


class VisualImageStore:
    """Dedicated image_visual ChromaDB collection storing 512-d CLIP embeddings."""

    def __init__(self, directory: Path | str | None = None, *, client: chromadb.ClientAPI | None = None):
        if client is not None and directory is not None:
            raise ValueError("Specify either directory or client, not both")
        if client is None and directory is None:
            raise ValueError("directory or client is required")
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else chromadb.PersistentClient(path=str(Path(directory).resolve()))
        )
        model = {
            "model_id": CLIP_MODEL_ID,
            "model_revision": CLIP_MODEL_REVISION,
            "embedding_dimension": CLIP_EMBEDDING_DIM,
        }
        self._collection = open_collection(
            self._client,
            IMAGE_VISUAL_COLLECTION,
            model,
            close_on_mismatch=self._owns_client,
        )
        self._batch_size = min(256, self._client.get_max_batch_size())

    @property
    def collection(self):
        return self._collection

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def count(self) -> int:
        return self._collection.count()

    def upsert(self, items: Iterable[tuple[VisualImageRecord, list[float]]]) -> None:
        """Persist visual image records and validated 512-d CLIP vectors into image_visual."""
        for batch in batched(items, self._batch_size):
            vectors = [validate_clip_vector(vector) for _, vector in batch]
            records = [record for record, _ in batch]
            self._collection.upsert(
                ids=[record.file_id for record in records],
                documents=[_visual_document(record) for record in records],
                embeddings=vectors,
                metadatas=[_visual_metadata(record) for record in records],
            )

    def get(self, file_id: str) -> tuple[VisualImageRecord, list[float]] | None:
        rows = self._collection.get(
            ids=[file_id],
            include=["metadatas", "embeddings"],
        )
        if not rows["ids"]:
            return None
        return _restore_record(rows["metadatas"][0]), rows["embeddings"][0].tolist()

    def get_by_sha256(self, sha256_digest: str) -> tuple[VisualImageRecord, list[float]] | None:
        """Look up an existing indexed image with matching SHA-256 content hash."""
        if not sha256_digest or self._collection.count() == 0:
            return None
        rows = self._collection.get(
            where={"sha256": sha256_digest},
            limit=1,
            include=["metadatas", "embeddings"],
        )
        if not rows["ids"]:
            return None
        return _restore_record(rows["metadatas"][0]), rows["embeddings"][0].tolist()

    def file_ids(self) -> set[str]:
        rows = self._collection.get(include=[])
        return set(rows["ids"])

    def list_records(self) -> list[VisualImageRecord]:
        rows = self._collection.get(include=["metadatas"])
        return [_restore_record(meta) for meta in rows["metadatas"]]

    def find_duplicates(self) -> dict[str, list[VisualImageRecord]]:
        """Group visually indexed images sharing identical SHA-256 content hashes."""
        by_hash: dict[str, list[VisualImageRecord]] = defaultdict(list)
        for record in self.list_records():
            by_hash[record.sha256].append(record)
        return {
            digest: sorted(
                group,
                key=lambda rec: (rec.duplicate_of is not None, rec.directory_id, rec.relative_path, rec.file_id),
            )
            for digest, group in by_hash.items()
            if len(group) > 1
        }

    def search(
        self,
        vector: list[float],
        limit: int = 5,
        *,
        where: dict | None = None,
        deduplicate: bool = True,
    ) -> list[VisualSearchHit]:
        """Retrieve nearest visual images in ascending cosine distance, optionally deduplicating hashes."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if where is not None and (not isinstance(where, dict) or not where):
            raise ValueError("where must be a non-empty dictionary")
        query_vec = validate_clip_vector(vector)
        total = self._collection.count()
        if total == 0:
            return []
        fetch = total if deduplicate else min(limit, total)
        kwargs = {} if where is None else {"where": where}
        rows = self._collection.query(
            query_embeddings=[query_vec],
            n_results=fetch,
            include=["metadatas", "distances"],
            **kwargs,
        )
        hits = [
            VisualSearchHit(_restore_record(meta), distance)
            for meta, distance in zip(rows["metadatas"][0], rows["distances"][0], strict=True)
        ]
        hits.sort(
            key=lambda hit: (
                hit.distance,
                hit.record.duplicate_of is not None,
                hit.record.directory_id,
                hit.record.relative_path,
                hit.record.file_id,
            )
        )
        if not deduplicate:
            return hits[:limit]
        unique: list[VisualSearchHit] = []
        seen_hashes: set[str] = set()
        for hit in hits:
            if hit.record.sha256 in seen_hashes:
                continue
            seen_hashes.add(hit.record.sha256)
            unique.append(hit)
            if len(unique) == limit:
                break
        return unique

    def delete_file(self, file_id: str) -> None:
        if self._collection.count():
            self._collection.delete(ids=[file_id])
