"""Crash recovery, database consistency checks, and safe retry helpers for RecallX."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import time
from typing import TypeVar

from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore, SupersededRun
from .scanner import IMAGE
from .visual_store import VisualImageStore

logger = logging.getLogger("recallx.recovery")

T = TypeVar("T")


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (PermissionError, BlockingIOError, TimeoutError)):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).casefold()
        return "locked" in msg or "busy" in msg
    return False


def retry_operation(
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Execute operation with bounded exponential backoff on transient lock/IO errors."""
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    attempt = 0
    while True:
        attempt += 1
        try:
            return operation()
        except SupersededRun:
            raise
        except Exception as exc:
            if attempt >= max_attempts or not _is_transient_error(exc):
                raise
            delay = base_delay * (2 ** (attempt - 1))
            logger.warning("Transient failure on attempt %d/%d (%s); retrying in %.3fs", attempt, max_attempts, exc, delay)
            sleep_fn(delay)


@dataclass(frozen=True)
class ConsistencyReport:
    consistent: bool
    interrupted_directories: int = 0
    unavailable_directories: int = 0
    pending_files: int = 0
    orphaned_vector_ids: int = 0
    orphaned_visual_ids: int = 0
    orphaned_fts_ids: int = 0
    missing_vector_ids: int = 0
    missing_fts_ids: int = 0
    missing_visual_ids: int = 0
    repaired_actions: int = 0
    warnings: tuple[str, ...] = ()


def check_and_repair_consistency(
    catalog: MetadataStore,
    vectors,
    *,
    keywords: KeywordChunkStore | None = None,
    visual_store: VisualImageStore | None = None,
    repair: bool = True,
) -> ConsistencyReport:
    """Audit SQLite catalog, FTS5, and ChromaDB collections and optionally prune orphans."""
    if keywords is None:
        keywords = KeywordChunkStore(catalog.database)

    dirs = catalog.directories()
    interrupted_dirs = [row for row in dirs if row["status"] == "indexing"]
    unavailable_dirs = [row for row in dirs if not Path(row["path"]).is_dir()]

    with closing(catalog._connect()) as db:
        file_rows = db.execute("SELECT id, directory_id, relative_path, status FROM files").fetchall()
        ocr_doc_ids = {row["file_id"] for row in db.execute("SELECT file_id FROM ocr_documents").fetchall()}
        visual_table_ids = {row["file_id"] for row in db.execute("SELECT file_id FROM visual_images").fetchall()}

    indexed_rows = [row for row in file_rows if row["status"] == "indexed"]
    indexed_ids = {row["id"] for row in indexed_rows}
    pending_files = sum(1 for row in file_rows if row["status"] == "pending")

    indexed_image_ids = {
        row["id"] for row in indexed_rows if Path(row["relative_path"]).suffix.casefold() in IMAGE
    }
    indexed_text_or_ocr_ids = {
        row["id"]
        for row in indexed_rows
        if (Path(row["relative_path"]).suffix.casefold() not in IMAGE) or (row["id"] in ocr_doc_ids)
    }

    raw_vector_ids = vectors.file_ids() if hasattr(vectors, "file_ids") else None
    vector_ids = raw_vector_ids if isinstance(raw_vector_ids, set) else set()
    fts_ids = keywords.file_ids()
    raw_visual_ids = visual_store.file_ids() if visual_store is not None else None
    visual_ids = raw_visual_ids if isinstance(raw_visual_ids, set) else set()

    orphaned_vectors = vector_ids - indexed_ids
    orphaned_fts = fts_ids - indexed_ids
    orphaned_visual = (visual_ids - indexed_image_ids) if visual_store is not None else set()
    orphaned_visual_rows = visual_table_ids - indexed_image_ids

    missing_vectors = (indexed_text_or_ocr_ids - vector_ids) if isinstance(raw_vector_ids, set) else set()
    missing_fts = indexed_text_or_ocr_ids - fts_ids
    missing_visual = (indexed_image_ids - visual_ids) if isinstance(raw_visual_ids, set) else set()

    repaired = 0
    warnings: list[str] = []

    if repair:
        for stale_id in orphaned_vectors:
            retry_operation(lambda sid=stale_id: vectors.delete_file(sid))
            repaired += 1
        for stale_id in orphaned_fts:
            retry_operation(lambda sid=stale_id: keywords.delete_file(sid))
            repaired += 1
        if visual_store is not None:
            for stale_id in orphaned_visual:
                retry_operation(lambda sid=stale_id: visual_store.delete_file(sid))
                repaired += 1
        if orphaned_visual_rows:
            with catalog.write() as db:
                db.executemany("DELETE FROM visual_images WHERE file_id=?", ((sid,) for sid in orphaned_visual_rows))
            repaired += len(orphaned_visual_rows)

        for row in unavailable_dirs:
            msg = f"Authorized directory is unavailable: {row['path']}"
            warnings.append(msg)
            if row["status"] != "error" or row["error"] != msg:
                catalog.mark_directory_error(row["id"], msg)
                catalog.record_recovery_event(
                    "directory_unavailable",
                    "degraded",
                    directory_id=row["id"],
                    path=row["path"],
                    details=msg,
                )
                repaired += 1

        if repaired > 0:
            catalog.record_recovery_event(
                "consistency_repair",
                "repaired",
                details=(
                    f"pruned vectors={len(orphaned_vectors)}, fts={len(orphaned_fts)}, "
                    f"visual={len(orphaned_visual)}, unavailable_dirs={len(unavailable_dirs)}"
                ),
            )
    else:
        for row in unavailable_dirs:
            warnings.append(f"Authorized directory is unavailable: {row['path']}")

    remaining_orphaned_vectors = 0 if repair else len(orphaned_vectors)
    remaining_orphaned_visual = 0 if (repair and visual_store is not None) else len(orphaned_visual)
    remaining_orphaned_fts = 0 if repair else len(orphaned_fts)

    consistent = not any([
        interrupted_dirs,
        unavailable_dirs,
        pending_files,
        remaining_orphaned_vectors,
        remaining_orphaned_visual,
        remaining_orphaned_fts,
        missing_vectors,
        missing_fts,
        missing_visual,
    ])

    return ConsistencyReport(
        consistent=consistent,
        interrupted_directories=len(interrupted_dirs),
        unavailable_directories=len(unavailable_dirs),
        pending_files=pending_files,
        orphaned_vector_ids=remaining_orphaned_vectors,
        orphaned_visual_ids=remaining_orphaned_visual,
        orphaned_fts_ids=remaining_orphaned_fts,
        missing_vector_ids=len(missing_vectors),
        missing_fts_ids=len(missing_fts),
        missing_visual_ids=len(missing_visual),
        repaired_actions=repaired,
        warnings=tuple(warnings),
    )
