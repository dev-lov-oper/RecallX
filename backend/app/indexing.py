"""Index one explicitly selected directory using SQLite as the indexing catalog."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from .chunking import chunk_text
from .extractors import extract_bytes
from .filesystem import read_regular_file
from .metadata import MetadataStore, SupersededRun
from .scanner import scan_directory


@dataclass(frozen=True)
class IndexProgress:
    directory_id: int
    stage: str
    completed: int = 0
    total: int = 0
    errors: int = 0
    path: Path | None = None
    outcome: str | None = None
    error: str | None = None


def _publish(catalog, run, file_id, vectors, file=None, data=None, embedder=None):
    # Pending is already durable. Hold the generation lock until Chroma writes
    # finish so an older run cannot overwrite a newer file version.
    with catalog.write(run) as db:
        error = None
        status = "removed"
        try:
            if file is not None:
                extraction = extract_bytes(file, data)
                if extraction.status not in ("ok", "partial", "empty", "binary"):
                    raise ValueError(f"Extraction returned {extraction.status}")
                status = extraction.status if extraction.status in ("empty", "binary") else "indexed"
            vectors.delete_file(file_id)
            if status == "indexed":
                chunks = chunk_text(file, extraction, file_id=file_id)
                vectors.upsert(embedder.embed_chunks(chunks))
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
        db.execute("UPDATE files SET status=?,error=? WHERE id=?", (status, error, file_id))
    return status, error


def _index_file(file, catalog, run, embedder, vectors):
    try:
        data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
        catalog.observe(run, file, None, error)
        return "error", error
    file_id, pending = catalog.observe(run, file, sha256(data).hexdigest())
    if not pending:
        return "unchanged", None
    return _publish(catalog, run, file_id, vectors, file, data, embedder)


def index_directory(root: Path | str, catalog: MetadataStore, embedder, vectors, *,
                    project: str | None = None,
                    on_progress: Callable[[IndexProgress], None] | None = None) -> int:
    """Refresh one root, emitting snapshots before and after each file operation."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    run = catalog.start(root, project=project)
    progress = IndexProgress(run[0], "scanning")

    def report(**changes):
        nonlocal progress
        progress = replace(progress, **changes)
        if on_progress is not None:
            on_progress(progress)

    def finished_file(status, error):
        report(completed=progress.completed + 1, errors=progress.errors + int(error is not None),
               outcome=status, error=error)

    try:
        report()
        discovered = scan_directory(root, strict=True)
        paths = {file.relative_path for file in discovered}
        removed = [row for row in catalog.files(run[0])
                   if row["status"] != "removed" and Path(row["relative_path"]) not in paths]
        report(stage="indexing", total=len(discovered) + len(removed))
        for file in discovered:
            report(path=file.relative_path, outcome=None, error=None)
            finished_file(*_index_file(file, catalog, run, embedder, vectors))
        for row in removed:
            report(stage="removing", path=Path(row["relative_path"]), outcome=None, error=None)
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (row["id"],))
            finished_file(*_publish(catalog, run, row["id"], vectors))
    except SupersededRun:
        report(stage="superseded", outcome=None, error="A newer scan owns this directory")
        raise
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        catalog.finish(run, error)
        report(stage="failed", outcome=None, error=error)
        raise

    error = f"{progress.errors} file(s) failed" if progress.errors else None
    catalog.finish(run, error)
    report(stage="completed_with_errors" if error else "completed", path=None, outcome=None,
           error=error)
    return run[0]
