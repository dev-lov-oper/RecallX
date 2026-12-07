"""Index one explicitly selected directory using SQLite as the indexing catalog."""

from hashlib import sha256
from pathlib import Path

from .chunking import chunk_text
from .extractors import extract_bytes
from .filesystem import read_regular_file
from .metadata import MetadataStore
from .scanner import scan_directory


def _publish(catalog, run, file_id, vectors, items, status):
    # A superseded writer cannot modify vectors. Pending is already durable, so
    # an interruption between the two stores forces replacement on the next scan.
    with catalog.write(run) as db:
        error = None
        try:
            vectors.delete_file(file_id)
            if items is not None:
                vectors.upsert(items)
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
        db.execute("UPDATE files SET status=?,error=? WHERE id=?", (status, error, file_id))
    return error is None


def index_directory(root: Path | str, catalog: MetadataStore, embedder, vectors) -> int:
    """Refresh a selected root and return its stable SQLite directory ID."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    run = catalog.start(root)
    try:
        discovered = scan_directory(root, strict=True)
    except (OSError, ValueError) as exc:
        catalog.finish(run, f"{type(exc).__name__}: {exc}")
        raise

    errors = 0
    for file in discovered:
        try:
            data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
        except OSError as exc:
            catalog.observe(run, file, None, f"{type(exc).__name__}: {exc}")
            errors += 1
            continue
        file_id, pending = catalog.observe(run, file, sha256(data).hexdigest())
        if pending:
            extraction = extract_bytes(file, data)
            status = extraction.status if extraction.status in ("empty", "binary") else "indexed"
            chunks = chunk_text(file, extraction, file_id=file_id)
            items = embedder.embed_chunks(chunks) if status == "indexed" else None
            if not _publish(catalog, run, file_id, vectors, items, status):
                errors += 1

    # Reconcile only after a complete scan. Retain removed rows for stable IDs.
    for row in catalog.files(run[0]):
        if row["generation"] != run[1] and row["status"] != "removed":
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (row["id"],))
            if not _publish(catalog, run, row["id"], vectors, None, "removed"):
                errors += 1
    catalog.finish(run, f"{errors} file(s) failed" if errors else None)
    return run[0]
