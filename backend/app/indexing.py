"""Index one explicitly selected directory using SQLite as the indexing catalog."""

from collections.abc import Callable
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

from .chunking import chunk_text
from .extractors import extract_bytes
from .filesystem import read_regular_file
from .keyword_store import KeywordChunkStore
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


def _publish(catalog, run, file_id, vectors, file=None, data=None, embedder=None, keywords=None):
    # Pending is already durable. Hold the generation lock until Chroma writes
    # finish so an older run cannot overwrite a newer file version.
    with catalog.write(run) as db:
        error = None
        status = "removed"
        try:
            db.execute("DELETE FROM docx_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM pdf_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM ocr_documents WHERE file_id=?", (file_id,))
            if file is not None:
                extraction = extract_bytes(file, data)
                if extraction.status not in ("ok", "partial", "empty", "binary"):
                    raise ValueError(f"Extraction returned {extraction.status}")
                status = extraction.status if extraction.status in ("empty", "binary") else "indexed"
                if extraction.docx_metadata is not None:
                    db.execute("INSERT INTO docx_documents(file_id,metadata_json) VALUES (?,?)",
                               (file_id, json.dumps(extraction.docx_metadata)))
                    db.executemany("INSERT INTO docx_blocks(file_id,start_char,end_char,block_json) VALUES (?,?,?,?)",
                                   ((file_id, b.start, b.end, json.dumps(asdict(b))) for b in extraction.docx_blocks))
                if extraction.pdf_metadata is not None:
                    db.execute("INSERT INTO pdf_documents VALUES (?,?)",
                               (file_id, json.dumps(extraction.pdf_metadata)))
                    db.executemany(
                        "INSERT INTO pdf_pages(file_id,start_char,end_char,page_number,ocr_used,ocr_confidence) VALUES (?,?,?,?,?,?)",
                        ((file_id, p.start, p.end, p.number, int(p.ocr_used), p.ocr_confidence) for p in extraction.pages),
                    )
                if extraction.ocr_metadata is not None:
                    db.execute("INSERT INTO ocr_documents(file_id,metadata_json) VALUES (?,?)",
                               (file_id, json.dumps(extraction.ocr_metadata)))
                    db.executemany("INSERT INTO ocr_lines(file_id,start_char,end_char,confidence) VALUES (?,?,?,?)",
                                   ((file_id, line.start, line.end, line.confidence) for line in extraction.ocr_lines))
            vectors.delete_file(file_id)
            if keywords is not None:
                keywords.delete_file(file_id, db=db)
            if status == "indexed":
                chunks = list(chunk_text(file, extraction, file_id=file_id))
                if keywords is not None:
                    keywords.replace_file(file_id, file, chunks, db=db)
                vectors.upsert(embedder.embed_chunks(chunks))
        except Exception as exc:
            if keywords is not None:
                keywords.delete_file(file_id, db=db)
            status, error = "error", f"{type(exc).__name__}: {exc}"
        db.execute("UPDATE files SET status=?,error=? WHERE id=?", (status, error, file_id))
    return status, error


def _backfill_keywords(file, data, catalog, run, file_id, keywords):
    extraction = extract_bytes(file, data)
    if extraction.status not in ("ok", "partial"):
        return
    chunks = list(chunk_text(file, extraction, file_id=file_id))
    with catalog.write(run) as db:
        keywords.replace_file(file_id, file, chunks, db=db)


def _index_file(file, catalog, run, embedder, vectors, keywords=None, fts_file_ids=None):
    try:
        data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
        catalog.observe(run, file, None, error)
        return "error", error
    file_id, pending = catalog.observe(run, file, sha256(data).hexdigest())
    if not pending:
        if keywords is not None and fts_file_ids is not None and file_id not in fts_file_ids:
            _backfill_keywords(file, data, catalog, run, file_id, keywords)
        return "unchanged", None
    return _publish(catalog, run, file_id, vectors, file, data, embedder, keywords=keywords)


def index_directory(root: Path | str, catalog: MetadataStore, embedder, vectors, *,
                    project: str | None = None,
                    keywords: KeywordChunkStore | None = None,
                    on_progress: Callable[[IndexProgress], None] | None = None) -> int:
    """Refresh one root, emitting snapshots before and after each file operation."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    if keywords is None:
        keywords = KeywordChunkStore(catalog.database)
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
        existing_rows = catalog.files(run[0])
        indexed_ids = {row["id"] for row in existing_rows if row["status"] == "indexed"}
        fts_file_ids = keywords.file_ids() & indexed_ids
        removed = [row for row in existing_rows
                   if row["status"] != "removed" and Path(row["relative_path"]) not in paths]
        report(stage="indexing", total=len(discovered) + len(removed))
        for file in discovered:
            report(path=file.relative_path, outcome=None, error=None)
            finished_file(*_index_file(
                file, catalog, run, embedder, vectors, keywords=keywords, fts_file_ids=fts_file_ids
            ))
        for row in removed:
            report(stage="removing", path=Path(row["relative_path"]), outcome=None, error=None)
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (row["id"],))
            finished_file(*_publish(catalog, run, row["id"], vectors, keywords=keywords))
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
