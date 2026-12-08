"""Index one explicitly selected directory using SQLite as the indexing catalog."""

from collections.abc import Callable
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

from .chunking import chunk_text
from .clip_embeddings import inspect_image_bytes
from .extractors import extract_bytes
from .filesystem import read_regular_file
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore, SupersededRun
from .scanner import scan_directory
from .visual_store import VisualImageRecord, VisualImageStore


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


def _sync_visual_record(db, directory_id: int, project_name: str, file_id: str, file,
                       data: bytes, digest: str, clip_embedder, visual_store: VisualImageStore):
    img_format, width, height = inspect_image_bytes(data)
    existing = visual_store.get_by_sha256(digest)
    if existing is not None and existing[0].file_id != file_id:
        vector = existing[1]
        duplicate_of = existing[0].duplicate_of or existing[0].file_id
    else:
        encoder = clip_embedder() if callable(clip_embedder) else clip_embedder
        if encoder is None:
            raise ValueError("CLIP embedder is required for visual image indexing")
        vector = encoder.encode_image(data)
        duplicate_of = None
    record = VisualImageRecord(
        file_id=file_id,
        directory_id=directory_id,
        project=project_name,
        path=str(file.path),
        relative_path=str(file.relative_path),
        extension=file.extension,
        image_format=img_format,
        width=width,
        height=height,
        size_bytes=file.size_bytes,
        modified_ns=file.modified_ns,
        sha256=digest,
        duplicate_of=duplicate_of,
    )
    visual_store.upsert([(record, vector)])
    db.execute(
        """
        INSERT INTO visual_images(file_id, directory_id, sha256, width, height, format, duplicate_of, modified_ns)
        VALUES (?,?,?,?,?,?,?,?)
        ON CONFLICT(file_id) DO UPDATE SET
            directory_id=excluded.directory_id,
            sha256=excluded.sha256,
            width=excluded.width,
            height=excluded.height,
            format=excluded.format,
            duplicate_of=excluded.duplicate_of,
            modified_ns=excluded.modified_ns
        """,
        (file_id, directory_id, digest, width, height, img_format, duplicate_of, file.modified_ns),
    )


def _publish(catalog, run, file_id, vectors, file=None, data=None, embedder=None,
             keywords=None, *, digest=None, project_name=None,
             clip_embedder=None, visual_store=None):
    # Pending is already durable. Hold the generation lock until Chroma writes
    # finish so an older run cannot overwrite a newer file version.
    with catalog.write(run) as db:
        error = None
        status = "removed"
        try:
            db.execute("DELETE FROM docx_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM pdf_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM ocr_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM visual_images WHERE file_id=?", (file_id,))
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
            if visual_store is not None:
                visual_store.delete_file(file_id)
            if keywords is not None:
                keywords.delete_file(file_id, db=db)
            if status == "indexed":
                chunks = list(chunk_text(file, extraction, file_id=file_id))
                if keywords is not None:
                    keywords.replace_file(file_id, file, chunks, db=db)
                vectors.upsert(embedder.embed_chunks(chunks))
            if (
                file is not None
                and file.kind == "image"
                and visual_store is not None
                and status in ("indexed", "empty")
            ):
                _sync_visual_record(
                    db,
                    run[0],
                    project_name or "",
                    file_id,
                    file,
                    data,
                    digest or sha256(data).hexdigest(),
                    clip_embedder,
                    visual_store,
                )
                if status == "empty":
                    status = "indexed"
        except Exception as exc:
            if keywords is not None:
                keywords.delete_file(file_id, db=db)
            if visual_store is not None:
                visual_store.delete_file(file_id)
            db.execute("DELETE FROM visual_images WHERE file_id=?", (file_id,))
            status, error = "error", f"{type(exc).__name__}: {exc}"
        db.execute("UPDATE files SET status=?,error=? WHERE id=?", (status, error, file_id))
    return status, error


def _backfill_visual(file, data, digest, catalog, run, file_id, project_name, clip_embedder, visual_store):
    try:
        with catalog.write(run) as db:
            _sync_visual_record(
                db, run[0], project_name, file_id, file, data, digest, clip_embedder, visual_store
            )
            db.execute(
                "UPDATE files SET status='indexed', error=NULL WHERE id=? AND status='empty'",
                (file_id,),
            )
    except Exception as exc:
        if visual_store is not None:
            visual_store.delete_file(file_id)
        with catalog.write(run) as db:
            db.execute("DELETE FROM visual_images WHERE file_id=?", (file_id,))
            db.execute("UPDATE files SET status='error', error=? WHERE id=?", (f"{type(exc).__name__}: {exc}", file_id))


def _backfill_keywords(file, data, catalog, run, file_id, keywords):
    extraction = extract_bytes(file, data)
    if extraction.status not in ("ok", "partial"):
        return
    chunks = list(chunk_text(file, extraction, file_id=file_id))
    with catalog.write(run) as db:
        keywords.replace_file(file_id, file, chunks, db=db)


def _index_file(file, catalog, run, embedder, vectors, keywords=None, fts_file_ids=None,
                *, project_name=None, clip_embedder=None, visual_store=None, visual_file_ids=None):
    try:
        data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
        catalog.observe(run, file, None, error)
        return "error", error
    digest = sha256(data).hexdigest()
    file_id, pending = catalog.observe(run, file, digest)
    if not pending:
        if keywords is not None and fts_file_ids is not None and file_id not in fts_file_ids:
            _backfill_keywords(file, data, catalog, run, file_id, keywords)
        if (
            file.kind == "image"
            and visual_store is not None
            and visual_file_ids is not None
            and file_id not in visual_file_ids
        ):
            _backfill_visual(file, data, digest, catalog, run, file_id, project_name, clip_embedder, visual_store)
        return "unchanged", None
    return _publish(
        catalog, run, file_id, vectors, file, data, embedder, keywords=keywords,
        digest=digest, project_name=project_name, clip_embedder=clip_embedder, visual_store=visual_store,
    )


def index_directory(root: Path | str, catalog: MetadataStore, embedder, vectors, *,
                    project: str | None = None,
                    keywords: KeywordChunkStore | None = None,
                    clip_embedder=None,
                    visual_store: VisualImageStore | None = None,
                    on_progress: Callable[[IndexProgress], None] | None = None) -> int:
    """Refresh one root, emitting snapshots before and after each file operation."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    if keywords is None:
        keywords = KeywordChunkStore(catalog.database)
    run = catalog.start(root, project=project)
    dir_summary, = catalog.project_summaries(run[0])
    project_name = dir_summary["project"] or Path(dir_summary["path"]).name or dir_summary["path"]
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
        visual_file_ids = visual_store.file_ids() if visual_store is not None else None
        removed = [row for row in existing_rows
                   if row["status"] != "removed" and Path(row["relative_path"]) not in paths]
        report(stage="indexing", total=len(discovered) + len(removed))
        for file in discovered:
            report(path=file.relative_path, outcome=None, error=None)
            finished_file(*_index_file(
                file, catalog, run, embedder, vectors, keywords=keywords, fts_file_ids=fts_file_ids,
                project_name=project_name, clip_embedder=clip_embedder,
                visual_store=visual_store, visual_file_ids=visual_file_ids,
            ))
        for row in removed:
            report(stage="removing", path=Path(row["relative_path"]), outcome=None, error=None)
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (row["id"],))
            finished_file(*_publish(
                catalog, run, row["id"], vectors, keywords=keywords,
                project_name=project_name, clip_embedder=clip_embedder, visual_store=visual_store,
            ))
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
