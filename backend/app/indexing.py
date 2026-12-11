"""Index one explicitly selected directory using SQLite as the indexing catalog."""

import os
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path

from .chunking import chunk_text
from .clip_embeddings import inspect_image_bytes
from .extractors import extract_bytes
from .filesystem import read_regular_file
from .keyword_store import KeywordChunkStore
from .metadata import MetadataStore, SupersededRun
from .scanner import IMAGE, scan_directory, scan_file
from .vector_store import EmbeddedChunk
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
    new: int = 0
    modified: int = 0
    deleted: int = 0
    unchanged: int = 0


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


def _upsert_vectors(vectors, items, *, sha256_digest: str | dict[str, str] | None = None) -> None:
    if sha256_digest and "sha256" in signature(vectors.upsert).parameters:
        vectors.upsert(items, sha256=sha256_digest)
    else:
        vectors.upsert(items)


def _reuse_or_embed(chunks, digest: str | None, file, embedder, vectors, cached=None):
    if cached is None and digest and hasattr(vectors, "get_by_sha256"):
        cached = vectors.get_by_sha256(digest, kind=file.kind)
    if (
        isinstance(cached, list)
        and len(cached) == len(chunks)
        and all(item.chunk.text == chunk.text for item, chunk in zip(cached, chunks))
    ):
        return [EmbeddedChunk(chunk, item.vector) for chunk, item in zip(chunks, cached)]
    return embedder.embed_chunks(chunks)


def _extractor_family(extension: str) -> str:
    ext = extension.casefold()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in IMAGE:
        return "image"
    return "text"


def _copy_extraction_metadata(db, donor_file_id: str, target_file_id: str) -> None:
    db.execute(
        "INSERT INTO docx_documents(file_id,metadata_json) "
        "SELECT ?, metadata_json FROM docx_documents WHERE file_id=?",
        (target_file_id, donor_file_id),
    )
    db.execute(
        "INSERT INTO docx_blocks(file_id,start_char,end_char,block_json) "
        "SELECT ?, start_char, end_char, block_json FROM docx_blocks WHERE file_id=?",
        (target_file_id, donor_file_id),
    )
    db.execute(
        "INSERT INTO pdf_documents(file_id,metadata_json) "
        "SELECT ?, metadata_json FROM pdf_documents WHERE file_id=?",
        (target_file_id, donor_file_id),
    )
    db.execute(
        "INSERT INTO pdf_pages(file_id,start_char,end_char,page_number,ocr_used,ocr_confidence) "
        "SELECT ?, start_char, end_char, page_number, ocr_used, ocr_confidence FROM pdf_pages WHERE file_id=?",
        (target_file_id, donor_file_id),
    )
    db.execute(
        "INSERT INTO ocr_documents(file_id,metadata_json) "
        "SELECT ?, metadata_json FROM ocr_documents WHERE file_id=?",
        (target_file_id, donor_file_id),
    )
    db.execute(
        "INSERT INTO ocr_lines(file_id,start_char,end_char,confidence) "
        "SELECT ?, start_char, end_char, confidence FROM ocr_lines WHERE file_id=?",
        (target_file_id, donor_file_id),
    )


def _publish(catalog, run, file_id, vectors, file=None, data=None, embedder=None,
             keywords=None, *, digest=None, project_name=None,
             clip_embedder=None, visual_store=None):
    # Pending is already durable. Hold the generation lock until Chroma writes
    # finish so an older run cannot overwrite a newer file version.
    with catalog.write(run) as db:
        error = None
        status = "removed"
        duplicate_of = None
        try:
            db.execute("DELETE FROM docx_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM pdf_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM ocr_documents WHERE file_id=?", (file_id,))
            db.execute("DELETE FROM visual_images WHERE file_id=?", (file_id,))

            content_digest = (digest or sha256(data).hexdigest()) if file is not None and data is not None else None
            cached_vectors = (
                vectors.get_by_sha256(content_digest, kind=file.kind)
                if file is not None and content_digest and hasattr(vectors, "get_by_sha256")
                else None
            )

            donor = None
            if file is not None and content_digest:
                candidate_donor = catalog.find_duplicate_donor(
                    content_digest, exclude_file_id=file_id, db=db
                )
                if candidate_donor is not None and (
                    _extractor_family(Path(candidate_donor["relative_path"]).suffix)
                    == _extractor_family(file.extension)
                ):
                    donor = candidate_donor

            reused_from_donor = False
            rebound_embedded = None
            extraction = None

            if file is not None and donor is not None:
                if donor["status"] in ("empty", "binary"):
                    status = donor["status"]
                    duplicate_of = donor["duplicate_of"] or donor["id"]
                    reused_from_donor = True
                elif donor["status"] == "indexed" and isinstance(cached_vectors, list):
                    if len(cached_vectors) > 0:
                        rebound_embedded = [
                            EmbeddedChunk(
                                replace(item.chunk, file_id=file_id, file=file),
                                item.vector,
                            )
                            for item in cached_vectors
                        ]
                        _copy_extraction_metadata(db, donor["id"], file_id)
                        status = "indexed"
                        duplicate_of = donor["duplicate_of"] or donor["id"]
                        reused_from_donor = True
                    elif (
                        file.kind == "image"
                        and visual_store is not None
                        and visual_store.get_by_sha256(content_digest) is not None
                        and db.execute("SELECT 1 FROM ocr_documents WHERE file_id=?", (donor["id"],)).fetchone() is None
                    ):
                        status = "empty"
                        duplicate_of = donor["duplicate_of"] or donor["id"]
                        reused_from_donor = True

            if file is not None and not reused_from_donor:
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
                if rebound_embedded is not None:
                    chunks = [item.chunk for item in rebound_embedded]
                    embedded = rebound_embedded
                else:
                    chunks = list(chunk_text(file, extraction, file_id=file_id))
                    embedded = _reuse_or_embed(
                        chunks, content_digest, file, embedder, vectors, cached=cached_vectors
                    )
                if keywords is not None:
                    keywords.replace_file(file_id, file, chunks, db=db)
                _upsert_vectors(vectors, embedded, sha256_digest=content_digest)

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
                    content_digest,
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
            status, error, duplicate_of = "error", f"{type(exc).__name__}: {exc}", None
        db.execute(
            "UPDATE files SET status=?,error=?,duplicate_of=? WHERE id=?",
            (status, error, duplicate_of, file_id),
        )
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


def _backfill_vectors(file, data, digest, file_id, embedder, vectors):
    extraction = extract_bytes(file, data)
    if extraction.status not in ("ok", "partial"):
        return
    chunks = list(chunk_text(file, extraction, file_id=file_id))
    if not chunks:
        return
    embedded = _reuse_or_embed(chunks, digest, file, embedder, vectors)
    _upsert_vectors(vectors, embedded, sha256_digest=digest)


def _index_file(file, catalog, run, embedder, vectors, keywords=None, fts_file_ids=None,
                *, project_name=None, clip_embedder=None, visual_store=None, visual_file_ids=None,
                vector_file_ids=None, indexed_ids=None, ocr_doc_ids=None):
    try:
        data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
        catalog.observe(run, file, None, error)
        return "error", error, "error"
    digest = sha256(data).hexdigest()
    file_id, pending, change_kind = catalog.observe_change(run, file, digest)
    if not pending:
        expects_text = (file.kind != "image") or (ocr_doc_ids is None) or (file_id in ocr_doc_ids)
        if expects_text and keywords is not None and fts_file_ids is not None and file_id not in fts_file_ids:
            _backfill_keywords(file, data, catalog, run, file_id, keywords)
        if (
            expects_text
            and vector_file_ids is not None
            and indexed_ids is not None
            and file_id in indexed_ids
            and file_id not in vector_file_ids
        ):
            _backfill_vectors(file, data, digest, file_id, embedder, vectors)
        if (
            file.kind == "image"
            and visual_store is not None
            and visual_file_ids is not None
            and file_id not in visual_file_ids
        ):
            _backfill_visual(file, data, digest, catalog, run, file_id, project_name, clip_embedder, visual_store)
        return "unchanged", None, "unchanged"
    status, error = _publish(
        catalog, run, file_id, vectors, file, data, embedder, keywords=keywords,
        digest=digest, project_name=project_name, clip_embedder=clip_embedder, visual_store=visual_store,
    )
    return status, error, change_kind


def index_directory(root: Path | str, catalog: MetadataStore, embedder, vectors, *,
                    project: str | None = None,
                    keywords: KeywordChunkStore | None = None,
                    clip_embedder=None,
                    visual_store: VisualImageStore | None = None,
                    batch_size: int = 32,
                    on_progress: Callable[[IndexProgress], None] | None = None) -> int:
    """Refresh one root, emitting snapshots before and after each file operation."""
    root = Path(root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Select an absolute directory path without '..' components")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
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

    def finished_file(status, error, change_kind="unchanged"):
        report(
            completed=progress.completed + 1,
            errors=progress.errors + int(error is not None),
            outcome=status,
            error=error,
            new=progress.new + int(change_kind == "new"),
            modified=progress.modified + int(change_kind == "modified"),
            deleted=progress.deleted + int(change_kind == "deleted"),
            unchanged=progress.unchanged + int(change_kind == "unchanged"),
        )

    try:
        report()
        discovered = scan_directory(root, strict=True)
        paths = {file.relative_path for file in discovered}
        existing_rows = catalog.files(run[0])
        indexed_ids = {row["id"] for row in existing_rows if row["status"] == "indexed"}
        removed_ids = {row["id"] for row in existing_rows if row["status"] == "removed"}
        with closing(catalog._connect()) as conn:
            ocr_doc_ids = {
                r["file_id"] for r in conn.execute("SELECT file_id FROM ocr_documents").fetchall()
            }
        fts_file_ids = keywords.file_ids() & indexed_ids
        raw_vector_ids = vectors.file_ids() if hasattr(vectors, "file_ids") else None
        vector_file_ids = raw_vector_ids if isinstance(raw_vector_ids, set) else None
        raw_visual_ids = visual_store.file_ids() if visual_store is not None else None
        visual_file_ids = raw_visual_ids if isinstance(raw_visual_ids, set) else None
        if vector_file_ids is not None:
            for stale_id in removed_ids & vector_file_ids:
                vectors.delete_file(stale_id)
        if visual_file_ids is not None and visual_store is not None:
            for stale_id in removed_ids & visual_file_ids:
                visual_store.delete_file(stale_id)
        removed = [row for row in existing_rows
                   if row["status"] != "removed" and Path(row["relative_path"]) not in paths]
        report(stage="indexing", total=len(discovered) + len(removed))
        pending_batch: list[tuple[str, object, bytes, str, str, object, list]] = []
        pending_chunks = 0
        batch_digests: set[str] = set()

        def flush_batch() -> None:
            nonlocal pending_chunks
            if not pending_batch:
                return
            batch_items = list(pending_batch)
            pending_batch.clear()
            batch_digests.clear()
            pending_chunks = 0
            try:
                all_chunks = [chunk for item in batch_items for chunk in item[6]]
                embedded = list(embedder.embed_chunks(all_chunks))
                digest_map = {item[0]: item[3] for item in batch_items}
                with catalog.write(run) as db:
                    for b_file_id, b_file, _, _, _, b_extraction, b_chunks in batch_items:
                        db.execute("DELETE FROM docx_documents WHERE file_id=?", (b_file_id,))
                        db.execute("DELETE FROM pdf_documents WHERE file_id=?", (b_file_id,))
                        db.execute("DELETE FROM ocr_documents WHERE file_id=?", (b_file_id,))
                        db.execute("DELETE FROM visual_images WHERE file_id=?", (b_file_id,))
                        if b_extraction.docx_metadata is not None:
                            db.execute(
                                "INSERT INTO docx_documents(file_id,metadata_json) VALUES (?,?)",
                                (b_file_id, json.dumps(b_extraction.docx_metadata)),
                            )
                            db.executemany(
                                "INSERT INTO docx_blocks(file_id,start_char,end_char,block_json) VALUES (?,?,?,?)",
                                ((b_file_id, b.start, b.end, json.dumps(asdict(b))) for b in b_extraction.docx_blocks),
                            )
                        if b_extraction.pdf_metadata is not None:
                            db.execute(
                                "INSERT INTO pdf_documents VALUES (?,?)",
                                (b_file_id, json.dumps(b_extraction.pdf_metadata)),
                            )
                            db.executemany(
                                "INSERT INTO pdf_pages(file_id,start_char,end_char,page_number,ocr_used,ocr_confidence) VALUES (?,?,?,?,?,?)",
                                (
                                    (b_file_id, p.start, p.end, p.number, int(p.ocr_used), p.ocr_confidence)
                                    for p in b_extraction.pages
                                ),
                            )
                        vectors.delete_file(b_file_id)
                        if keywords is not None:
                            keywords.replace_file(b_file_id, b_file, b_chunks, db=db)
                    _upsert_vectors(vectors, embedded, sha256_digest=digest_map)
                    db.executemany(
                        "UPDATE files SET status='indexed',error=NULL,duplicate_of=NULL WHERE id=?",
                        ((item[0],) for item in batch_items),
                    )
                for item in batch_items:
                    finished_file("indexed", None, item[4])
            except SupersededRun:
                raise
            except Exception:
                for b_file_id, b_file, b_data, b_digest, b_change_kind, _, _ in batch_items:
                    status, error = _publish(
                        catalog, run, b_file_id, vectors, b_file, b_data, embedder,
                        keywords=keywords, digest=b_digest, project_name=project_name,
                        clip_embedder=clip_embedder, visual_store=visual_store,
                    )
                    finished_file(status, error, b_change_kind)

        for file in discovered:
            report(path=file.relative_path, outcome=None, error=None)
            if batch_size <= 1 or file.kind == "image":
                flush_batch()
                finished_file(*_index_file(
                    file, catalog, run, embedder, vectors, keywords=keywords, fts_file_ids=fts_file_ids,
                    project_name=project_name, clip_embedder=clip_embedder,
                    visual_store=visual_store, visual_file_ids=visual_file_ids,
                    vector_file_ids=vector_file_ids, indexed_ids=indexed_ids,
                    ocr_doc_ids=ocr_doc_ids,
                ))
                continue

            try:
                data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
            except OSError as exc:
                error = f"{type(exc).__name__}: {exc}"
                catalog.observe(run, file, None, error)
                finished_file("error", error, "error")
                continue

            digest = sha256(data).hexdigest()
            file_id, pending, change_kind = catalog.observe_change(run, file, digest)
            if not pending:
                if keywords is not None and fts_file_ids is not None and file_id not in fts_file_ids:
                    _backfill_keywords(file, data, catalog, run, file_id, keywords)
                if (
                    vector_file_ids is not None
                    and indexed_ids is not None
                    and file_id in indexed_ids
                    and file_id not in vector_file_ids
                ):
                    _backfill_vectors(file, data, digest, file_id, embedder, vectors)
                finished_file("unchanged", None, "unchanged")
                continue

            has_cached_vectors = (
                hasattr(vectors, "get_by_sha256")
                and isinstance(vectors.get_by_sha256(digest, kind=file.kind), list)
                and len(vectors.get_by_sha256(digest, kind=file.kind)) > 0
            )
            if (
                digest in batch_digests
                or has_cached_vectors
                or catalog.find_duplicate_donor(digest, exclude_file_id=file_id) is not None
            ):
                flush_batch()
                status, error = _publish(
                    catalog, run, file_id, vectors, file, data, embedder,
                    keywords=keywords, digest=digest, project_name=project_name,
                    clip_embedder=clip_embedder, visual_store=visual_store,
                )
                finished_file(status, error, change_kind)
                continue

            try:
                extraction = extract_bytes(file, data)
            except Exception:
                extraction = None

            if extraction is None or extraction.status not in ("ok", "partial"):
                status, error = _publish(
                    catalog, run, file_id, vectors, file, data, embedder,
                    keywords=keywords, digest=digest, project_name=project_name,
                    clip_embedder=clip_embedder, visual_store=visual_store,
                )
                finished_file(status, error, change_kind)
                continue

            chunks = list(chunk_text(file, extraction, file_id=file_id))
            if not chunks:
                status, error = _publish(
                    catalog, run, file_id, vectors, file, data, embedder,
                    keywords=keywords, digest=digest, project_name=project_name,
                    clip_embedder=clip_embedder, visual_store=visual_store,
                )
                finished_file(status, error, change_kind)
                continue

            pending_batch.append((file_id, file, data, digest, change_kind, extraction, chunks))
            batch_digests.add(digest)
            pending_chunks += len(chunks)
            if pending_chunks >= batch_size:
                flush_batch()

        flush_batch()
        for row in removed:
            report(stage="removing", path=Path(row["relative_path"]), outcome=None, error=None)
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (row["id"],))
            status, error = _publish(
                catalog, run, row["id"], vectors, keywords=keywords,
                project_name=project_name, clip_embedder=clip_embedder, visual_store=visual_store,
            )
            finished_file(status, error, "deleted")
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


def sync_file_change(
    root: Path | str,
    target_path: Path | str,
    catalog: MetadataStore,
    embedder,
    vectors,
    *,
    keywords: KeywordChunkStore | None = None,
    clip_embedder=None,
    visual_store: VisualImageStore | None = None,
) -> tuple[str, str | None]:
    """Incrementally index or remove one changed path under an authorized root."""
    root_path = Path(root).resolve()
    candidate = Path(target_path).resolve()
    try:
        relative_path = candidate.relative_to(root_path)
    except ValueError:
        return "ignored", None
    if not relative_path.parts:
        return "ignored", None

    if keywords is None:
        keywords = KeywordChunkStore(catalog.database)

    dir_row = catalog.get_directory(root_path)
    if dir_row is None or dir_row["status"] == "indexing":
        index_directory(
            root_path,
            catalog,
            embedder,
            vectors,
            keywords=keywords,
            clip_embedder=clip_embedder,
            visual_store=visual_store,
        )
        return "reconciled", None

    run = (dir_row["id"], dir_row["generation"])
    project_name = dir_row["project"] or Path(dir_row["path"]).name or dir_row["path"]
    scanned = scan_file(root_path, candidate)
    if scanned is not None:
        status, error, _ = _index_file(
            scanned,
            catalog,
            run,
            embedder,
            vectors,
            keywords=keywords,
            project_name=project_name,
            clip_embedder=clip_embedder,
            visual_store=visual_store,
        )
        return status, error

    existing = catalog.get_file_by_path(dir_row["id"], relative_path)
    if existing is not None and existing["status"] != "removed":
        with catalog.write(run) as db:
            db.execute("UPDATE files SET status='pending',error=NULL WHERE id=?", (existing["id"],))
        return _publish(
            catalog,
            run,
            existing["id"],
            vectors,
            keywords=keywords,
            project_name=project_name,
            clip_embedder=clip_embedder,
            visual_store=visual_store,
        )
    return "ignored", None
