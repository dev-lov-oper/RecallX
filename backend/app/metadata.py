"""SQLite catalog of selected roots and their authoritative file indexing state."""

import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


_SCHEMA = """
CREATE TABLE IF NOT EXISTS directories (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    path_key TEXT NOT NULL UNIQUE,
    generation INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('indexing','indexed','error')),
    error TEXT
);
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY NOT NULL,
    directory_id INTEGER NOT NULL REFERENCES directories(id),
    relative_path TEXT NOT NULL,
    path_key TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    modified_ns INTEGER NOT NULL,
    sha256 TEXT,
    generation INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','indexed','empty','binary','error','removed')),
    error TEXT,
    duplicate_of TEXT,
    UNIQUE(directory_id, path_key)
);
CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256);
CREATE TABLE IF NOT EXISTS docx_documents (
    file_id TEXT PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS docx_blocks (
    file_id TEXT NOT NULL REFERENCES docx_documents(file_id) ON DELETE CASCADE,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    block_json TEXT NOT NULL,
    PRIMARY KEY(file_id, start_char)
);
CREATE TABLE IF NOT EXISTS pdf_documents (
    file_id TEXT PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pdf_pages (
    file_id TEXT NOT NULL REFERENCES pdf_documents(file_id) ON DELETE CASCADE,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    ocr_used INTEGER NOT NULL DEFAULT 0,
    ocr_confidence REAL,
    PRIMARY KEY(file_id, start_char)
);
CREATE TABLE IF NOT EXISTS ocr_documents (
    file_id TEXT PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ocr_lines (
    file_id TEXT NOT NULL REFERENCES ocr_documents(file_id) ON DELETE CASCADE,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    confidence REAL NOT NULL,
    PRIMARY KEY(file_id, start_char)
);
CREATE TABLE IF NOT EXISTS visual_images (
    file_id TEXT PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    directory_id INTEGER NOT NULL REFERENCES directories(id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    format TEXT NOT NULL,
    duplicate_of TEXT,
    modified_ns INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_visual_images_sha256 ON visual_images(sha256);
CREATE TABLE IF NOT EXISTS recovery_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ns INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    directory_id INTEGER,
    file_id TEXT,
    path TEXT,
    outcome TEXT NOT NULL,
    details TEXT
);
"""


class SupersededRun(RuntimeError):
    """A newer scan owns this directory's indexing state."""


def _default_project_name(root: Path | str) -> str:
    path = Path(root)
    return path.name or str(path)


def normalize_project_name(project: str | None) -> str | None:
    if project is None:
        return None
    if not isinstance(project, str):
        raise ValueError("project name must be a string")
    text = project.strip()
    if not text or "\x00" in text or text in (".", "..") or "/" in text or "\\" in text:
        raise ValueError("project name must be a non-empty single name without path separators")
    return text


def _row_project_name(row: sqlite3.Row) -> str:
    return row["project"] or _default_project_name(row["path"])


def _matches_project(row: sqlite3.Row, target: int | Path | str) -> bool:
    if isinstance(target, int):
        return row["id"] == target
    if isinstance(target, Path):
        return row["path_key"] == os.path.normcase(os.path.normpath(target))
    return os.path.normcase(_row_project_name(row)) == os.path.normcase(target)


def _matches_directory(root_path: str, relative_path: str, target: Path | tuple[str, ...]) -> bool:
    if isinstance(target, Path):
        parent = (Path(root_path) / relative_path).parent
        target_parts = target.parts
    else:
        parent = Path(relative_path).parent
        target_parts = target
    parent_parts = tuple(os.path.normcase(part) for part in parent.parts)
    normalized_target = tuple(os.path.normcase(part) for part in target_parts)
    return parent_parts[:len(normalized_target)] == normalized_target


class MetadataStore:
    def __init__(self, database: Path | str):
        self.database = Path(database).absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(directories)")}
            if "project" not in columns:
                db.execute("ALTER TABLE directories ADD COLUMN project TEXT")
            page_columns = {row["name"] for row in db.execute("PRAGMA table_info(pdf_pages)")}
            if "ocr_used" not in page_columns:
                db.execute("ALTER TABLE pdf_pages ADD COLUMN ocr_used INTEGER NOT NULL DEFAULT 0")
            if "ocr_confidence" not in page_columns:
                db.execute("ALTER TABLE pdf_pages ADD COLUMN ocr_confidence REAL")
            file_columns = {row["name"] for row in db.execute("PRAGMA table_info(files)")}
            if "duplicate_of" not in file_columns:
                db.execute("ALTER TABLE files ADD COLUMN duplicate_of TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256)")
        if os.name != "nt":
            try:
                os.chmod(self.database, 0o600)
            except OSError:
                pass

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA cache_size=-16384")
        db.execute("PRAGMA mmap_size=67108864")
        return db

    @contextmanager
    def write(self, run=None):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if run is not None and not db.execute(
                "SELECT 1 FROM directories WHERE id=? AND generation=?", run
            ).fetchone():
                raise SupersededRun("A newer scan has superseded this run")
            yield db

    def start(self, root, project: str | None = None):
        explicit_project = normalize_project_name(project)
        stored_project = explicit_project or _default_project_name(root)
        with self.write() as db:
            if explicit_project is not None:
                row = db.execute("""
                    INSERT INTO directories(path,path_key,generation,status,project) VALUES(?,?,1,'indexing',?)
                    ON CONFLICT(path_key) DO UPDATE SET
                        generation=generation+1,status='indexing',error=NULL,project=excluded.project
                    RETURNING id,generation
                """, (str(root), os.path.normcase(root), stored_project)).fetchone()
            else:
                row = db.execute("""
                    INSERT INTO directories(path,path_key,generation,status,project) VALUES(?,?,1,'indexing',?)
                    ON CONFLICT(path_key) DO UPDATE SET
                        generation=generation+1,status='indexing',error=NULL,
                        project=COALESCE(NULLIF(directories.project,''),excluded.project)
                    RETURNING id,generation
                """, (str(root), os.path.normcase(root), stored_project)).fetchone()
            return tuple(row)

    def finish(self, run, error=None):
        with self.write(run) as db:
            db.execute("UPDATE directories SET status=?,error=? WHERE id=?",
                       ("error" if error else "indexed", error, run[0]))

    def directories(self):
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM directories ORDER BY id").fetchall()

    def get_directory(self, root: Path | str):
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT * FROM directories WHERE path_key=?",
                (os.path.normcase(str(Path(root).resolve())),),
            ).fetchone()

    def files(self, directory_id):
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM files WHERE directory_id=? ORDER BY path_key",
                              (directory_id,)).fetchall()

    def get_file_by_path(self, directory_id: int, relative_path: Path | str):
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT * FROM files WHERE directory_id=? AND path_key=?",
                (directory_id, os.path.normcase(str(relative_path))),
            ).fetchone()

    def find_duplicate_donor(
        self,
        sha256_digest: str,
        *,
        exclude_file_id: str | None = None,
        db: sqlite3.Connection | None = None,
    ):
        """Return an already-processed file row matching sha256_digest, preferring canonical originals."""
        if not sha256_digest:
            return None
        query = """
            SELECT * FROM files
            WHERE sha256=? AND status IN ('indexed', 'empty', 'binary')
              AND (? IS NULL OR id != ?)
            ORDER BY CASE WHEN duplicate_of IS NULL THEN 0 ELSE 1 END, id
            LIMIT 1
        """
        if db is not None:
            return db.execute(query, (sha256_digest, exclude_file_id, exclude_file_id)).fetchone()
        with closing(self._connect()) as conn:
            return conn.execute(query, (sha256_digest, exclude_file_id, exclude_file_id)).fetchone()

    def mark_directory_error(self, directory_id: int, error: str) -> None:
        with self.write() as db:
            db.execute("UPDATE directories SET status='error', error=? WHERE id=?", (error, directory_id))

    def record_recovery_event(
        self,
        event_type: str,
        outcome: str,
        *,
        directory_id: int | None = None,
        file_id: str | None = None,
        path: str | None = None,
        details: str | None = None,
    ) -> None:
        import time

        with self.write() as db:
            db.execute(
                """
                INSERT INTO recovery_logs(created_ns, event_type, directory_id, file_id, path, outcome, details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time_ns(), event_type, directory_id, file_id, path, outcome, details),
            )

    def recovery_logs(self, limit: int = 50) -> list[sqlite3.Row]:
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT * FROM recovery_logs ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()

    def get_file(self, file_id: str):
        """Look up a Chroma hit's current indexing state and selected root."""
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT files.*, directories.path AS root_path, directories.project AS project_name
                FROM files JOIN directories ON directories.id=files.directory_id
                WHERE files.id=?
            """, (file_id,)).fetchone()

    def indexed_files(self, file_ids):
        """Fetch authoritative metadata for a batch of search candidates."""
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT files.*, directories.path AS root_path, directories.project AS project_name
                FROM files JOIN directories ON directories.id=files.directory_id
                WHERE files.status='indexed' AND files.id IN (SELECT value FROM json_each(?))
            """, (json.dumps(list(set(file_ids))),))
            return {row["id"]: row for row in rows}

    def project_summaries(self, directory_id: int | None = None) -> list[sqlite3.Row]:
        """Return indexed roots and their searchable file counts."""
        with closing(self._connect()) as db:
            where_sql = "WHERE directories.id=?" if directory_id is not None else ""
            params = (directory_id,) if directory_id is not None else ()
            return db.execute(f"""
                SELECT directories.id, directories.path, directories.project,
                       directories.status, directories.error,
                       COUNT(CASE WHEN files.status='indexed' THEN 1 END) AS indexed_files
                FROM directories
                LEFT JOIN files ON files.directory_id=directories.id
                {where_sql}
                GROUP BY directories.id
                ORDER BY directories.id
            """, params).fetchall()

    def filter_file_ids(self, *, projects: Sequence[int | Path | str] = (),
                        directories: Sequence[Path | tuple[str, ...]] = ()) -> list[str]:
        """Return indexed file IDs matching optional project and directory filters."""
        with closing(self._connect()) as db:
            params: list[str] = []
            clauses = ["files.status='indexed'"]
            if projects:
                dir_rows = db.execute("SELECT id, path, path_key, project FROM directories ORDER BY id").fetchall()
                dir_ids = [row["id"] for row in dir_rows
                           if any(_matches_project(row, target) for target in projects)]
                if not dir_ids:
                    return []
                clauses.append("files.directory_id IN (SELECT value FROM json_each(?))")
                params.append(json.dumps(dir_ids))
            where_sql = " AND ".join(clauses)
            rows = db.execute(f"""
                SELECT files.id, files.relative_path, directories.path AS root_path
                FROM files JOIN directories ON directories.id=files.directory_id
                WHERE {where_sql}
                ORDER BY files.id
            """, params)
            if not directories:
                return [row["id"] for row in rows]
            return [row["id"] for row in rows if any(
                _matches_directory(row["root_path"], row["relative_path"], target)
                for target in directories
            )]

    def observe_change(self, run, file, digest, error=None) -> tuple[str, bool, str]:
        """Commit pending before any vector mutation. Return (file_id, pending, change_kind)."""
        with self.write(run) as db:
            key = os.path.normcase(file.relative_path)
            old = db.execute("SELECT * FROM files WHERE directory_id=? AND path_key=?",
                             (run[0], key)).fetchone()
            file_id = old["id"] if old else uuid4().hex
            unchanged = (old is not None and old["sha256"] == digest and
                         old["status"] in ("indexed", "empty", "binary") and
                         old["modified_ns"] == file.modified_ns and
                         old["relative_path"] == str(file.relative_path))
            status = "error" if error else old["status"] if unchanged else "pending"
            if error:
                change_kind = "error"
            elif unchanged:
                change_kind = "unchanged"
            elif old is None or old["status"] == "removed":
                change_kind = "new"
            else:
                change_kind = "modified"
            db.execute("""
                INSERT INTO files(id,directory_id,relative_path,path_key,size_bytes,modified_ns,
                                  sha256,generation,status,error) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET relative_path=excluded.relative_path,
                    size_bytes=excluded.size_bytes, modified_ns=excluded.modified_ns,
                    sha256=excluded.sha256,generation=excluded.generation,
                    status=excluded.status,error=excluded.error
            """, (file_id, run[0], str(file.relative_path), key, file.size_bytes,
                  file.modified_ns, digest, run[1], status, error))
            return file_id, status == "pending", change_kind

    def observe(self, run, file, digest, error=None):
        """Commit pending before any vector mutation. Return ID and whether work is needed."""
        file_id, pending, _ = self.observe_change(run, file, digest, error=error)
        return file_id, pending
