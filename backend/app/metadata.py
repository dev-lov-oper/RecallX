"""SQLite catalog of selected roots and their authoritative file indexing state."""

import json
import os
import sqlite3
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
    UNIQUE(directory_id, path_key)
);
"""


class SupersededRun(RuntimeError):
    """A newer scan owns this directory's indexing state."""


class MetadataStore:
    def __init__(self, database: Path | str):
        self.database = Path(database).absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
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

    def start(self, root):
        with self.write() as db:
            row = db.execute("""
                INSERT INTO directories(path,path_key,generation,status) VALUES(?,?,1,'indexing')
                ON CONFLICT(path_key) DO UPDATE SET generation=generation+1,status='indexing',error=NULL
                RETURNING id,generation
            """, (str(root), os.path.normcase(root))).fetchone()
            return tuple(row)

    def finish(self, run, error=None):
        with self.write(run) as db:
            db.execute("UPDATE directories SET status=?,error=? WHERE id=?",
                       ("error" if error else "indexed", error, run[0]))

    def directories(self):
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM directories ORDER BY id").fetchall()

    def files(self, directory_id):
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM files WHERE directory_id=? ORDER BY path_key",
                              (directory_id,)).fetchall()

    def get_file(self, file_id: str):
        """Look up a Chroma hit's current indexing state and selected root."""
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT files.*, directories.path AS root_path
                FROM files JOIN directories ON directories.id=files.directory_id
                WHERE files.id=?
            """, (file_id,)).fetchone()

    def indexed_files(self, file_ids):
        """Fetch authoritative metadata for a batch of search candidates."""
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT files.*, directories.path AS root_path
                FROM files JOIN directories ON directories.id=files.directory_id
                WHERE files.status='indexed' AND files.id IN (SELECT value FROM json_each(?))
            """, (json.dumps(list(set(file_ids))),))
            return {row["id"]: row for row in rows}

    def observe(self, run, file, digest, error=None):
        """Commit pending before any vector mutation. Return ID and whether work is needed."""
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
            db.execute("""
                INSERT INTO files(id,directory_id,relative_path,path_key,size_bytes,modified_ns,
                                  sha256,generation,status,error) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET relative_path=excluded.relative_path,
                    size_bytes=excluded.size_bytes, modified_ns=excluded.modified_ns,
                    sha256=excluded.sha256,generation=excluded.generation,
                    status=excluded.status,error=excluded.error
            """, (file_id, run[0], str(file.relative_path), key, file.size_bytes,
                  file.modified_ns, digest, run[1], status, error))
            return file_id, status == "pending"
