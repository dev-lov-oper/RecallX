"""SQLite FTS5 storage and exact keyword retrieval for RecallX chunks."""

import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .chunking import TextChunk
from .extraction_types import DocxBlock
from .scanner import ScannedFile

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    file_id UNINDEXED,
    chunk_number UNINDEXED,
    kind UNINDEXED,
    extension UNINDEXED,
    start_char UNINDEXED,
    end_char UNINDEXED,
    file_name,
    relative_path,
    content,
    symbols,
    tokenize="unicode61 tokenchars '_'"
);
"""

_QUERY_TOKEN_RE = re.compile(r'"[^"]*"|\S+')
_WORD_RE = re.compile(r"\w+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(frozen=True)
class KeywordHit:
    """One ranked SQLite FTS5 chunk match with file catalog metadata."""

    file_id: str
    directory_id: int
    project: str
    root_path: str
    relative_path: str
    kind: str
    extension: str
    modified_ns: int
    chunk_number: int
    start_char: int
    end_char: int
    text: str
    score: float
    page_number: int | None = None
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_block: DocxBlock | None = None
    docx_metadata: dict[str, str | int] | None = None
    ocr_confidence: float | None = None
    ocr_metadata: dict[str, str | int | float] | None = None


def _split_camel(token: str) -> list[str]:
    return [part for part in _CAMEL_BOUNDARY_RE.split(token) if part]


def _extract_symbol_tokens(*texts: str) -> str:
    tokens: list[str] = []
    for text in texts:
        for word in _WORD_RE.findall(text):
            for snake_part in word.split("_"):
                if not snake_part:
                    continue
                camel_parts = _split_camel(snake_part)
                if len(camel_parts) > 1 or "_" in word:
                    tokens.extend(camel_parts)
    return " ".join(tokens)


def build_fts_query(query: str) -> str | None:
    """Translate user input into a safe FTS5 MATCH expression for code and filenames."""
    parts: list[str] = []
    for raw in _QUERY_TOKEN_RE.findall(query):
        if raw == "OR" and parts and parts[-1] != "OR":
            parts.append("OR")
            continue
        is_prefix = raw.endswith("*") and not raw.startswith('"') and len(raw) > 1
        core = raw[:-1] if is_prefix else raw
        words = _WORD_RE.findall(core)
        if not words:
            continue
        phrase = " ".join(words)
        term = f'"{phrase}"*' if is_prefix else f'"{phrase}"'
        if not is_prefix and len(words) == 1 and "_" not in words[0]:
            camel_parts = _split_camel(words[0])
            if len(camel_parts) > 1:
                camel_phrase = " ".join(camel_parts)
                term = f'({term} OR "{camel_phrase}")'
        if parts and parts[-1] != "OR":
            parts.append("AND")
        parts.append(term)
    while parts and parts[-1] == "OR":
        parts.pop()
    return " ".join(parts) if parts else None


def _in_clause(column: str, values: Sequence[str], params: list) -> str:
    placeholders = ",".join("?" for _ in values)
    params.extend(values)
    return f"{column} IN ({placeholders})"


class KeywordChunkStore:
    """Dedicated SQLite FTS5 index for exact keyword, identifier, and filename retrieval."""

    def __init__(self, database: Path | str):
        self.database = Path(database).absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            existing = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_fts'"
            ).fetchone()
            if existing is not None:
                cols = {row["name"] for row in db.execute("PRAGMA table_info(chunk_fts)")}
                if "symbols" not in cols:
                    db.execute("DROP TABLE chunk_fts")
            db.executescript(_FTS_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA cache_size=-16384")
        db.execute("PRAGMA mmap_size=67108864")
        return db

    def count(self) -> int:
        with closing(self._connect()) as db:
            row = db.execute("SELECT COUNT(*) AS total FROM chunk_fts").fetchone()
            return int(row["total"]) if row else 0

    def file_ids(self) -> set[str]:
        with closing(self._connect()) as db:
            return {row["file_id"] for row in db.execute("SELECT DISTINCT file_id FROM chunk_fts")}

    def delete_file(self, file_id: str, *, db: sqlite3.Connection | None = None) -> None:
        if db is not None:
            db.execute("DELETE FROM chunk_fts WHERE file_id=?", (file_id,))
            return
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM chunk_fts WHERE file_id=?", (file_id,))

    def replace_file(self, file_id: str, file: ScannedFile, chunks: Sequence[TextChunk], *,
                     db: sqlite3.Connection | None = None) -> None:
        """Replace all FTS5 rows for one file inside an optional existing transaction."""
        rows = [
            (
                file_id,
                chunk.chunk_number,
                file.kind,
                file.extension,
                chunk.start_char,
                chunk.end_char,
                file.relative_path.name,
                str(file.relative_path),
                chunk.text,
                _extract_symbol_tokens(file.relative_path.name, str(file.relative_path), chunk.text),
            )
            for chunk in chunks
        ]

        def write(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM chunk_fts WHERE file_id=?", (file_id,))
            if rows:
                conn.executemany("""
                    INSERT INTO chunk_fts(
                        file_id, chunk_number, kind, extension, start_char, end_char,
                        file_name, relative_path, content, symbols
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)
                """, rows)

        if db is not None:
            write(db)
            return
        with closing(self._connect()) as conn, conn:
            write(conn)

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        file_ids: Sequence[str] | None = None,
        file_types: Sequence[str] | None = None,
        extensions: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
        modified_before_ns: int | None = None,
    ) -> list[KeywordHit]:
        """Search FTS5 chunks by exact keyword, identifier, function name, or filename."""
        if limit < 1:
            raise ValueError("limit must be positive")
        fts_query = build_fts_query(query)
        if fts_query is None:
            return []
        if file_ids is not None and not file_ids:
            return []

        clauses = ["chunk_fts MATCH ?", "files.status='indexed'"]
        params: list = [fts_query]
        if file_ids is not None:
            clauses.append("chunk_fts.file_id IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(list(set(file_ids))))
        if file_types:
            kinds = [ft for ft in file_types if ft in ("text", "source", "image")]
            exts = [ft for ft in file_types if ft not in ("text", "source", "image")]
            sub_clauses: list[str] = []
            if kinds:
                sub_clauses.append(_in_clause("chunk_fts.kind", kinds, params))
            if exts:
                sub_clauses.append(_in_clause("chunk_fts.extension", exts, params))
            if sub_clauses:
                clauses.append(f"({' OR '.join(sub_clauses)})")
        if extensions:
            clauses.append(_in_clause("chunk_fts.extension", extensions, params))
        if categories:
            clauses.append(_in_clause("chunk_fts.kind", categories, params))
        if modified_after_ns is not None:
            clauses.append("files.modified_ns >= ?")
            params.append(modified_after_ns)
        if modified_before_ns is not None:
            clauses.append("files.modified_ns <= ?")
            params.append(modified_before_ns)

        params.append(limit)
        where_sql = " AND ".join(clauses)
        sql = f"""
            SELECT
                chunk_fts.file_id,
                chunk_fts.chunk_number,
                chunk_fts.kind,
                chunk_fts.extension,
                chunk_fts.start_char,
                chunk_fts.end_char,
                chunk_fts.content,
                docx_blocks.block_json,
                docx_documents.metadata_json AS docx_metadata_json,
                pdf_pages.page_number,
                pdf_documents.metadata_json,
                ocr_documents.metadata_json AS ocr_metadata_json,
                COALESCE(
                    (
                        SELECT AVG(ocr_lines.confidence)
                        FROM ocr_lines
                        WHERE ocr_lines.file_id = files.id
                            AND ocr_lines.end_char > chunk_fts.start_char
                            AND ocr_lines.start_char < chunk_fts.end_char
                    ),
                    pdf_pages.ocr_confidence
                ) AS ocr_confidence,
                bm25(chunk_fts, 3.0, 2.0, 1.0, 0.5) AS rank_score,
                files.directory_id,
                files.relative_path,
                files.modified_ns,
                directories.path AS root_path,
                directories.project AS project_name
            FROM chunk_fts
            JOIN files ON files.id = chunk_fts.file_id
            JOIN directories ON directories.id = files.directory_id
            LEFT JOIN docx_documents ON docx_documents.file_id = files.id
            LEFT JOIN docx_blocks ON docx_blocks.file_id = docx_documents.file_id
                AND chunk_fts.start_char >= docx_blocks.start_char
                AND chunk_fts.start_char < docx_blocks.end_char
            LEFT JOIN pdf_documents ON pdf_documents.file_id = files.id
            LEFT JOIN pdf_pages ON pdf_pages.file_id = pdf_documents.file_id
                AND chunk_fts.start_char >= pdf_pages.start_char
                AND chunk_fts.start_char < pdf_pages.end_char
            LEFT JOIN ocr_documents ON ocr_documents.file_id = files.id
            WHERE {where_sql}
            ORDER BY rank_score ASC, chunk_fts.file_id ASC, chunk_fts.chunk_number ASC
            LIMIT ?
        """
        with closing(self._connect()) as db:
            rows = db.execute(sql, params).fetchall()

        hits: list[KeywordHit] = []
        for row in rows:
            raw_bm25 = max(0.0, -float(row["rank_score"]))
            score = raw_bm25 / (1.0 + raw_bm25)
            project = row["project_name"] or Path(row["root_path"]).name or row["root_path"]
            hits.append(KeywordHit(
                file_id=row["file_id"],
                directory_id=row["directory_id"],
                project=project,
                root_path=row["root_path"],
                relative_path=row["relative_path"],
                kind=row["kind"],
                extension=row["extension"],
                modified_ns=row["modified_ns"],
                chunk_number=row["chunk_number"],
                start_char=row["start_char"],
                end_char=row["end_char"],
                text=row["content"],
                score=score,
                page_number=row["page_number"],
                docx_block=DocxBlock(**json.loads(row["block_json"])) if row["block_json"] else None,
                docx_metadata=json.loads(row["docx_metadata_json"]) if row["docx_metadata_json"] else None,
                pdf_metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else None,
                ocr_confidence=round(float(row["ocr_confidence"]), 4) if row["ocr_confidence"] is not None else None,
                ocr_metadata=json.loads(row["ocr_metadata_json"]) if row["ocr_metadata_json"] else None,
            ))
        return hits
