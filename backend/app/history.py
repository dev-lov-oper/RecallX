"""Local SQLite search history, saved reusable queries, and query suggestions."""

import json
import re
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .keyword_store import build_fts_query

SearchMode = Literal["semantic", "keyword", "hybrid"]
SEARCH_MODES: tuple[SearchMode, ...] = ("semantic", "keyword", "hybrid")

_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS search_history (
    id INTEGER PRIMARY KEY,
    query TEXT NOT NULL,
    query_key TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('semantic','keyword','hybrid')),
    grouped INTEGER NOT NULL DEFAULT 0 CHECK(grouped IN (0,1)),
    filters_json TEXT NOT NULL,
    request_json TEXT NOT NULL,
    result_count INTEGER NOT NULL,
    use_count INTEGER NOT NULL DEFAULT 1,
    created_ns INTEGER NOT NULL,
    last_used_ns INTEGER NOT NULL,
    UNIQUE(query_key, mode, grouped, filters_json)
);
CREATE INDEX IF NOT EXISTS idx_search_history_last_used
    ON search_history(last_used_ns DESC, id DESC);

CREATE TABLE IF NOT EXISTS saved_queries (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    description TEXT,
    query TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('semantic','keyword','hybrid')),
    grouped INTEGER NOT NULL DEFAULT 0 CHECK(grouped IN (0,1)),
    request_json TEXT NOT NULL,
    use_count INTEGER NOT NULL DEFAULT 0,
    created_ns INTEGER NOT NULL,
    last_used_ns INTEGER
);
"""

_FILTER_FIELDS = (
    "project",
    "file_type",
    "extension",
    "category",
    "directory",
    "modified_after",
    "modified_before",
)
_WORD_RE = re.compile(r"\w+")


class DuplicateQueryNameError(ValueError):
    """A saved reusable query already uses this name."""


@dataclass(frozen=True)
class HistoryEntry:
    id: int
    query: str
    mode: SearchMode
    grouped: bool
    filters: dict
    request: dict
    result_count: int
    use_count: int
    created_ns: int
    last_used_ns: int


@dataclass(frozen=True)
class SavedQueryEntry:
    id: int
    name: str
    description: str | None
    query: str
    mode: SearchMode
    grouped: bool
    request: dict
    use_count: int
    created_ns: int
    last_used_ns: int | None


@dataclass(frozen=True)
class SuggestionItem:
    text: str
    source: Literal["history", "saved", "filename", "term"]
    mode: SearchMode | None = None
    history_id: int | None = None
    saved_query_id: int | None = None


def _canonical_filters(request_data: dict) -> dict:
    filters: dict = {}
    for field in _FILTER_FIELDS:
        value = request_data.get(field)
        if value is not None:
            filters[field] = value
    return filters


def _row_to_history(row: sqlite3.Row) -> HistoryEntry:
    return HistoryEntry(
        id=row["id"],
        query=row["query"],
        mode=row["mode"],
        grouped=bool(row["grouped"]),
        filters=json.loads(row["filters_json"]),
        request=json.loads(row["request_json"]),
        result_count=row["result_count"],
        use_count=row["use_count"],
        created_ns=row["created_ns"],
        last_used_ns=row["last_used_ns"],
    )


def _row_to_saved(row: sqlite3.Row) -> SavedQueryEntry:
    return SavedQueryEntry(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        query=row["query"],
        mode=row["mode"],
        grouped=bool(row["grouped"]),
        request=json.loads(row["request_json"]),
        use_count=row["use_count"],
        created_ns=row["created_ns"],
        last_used_ns=row["last_used_ns"],
    )


class SearchHistoryStore:
    """SQLite-backed recent search history, saved reusable queries, and query suggestions."""

    def __init__(self, database: Path | str):
        self.database = Path(database).absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_HISTORY_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def record(self, request_data: dict, *, mode: SearchMode, grouped: bool, result_count: int) -> HistoryEntry:
        """Record or bump a completed search in local recent history."""
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        query = str(request_data["query"]).strip()
        filters = _canonical_filters(request_data)
        filters_json = json.dumps(filters, sort_keys=True, ensure_ascii=True)
        request_json = json.dumps(request_data, sort_keys=True, ensure_ascii=True)
        now = time.time_ns()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                INSERT INTO search_history(
                    query, query_key, mode, grouped, filters_json, request_json,
                    result_count, use_count, created_ns, last_used_ns
                ) VALUES(?,?,?,?,?,?,?,1,?,?)
                ON CONFLICT(query_key, mode, grouped, filters_json) DO UPDATE SET
                    query=excluded.query,
                    request_json=excluded.request_json,
                    result_count=excluded.result_count,
                    use_count=search_history.use_count+1,
                    last_used_ns=MAX(search_history.last_used_ns+1, excluded.last_used_ns)
                RETURNING *
            """, (
                query, query.casefold(), mode, int(grouped), filters_json,
                request_json, result_count, now, now,
            )).fetchone()
            return _row_to_history(row)

    def list_history(self, *, limit: int = 20, mode: SearchMode | None = None) -> list[HistoryEntry]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if mode is not None and mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        with closing(self._connect()) as db:
            if mode is not None:
                rows = db.execute("""
                    SELECT * FROM search_history WHERE mode=?
                    ORDER BY last_used_ns DESC, id DESC LIMIT ?
                """, (mode, limit)).fetchall()
            else:
                rows = db.execute("""
                    SELECT * FROM search_history
                    ORDER BY last_used_ns DESC, id DESC LIMIT ?
                """, (limit,)).fetchall()
        return [_row_to_history(row) for row in rows]

    def get_history(self, history_id: int) -> HistoryEntry | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM search_history WHERE id=?", (history_id,)).fetchone()
            return _row_to_history(row) if row is not None else None

    def delete_history(self, history_id: int) -> bool:
        with closing(self._connect()) as db, db:
            cursor = db.execute("DELETE FROM search_history WHERE id=?", (history_id,))
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        with closing(self._connect()) as db, db:
            cursor = db.execute("DELETE FROM search_history")
            return cursor.rowcount

    def save_query(self, *, name: str, mode: SearchMode, grouped: bool,
                   request_data: dict, description: str | None = None) -> SavedQueryEntry:
        clean_name = name.strip()
        if not clean_name or "\x00" in clean_name:
            raise ValueError("name must not be empty")
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        clean_desc = None if description is None else (description.strip() or None)
        query = str(request_data["query"]).strip()
        request_json = json.dumps(request_data, sort_keys=True, ensure_ascii=True)
        now = time.time_ns()
        with closing(self._connect()) as db, db:
            try:
                row = db.execute("""
                    INSERT INTO saved_queries(
                        name, name_key, description, query, mode, grouped, request_json,
                        use_count, created_ns, last_used_ns
                    ) VALUES(?,?,?,?,?,?,?,0,?,NULL)
                    RETURNING *
                """, (clean_name, clean_name.casefold(), clean_desc, query, mode, int(grouped),
                      request_json, now)).fetchone()
            except sqlite3.IntegrityError as exc:
                raise DuplicateQueryNameError(f"A saved query named {clean_name!r} already exists") from exc
            return _row_to_saved(row)

    def list_saved_queries(self) -> list[SavedQueryEntry]:
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT * FROM saved_queries
                ORDER BY COALESCE(last_used_ns, created_ns) DESC, id DESC
            """).fetchall()
        return [_row_to_saved(row) for row in rows]

    def get_saved_query(self, query_id: int) -> SavedQueryEntry | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM saved_queries WHERE id=?", (query_id,)).fetchone()
            return _row_to_saved(row) if row is not None else None

    def mark_saved_query_used(self, query_id: int) -> None:
        now = time.time_ns()
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE saved_queries SET use_count=use_count+1, last_used_ns=? WHERE id=?
            """, (now, query_id))

    def delete_saved_query(self, query_id: int) -> bool:
        with closing(self._connect()) as db, db:
            cursor = db.execute("DELETE FROM saved_queries WHERE id=?", (query_id,))
            return cursor.rowcount > 0

    def suggestions(self, prefix: str = "", *, limit: int = 10,
                    file_ids: Sequence[str] | None = None) -> list[SuggestionItem]:
        """Suggest queries from local history, saved queries, filenames, and FTS5 terms."""
        if limit < 1:
            raise ValueError("limit must be positive")
        clean = prefix.strip()
        if "\x00" in clean:
            raise ValueError("query prefix must not contain null bytes")
        needle = clean.casefold()
        results: list[SuggestionItem] = []
        seen_texts: set[str] = set()

        def add_item(item: SuggestionItem) -> bool:
            key = item.text.casefold()
            if key in seen_texts:
                return False
            seen_texts.add(key)
            results.append(item)
            return len(results) >= limit

        with closing(self._connect()) as db:
            if needle:
                like_prefix = f"{_escape_like(needle)}%"
                like_contains = f"%{_escape_like(needle)}%"
                history_rows = db.execute("""
                    SELECT id, query, mode FROM search_history
                    WHERE query_key LIKE ? ESCAPE '\\'
                    ORDER BY (query_key LIKE ? ESCAPE '\\') DESC, use_count DESC, last_used_ns DESC
                    LIMIT ?
                """, (like_contains, like_prefix, limit * 2)).fetchall()
            else:
                history_rows = db.execute("""
                    SELECT id, query, mode FROM search_history
                    ORDER BY last_used_ns DESC, use_count DESC, id DESC
                    LIMIT ?
                """, (limit,)).fetchall()
            for row in history_rows:
                if add_item(SuggestionItem(
                    text=row["query"], source="history", mode=row["mode"], history_id=row["id"]
                )):
                    return results

            if needle:
                like_prefix = f"{_escape_like(needle)}%"
                like_contains = f"%{_escape_like(needle)}%"
                saved_rows = db.execute("""
                    SELECT id, query, mode FROM saved_queries
                    WHERE query LIKE ? ESCAPE '\\' OR name_key LIKE ? ESCAPE '\\'
                    ORDER BY (query LIKE ? ESCAPE '\\') DESC, use_count DESC, id DESC
                    LIMIT ?
                """, (like_contains, like_contains, like_prefix, limit)).fetchall()
            else:
                saved_rows = db.execute("""
                    SELECT id, query, mode FROM saved_queries
                    ORDER BY use_count DESC, id DESC LIMIT ?
                """, (limit,)).fetchall()
            for row in saved_rows:
                if add_item(SuggestionItem(
                    text=row["query"], source="saved", mode=row["mode"], saved_query_id=row["id"]
                )):
                    return results

            if not needle:
                return results

            if file_ids is not None and not file_ids:
                return results

            if _table_exists(db, "files"):
                file_sql = """
                    SELECT relative_path FROM files
                    WHERE status='indexed' AND path_key LIKE ? ESCAPE '\\'
                """
                file_params: list = [f"%{_escape_like(needle)}%"]
                if file_ids is not None:
                    file_sql += " AND id IN (SELECT value FROM json_each(?))"
                    file_params.append(json.dumps(list(set(file_ids))))
                file_sql += " ORDER BY length(relative_path) ASC, relative_path ASC LIMIT ?"
                file_params.append(limit * 2)
                for row in db.execute(file_sql, file_params):
                    name = Path(row["relative_path"]).name
                    candidate = name if needle in name.casefold() else row["relative_path"]
                    if add_item(SuggestionItem(text=candidate, source="filename", mode="keyword")):
                        return results

            if _table_exists(db, "chunk_fts"):
                tokens = _WORD_RE.findall(clean)
                last_token = tokens[-1] if tokens else ""
                fts_prefix = build_fts_query(f"{last_token}*") if len(last_token) >= 2 else None
                if fts_prefix:
                    fts_sql = "SELECT content FROM chunk_fts WHERE chunk_fts MATCH ?"
                    fts_params: list = [fts_prefix]
                    if file_ids is not None:
                        fts_sql += " AND file_id IN (SELECT value FROM json_each(?))"
                        fts_params.append(json.dumps(list(set(file_ids))))
                    fts_sql += " LIMIT ?"
                    fts_params.append(limit * 3)
                    term_prefix = last_token.casefold()
                    for row in db.execute(fts_sql, fts_params):
                        for word in _WORD_RE.findall(row["content"]):
                            if word.casefold().startswith(term_prefix) and len(word) >= len(last_token):
                                if add_item(SuggestionItem(text=word, source="term", mode="keyword")):
                                    return results

        return results


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _table_exists(db: sqlite3.Connection, name: str) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None
