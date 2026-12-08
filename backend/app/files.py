"""Validated file metadata lookup and bounded content previews for search navigation."""

import os
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .chunking import chunk_text
from .extractors import extract_bytes
from .filesystem import _redirect, read_regular_file
from .metadata import MetadataStore
from .scanner import EXCLUDED, IMAGE, PRIVATE_NAMES, SOURCE, TEXT, ScannedFile
from .snippets import SnippetConfig, SnippetHighlight, generate_snippet


class CatalogFileNotFoundError(LookupError):
    """Requested file ID is missing or not currently indexed."""


class UnsafeFilePathError(ValueError):
    """Catalog file path failed containment or symlink safety checks."""


@dataclass(frozen=True)
class FileMetadata:
    """Validated metadata and source location for an indexed file."""

    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    file_name: str
    file_uri: str
    kind: str
    extension: str
    size_bytes: int
    modified_ns: int
    sha256: str | None
    status: str
    exists_on_disk: bool


@dataclass(frozen=True)
class FilePreview:
    """Bounded text preview with source line/char offsets and optional highlights."""

    file_id: str
    directory_id: int
    project: str
    path: str
    relative_path: str
    file_name: str
    kind: str
    extension: str
    modified_ns: int
    chunk_number: int | None
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    target_line: int
    total_chars: int
    total_lines: int
    truncated_before: bool
    truncated_after: bool
    stale: bool
    content: str
    highlighted_content: str
    highlights: tuple[SnippetHighlight, ...]


def validate_file_id(file_id: str) -> str:
    if not isinstance(file_id, str):
        raise ValueError("file_id must be a string")
    clean = file_id.strip()
    if not clean or clean != file_id or any(ch in clean for ch in ("/", "\\", "\x00")) or ".." in clean:
        raise ValueError("file_id contains invalid characters")
    return clean


def resolve_catalog_path(root_path: str, relative_path: str, *, require_absolute_root: bool = True) -> Path:
    """Join and verify that relative_path stays inside root_path without traversal."""
    root = Path(root_path)
    rel = Path(relative_path)
    if ".." in root.parts or (require_absolute_root and not root.is_absolute()):
        raise UnsafeFilePathError("Indexed root path is invalid")
    if rel.is_absolute() or rel.drive or not rel.parts or ".." in rel.parts:
        raise UnsafeFilePathError("Indexed relative path escapes its project root")
    for part in rel.parts[:-1]:
        if part.startswith(".") or part.casefold() in EXCLUDED:
            raise UnsafeFilePathError("Indexed path enters an excluded directory")
    name_cf = rel.name.casefold()
    if name_cf.startswith(".") or name_cf.split(".", 1)[0] in PRIVATE_NAMES:
        raise UnsafeFilePathError("Indexed file is excluded or private")
    joined = root / rel
    if require_absolute_root:
        resolved_root = os.path.normcase(os.path.normpath(str(root)))
        resolved_joined = os.path.normcase(os.path.normpath(str(joined)))
        if os.path.commonpath([resolved_root, resolved_joined]) != resolved_root:
            raise UnsafeFilePathError("Resolved path escapes project root")
    return joined


def _check_regular_file(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return not _redirect(info) and stat.S_ISREG(info.st_mode)


def _row_to_scanned_file(row, file_path: Path) -> ScannedFile:
    rel = Path(row["relative_path"])
    ext = rel.suffix.casefold()
    kind = "text" if ext in TEXT else "source" if ext in SOURCE else "image" if ext in IMAGE else "text"
    return ScannedFile(
        path=file_path,
        relative_path=rel,
        kind=kind,
        extension=ext,
        size_bytes=row["size_bytes"],
        modified_ns=row["modified_ns"],
    )


def _load_indexed_row(catalog: MetadataStore, file_id: str):
    clean_id = validate_file_id(file_id)
    row = catalog.get_file(clean_id)
    if row is None or row["status"] != "indexed":
        raise CatalogFileNotFoundError(f"Indexed file {clean_id!r} was not found")
    file_path = resolve_catalog_path(row["root_path"], row["relative_path"], require_absolute_root=True)
    return row, file_path


def get_file_metadata(catalog: MetadataStore, file_id: str) -> FileMetadata:
    """Return validated metadata and file URI for an indexed file."""
    row, file_path = _load_indexed_row(catalog, file_id)
    scanned = _row_to_scanned_file(row, file_path)
    project = (
        row["project_name"]
        if "project_name" in row.keys() and row["project_name"]
        else Path(row["root_path"]).name or row["root_path"]
    )
    return FileMetadata(
        file_id=row["id"],
        directory_id=row["directory_id"],
        project=project,
        path=str(file_path),
        relative_path=row["relative_path"],
        file_name=file_path.name,
        file_uri=file_path.as_uri(),
        kind=scanned.kind,
        extension=scanned.extension,
        size_bytes=row["size_bytes"],
        modified_ns=row["modified_ns"],
        sha256=row["sha256"],
        status=row["status"],
        exists_on_disk=_check_regular_file(file_path),
    )


def _line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, min(offset, len(text)))) + 1


def _snap_preview_window(text: str, target_start: int, target_end: int,
                         max_chars: int, context_chars: int) -> tuple[int, int]:
    total = len(text)
    if total <= max_chars:
        return 0, total

    target_start = max(0, min(target_start, total))
    target_end = max(target_start, min(target_end, total))
    span_len = target_end - target_start
    if span_len >= max_chars:
        win_start = target_start
        win_end = min(total, win_start + max_chars)
    else:
        padding = min(context_chars, (max_chars - span_len) // 2)
        win_start = max(0, min(total - max_chars, target_start - padding))
        win_end = min(total, win_start + max_chars)

    if win_start > 0 and text[win_start - 1] != "\n":
        search_limit = target_start if span_len < max_chars else min(total, win_start + max_chars // 4)
        newline = text.find("\n", win_start, search_limit)
        if newline != -1 and newline + 1 < total:
            win_start = newline + 1
            win_end = min(total, win_start + max_chars)
    if win_end < total:
        anchor = max(target_end, win_start) if span_len < max_chars else win_start
        newline = text.rfind("\n", anchor, win_end + 1)
        if newline != -1 and newline > win_start:
            win_end = newline - 1 if text[newline - 1] == "\r" else newline
    return win_start, win_end


def get_file_preview(
    catalog: MetadataStore,
    file_id: str,
    *,
    chunk_number: int | None = None,
    start_char: int | None = None,
    end_char: int | None = None,
    query: str | None = None,
    max_chars: int = 1500,
    context_chars: int = 400,
) -> FilePreview:
    """Safely read an indexed file and return a contextual preview with line numbers."""
    if chunk_number is not None and (type(chunk_number) is not int or chunk_number < 1):
        raise ValueError("chunk_number must be a positive integer")
    if start_char is not None and (type(start_char) is not int or start_char < 0):
        raise ValueError("start_char must be a non-negative integer")
    if end_char is not None:
        if type(end_char) is not int or end_char < 0:
            raise ValueError("end_char must be a non-negative integer")
        if start_char is not None and end_char < start_char:
            raise ValueError("end_char must not be less than start_char")
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if type(context_chars) is not int or context_chars < 0:
        raise ValueError("context_chars must be a non-negative integer")

    row, file_path = _load_indexed_row(catalog, file_id)
    scanned = _row_to_scanned_file(row, file_path)
    try:
        data = read_regular_file(file_path)
        info = file_path.lstat()
    except FileNotFoundError as exc:
        raise CatalogFileNotFoundError(f"Indexed file no longer exists on disk: {row['relative_path']}") from exc
    except OSError as exc:
        raise UnsafeFilePathError(f"Indexed file cannot be safely read: {exc}") from exc

    stale = (
        info.st_mtime_ns != row["modified_ns"]
        or (row["sha256"] is not None and sha256(data).hexdigest() != row["sha256"])
    )
    extraction = extract_bytes(scanned, data)
    if extraction.status not in ("ok", "partial"):
        raise UnsafeFilePathError(f"File content is {extraction.status} and cannot be previewed as text")

    text = extraction.text
    resolved_chunk = chunk_number
    target_start = 0
    target_end = 0

    if chunk_number is not None:
        chunks = list(chunk_text(scanned, extraction, file_id=row["id"]))
        if chunk_number > len(chunks):
            raise CatalogFileNotFoundError(f"Chunk {chunk_number} was not found in file")
        target = chunks[chunk_number - 1]
        target_start, target_end = target.start_char, target.end_char
    elif start_char is not None:
        target_start = min(start_char, len(text))
        target_end = min(end_char, len(text)) if end_char is not None else target_start
    elif query and query.strip():
        snippet_match = generate_snippet(
            text, query.strip(), base_char=0,
            config=SnippetConfig(max_length=max_chars, context_padding=context_chars),
        )
        if snippet_match.highlights:
            first_hl = snippet_match.highlights[0]
            target_start = snippet_match.start_char + first_hl.start
            target_end = snippet_match.start_char + first_hl.end

    win_start, win_end = _snap_preview_window(text, target_start, target_end, max_chars, context_chars)
    preview_text = text[win_start:win_end]

    if query and query.strip():
        rendered = generate_snippet(
            preview_text,
            query.strip(),
            base_char=win_start,
            config=SnippetConfig(max_length=len(preview_text) + 1, context_padding=0, ellipsis=""),
        )
        highlighted_content = rendered.highlighted_text
        highlights = rendered.highlights
    else:
        highlighted_content = preview_text
        highlights = ()

    project = (
        row["project_name"]
        if "project_name" in row.keys() and row["project_name"]
        else Path(row["root_path"]).name or row["root_path"]
    )
    total_lines = text.count("\n") + 1 if text else 0
    return FilePreview(
        file_id=row["id"],
        directory_id=row["directory_id"],
        project=project,
        path=str(file_path),
        relative_path=row["relative_path"],
        file_name=file_path.name,
        kind=scanned.kind,
        extension=scanned.extension,
        modified_ns=row["modified_ns"],
        chunk_number=resolved_chunk,
        start_char=win_start,
        end_char=win_end,
        start_line=_line_number_at(text, win_start) if text else 0,
        end_line=_line_number_at(text, max(win_start, win_end - 1)) if text else 0,
        target_line=_line_number_at(text, target_start) if text else 0,
        total_chars=len(text),
        total_lines=total_lines,
        truncated_before=win_start > 0,
        truncated_after=win_end < len(text),
        stale=stale,
        content=preview_text,
        highlighted_content=highlighted_content,
        highlights=highlights,
    )
