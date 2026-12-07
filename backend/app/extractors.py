"""Extract searchable text from files discovered by the directory scanner."""

import codecs
from dataclasses import dataclass
from typing import Literal

from .filesystem import read_regular_file
from .scanner import SOURCE, TEXT, ScannedFile


@dataclass(frozen=True)
class ExtractionResult:
    status: Literal["ok", "partial", "empty", "unreadable", "binary", "unsupported"]
    text: str = ""
    encoding: str | None = None


def _extract_text(data: bytes) -> ExtractionResult:
    # Check the longer signatures first because UTF-32LE starts with the UTF-16LE BOM.
    for signatures, encoding in (
        ((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE), "utf-32"),
        ((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE), "utf-16"),
        ((codecs.BOM_UTF8,), "utf-8-sig"),
    ):
        if data.startswith(signatures):
            break
    else:
        encoding = "utf-8"

    try:
        text = data.decode(encoding)
        status = "ok"
    except UnicodeDecodeError:
        text = data.decode(encoding, errors="replace")
        status = "partial"
    if "\x00" in text:
        return ExtractionResult("binary")
    if not text.strip():
        return ExtractionResult("empty", encoding=encoding)
    return ExtractionResult(status, text, encoding)


# These formats are already readable as text. Preserve Markdown syntax, code
# indentation, and line endings so later chunking can refer to original lines.
_EXTRACTORS = dict.fromkeys(TEXT | SOURCE, _extract_text)


def extract_bytes(file: ScannedFile, data: bytes) -> ExtractionResult:
    """Decode the same byte snapshot used to compute the indexing hash."""
    extractor = _EXTRACTORS.get(file.path.suffix.casefold())
    return extractor(data) if extractor else ExtractionResult("unsupported")


def extract_file(file: ScannedFile) -> ExtractionResult:
    """Extract one scanner result. A failed read does not interrupt an indexing batch."""
    if file.path.suffix.casefold() not in _EXTRACTORS:
        return ExtractionResult("unsupported")
    try:
        data = read_regular_file(file.path)
    except OSError:
        return ExtractionResult("unreadable")
    return extract_bytes(file, data)
