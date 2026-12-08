"""Extract searchable text from files discovered by the directory scanner."""

import codecs
from .docx_extractor import extract_docx
from .extraction_types import ExtractionResult
from .ocr_extractor import extract_ocr
from .pdf_extractor import extract_pdf

from .filesystem import read_regular_file
from .scanner import IMAGE, SOURCE, TEXT, ScannedFile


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
_EXTRACTORS[".pdf"] = extract_pdf
_EXTRACTORS[".docx"] = extract_docx


def extract_bytes(file: ScannedFile, data: bytes) -> ExtractionResult:
    """Decode the same byte snapshot used to compute the indexing hash."""
    ext = file.path.suffix.casefold()
    if ext in IMAGE:
        return extract_ocr(data, image_path=file.path)
    extractor = _EXTRACTORS.get(ext)
    return extractor(data) if extractor else ExtractionResult("unsupported")


def extract_file(file: ScannedFile) -> ExtractionResult:
    """Extract one scanner result. A failed read does not interrupt an indexing batch."""
    ext = file.path.suffix.casefold()
    if ext not in _EXTRACTORS and ext not in IMAGE:
        return ExtractionResult("unsupported")
    try:
        data = read_regular_file(file.path)
    except OSError:
        return ExtractionResult("unreadable")
    return extract_bytes(file, data)
