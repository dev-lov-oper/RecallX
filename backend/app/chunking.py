"""Split extracted text into overlapping character windows."""

from collections.abc import Iterator
from dataclasses import dataclass

from .extractors import ExtractionResult
from .scanner import ScannedFile


@dataclass(frozen=True)
class TextChunk:
    file_id: int | str
    file: ScannedFile
    chunk_number: int
    start_char: int
    end_char: int
    text: str
    encoding: str | None
    extraction_status: str


def chunk_text(
    file: ScannedFile,
    extraction: ExtractionResult,
    *,
    file_id: int | str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> Iterator[TextChunk]:
    """Yield one-based chunks with zero-based, end-exclusive Unicode character offsets.

    The caller supplies the persistent file ID. Each chunk retains the scanner
    record, including absolute and relative paths, type, size and modification time.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be an integer from zero to chunk_size - 1")
    if extraction.status not in ("ok", "partial"):
        return

    text = extraction.text
    starts = range(0, len(text), chunk_size - overlap)
    for number, start in enumerate(starts, 1):
        end = min(start + chunk_size, len(text))
        yield TextChunk(
            file_id=file_id,
            file=file,
            chunk_number=number,
            start_char=start,
            end_char=end,
            text=text[start:end],
            encoding=extraction.encoding,
            extraction_status=extraction.status,
        )
        if end == len(text):
            break
