"""Split extracted text into overlapping character windows."""

from collections.abc import Iterator
from dataclasses import dataclass

from .extraction_types import DocxBlock, ExtractionResult, PageSpan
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
    page_number: int | None = None
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_block: DocxBlock | None = None
    docx_metadata: dict[str, str | int] | None = None
    ocr_confidence: float | None = None
    ocr_metadata: dict[str, str | int | float] | None = None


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
    number = 0
    for span in extraction.docx_blocks or extraction.pages or (PageSpan(1, 0, len(text)),):
        if (extraction.pages or extraction.docx_blocks) and not text[span.start:span.end].strip():
            continue
        for start in range(span.start, span.end, chunk_size - overlap):
            end = min(start + chunk_size, span.end)
            number += 1
            overlapping_confidences = [
                line.confidence for line in extraction.ocr_lines
                if line.end > start and line.start < end
            ]
            ocr_confidence = (
                round(sum(overlapping_confidences) / len(overlapping_confidences), 4)
                if overlapping_confidences
                else span.ocr_confidence if isinstance(span, PageSpan) else None
            )
            yield TextChunk(
                file_id=file_id, file=file, chunk_number=number, start_char=start,
                end_char=end, text=text[start:end], encoding=extraction.encoding,
                extraction_status=extraction.status,
                page_number=span.number if extraction.pages else None,
                pdf_metadata=extraction.pdf_metadata,
                docx_block=span if isinstance(span, DocxBlock) else None,
                docx_metadata=extraction.docx_metadata,
                ocr_confidence=ocr_confidence,
                ocr_metadata=extraction.ocr_metadata,
            )
            if end == span.end:
                break
