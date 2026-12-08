from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PageSpan:
    number: int
    start: int
    end: int
    ocr_used: bool = False
    ocr_confidence: float | None = None


@dataclass(frozen=True)
class DocxBlock:
    kind: Literal["paragraph", "heading", "table_row"]
    start: int
    end: int
    heading_path: list[str]
    heading_level: int | None = None
    table_number: int | None = None
    row_number: int | None = None


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    start: int
    end: int


@dataclass(frozen=True)
class ExtractionResult:
    status: Literal["ok", "partial", "empty", "unreadable", "binary", "unsupported",
                    "encrypted", "corrupt"]
    text: str = ""
    encoding: str | None = None
    pages: tuple[PageSpan, ...] = ()
    pdf_metadata: dict[str, str | int | float] | None = None
    docx_blocks: tuple[DocxBlock, ...] = ()
    docx_metadata: dict[str, str | int] | None = None
    ocr_lines: tuple[OcrLine, ...] = ()
    ocr_metadata: dict[str, str | int | float] | None = None
