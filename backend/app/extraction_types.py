from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PageSpan:
    number: int
    start: int
    end: int


@dataclass(frozen=True)
class ExtractionResult:
    status: Literal["ok", "partial", "empty", "unreadable", "binary", "unsupported",
                    "encrypted", "corrupt"]
    text: str = ""
    encoding: str | None = None
    pages: tuple[PageSpan, ...] = ()
    pdf_metadata: dict[str, str | int] | None = None
