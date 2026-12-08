"""Extract native PDF text from the scanner's safely opened byte snapshot."""

import pymupdf

from .extraction_types import ExtractionResult, PageSpan


def extract_pdf(data: bytes) -> ExtractionResult:
    if not data:
        return ExtractionResult("empty")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if not document.is_pdf:
                return ExtractionResult("corrupt")
            if document.needs_pass or (document.metadata or {}).get("encryption"):
                return ExtractionResult("encrypted")
            metadata = {k: v for k, v in document.metadata.items() if v}
            metadata["page_count"] = document.page_count
            texts = []
            spans = []
            start = 0
            for number, page in enumerate(document, 1):
                text = page.get_text("text", sort=True)
                end = start + len(text)
                texts.append(text)
                spans.append(PageSpan(number, start, end))
                start = end + 1  # One form feed between physical pages.
            status = "ok" if any(text.strip() for text in texts) else "empty"
            return ExtractionResult(status, "\f".join(texts), pages=tuple(spans),
                                    pdf_metadata=metadata)
    except (RuntimeError, ValueError, OSError):
        return ExtractionResult("corrupt")
