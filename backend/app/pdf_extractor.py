"""Extract native and scanned PDF text from the scanner's safely opened byte snapshot."""

import numpy as np
import pymupdf

from .extraction_types import ExtractionResult, OcrLine, PageSpan
from .ocr_extractor import recognize_image_array

_DEFAULT_OCR_DPI = 200


def _has_usable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _page_has_visual_content(page: pymupdf.Page) -> bool:
    return bool(page.get_images(full=True) or page.get_drawings() or page.get_xobjects())


def _render_page_rgb(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    ).copy()


def extract_pdf(
    data: bytes,
    *,
    ocr_engine=None,
    min_confidence: float = 0.0,
    dpi: int = _DEFAULT_OCR_DPI,
) -> ExtractionResult:
    if not data:
        return ExtractionResult("empty")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if not document.is_pdf:
                return ExtractionResult("corrupt")
            if document.needs_pass or (document.metadata or {}).get("encryption"):
                return ExtractionResult("encrypted")

            metadata: dict[str, str | int | float] = {k: v for k, v in document.metadata.items() if v}
            metadata["page_count"] = document.page_count

            texts: list[str] = []
            spans: list[PageSpan] = []
            ocr_lines: list[OcrLine] = []
            ocr_pages: list[int] = []
            failed_ocr_pages: list[int] = []
            native_page_count = 0
            start = 0

            for number, page in enumerate(document, 1):
                native_text = page.get_text("text", sort=True)
                ocr_used = False
                page_ocr_confidence: float | None = None

                if _has_usable_text(native_text):
                    text = native_text
                    native_page_count += 1
                elif _page_has_visual_content(page):
                    ocr_used = True
                    image_array = _render_page_rgb(page, dpi=dpi)
                    ocr_status, recognized = recognize_image_array(
                        image_array, engine=ocr_engine, min_confidence=min_confidence
                    )
                    if ocr_status == "unreadable":
                        text = ""
                        failed_ocr_pages.append(number)
                    elif not recognized:
                        text = ""
                        ocr_pages.append(number)
                    else:
                        ocr_pages.append(number)
                        line_texts: list[str] = []
                        scores: list[float] = []
                        local_offset = start
                        for line_text, score in recognized:
                            line_end = local_offset + len(line_text)
                            ocr_lines.append(OcrLine(line_text, score, local_offset, line_end))
                            line_texts.append(line_text)
                            scores.append(score)
                            local_offset = line_end + 1
                        text = "\n".join(line_texts)
                        page_ocr_confidence = round(sum(scores) / len(scores), 4)
                else:
                    text = ""

                end = start + len(text)
                texts.append(text)
                spans.append(PageSpan(number, start, end, ocr_used=ocr_used, ocr_confidence=page_ocr_confidence))
                start = end + 1  # One form feed between physical pages.

            metadata["native_page_count"] = native_page_count
            metadata["ocr_page_count"] = len(ocr_pages)
            if ocr_pages:
                metadata["ocr_pages"] = ",".join(str(p) for p in ocr_pages)
            if failed_ocr_pages:
                metadata["ocr_failed_pages"] = ",".join(str(p) for p in failed_ocr_pages)

            has_content = any(t.strip() for t in texts)
            if failed_ocr_pages:
                status = "partial" if has_content else "unreadable"
            else:
                status = "ok" if has_content else "empty"
            return ExtractionResult(
                status,
                "\f".join(texts),
                pages=tuple(spans),
                pdf_metadata=metadata,
                ocr_lines=tuple(ocr_lines),
            )
    except (RuntimeError, ValueError, OSError):
        return ExtractionResult("corrupt")
