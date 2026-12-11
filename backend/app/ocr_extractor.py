"""Extract text and confidence metadata from images using PaddleOCR."""

import os
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .extraction_types import ExtractionResult, OcrLine

IMAGE_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})

_ENGINE_LOCK = Lock()
_DEFAULT_ENGINE = None


def is_ocr_engine_loaded() -> bool:
    """Return True if the process-wide PaddleOCR engine has been initialized."""
    return _DEFAULT_ENGINE is not None


def _get_default_engine():
    global _DEFAULT_ENGINE
    with _ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            os.environ.setdefault("FLAGS_use_mkldnn", "0")
            os.environ.setdefault("FLAGS_enable_onednn", "0")
            from paddleocr import PaddleOCR

            _DEFAULT_ENGINE = PaddleOCR(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
            )
        return _DEFAULT_ENGINE


def _iter_recognized_lines(prediction) -> list[tuple[str, float]]:
    lines: list[tuple[str, float]] = []
    for item in prediction or ():
        if hasattr(item, "get"):
            texts = item.get("rec_texts") or ()
            scores = item.get("rec_scores") or ()
        elif isinstance(item, list):
            # Support PaddleOCR v2-style nested [box, (text, score)] lists if mocked.
            texts = [entry[1][0] for entry in item if len(entry) >= 2 and isinstance(entry[1], (list, tuple))]
            scores = [entry[1][1] for entry in item if len(entry) >= 2 and isinstance(entry[1], (list, tuple))]
        else:
            continue
        for raw_text, raw_score in zip(texts, scores, strict=False):
            text = str(raw_text).strip()
            if not text or not any(ch.isalnum() for ch in text):
                continue
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not isfinite(score):
                continue
            score = max(0.0, min(1.0, score))
            lines.append((text, score))
    return lines


def recognize_image_array(
    image_array: np.ndarray,
    *,
    engine=None,
    min_confidence: float = 0.0,
) -> tuple[str, list[tuple[str, float]]]:
    """Run PaddleOCR on an RGB numpy array, returning (status, [(text, score), ...])."""
    if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not isfinite(min_confidence):
        raise ValueError("min_confidence must be a finite number")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0.0 and 1.0")

    try:
        ocr = engine if engine is not None else _get_default_engine()
        prediction = list(ocr.predict(image_array)) if hasattr(ocr, "predict") else ocr.ocr(image_array)
    except Exception:
        return "unreadable", []

    recognized = [
        (line_text, score)
        for line_text, score in _iter_recognized_lines(prediction)
        if score >= min_confidence
    ]
    return ("ok" if recognized else "empty"), recognized


def extract_ocr(
    data: bytes,
    *,
    image_path: Path | str | None = None,
    engine=None,
    min_confidence: float = 0.0,
) -> ExtractionResult:
    """Decode PNG/JPG/JPEG/WEBP bytes and extract text lines with confidence scores."""
    if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not isfinite(min_confidence):
        raise ValueError("min_confidence must be a finite number")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0.0 and 1.0")
    if not data:
        return ExtractionResult("empty")

    try:
        with Image.open(BytesIO(data)) as img:
            img_format = img.format
            if img_format not in IMAGE_FORMATS:
                return ExtractionResult("corrupt")
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            width, height = rgb.size
            image_array = np.asarray(rgb)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return ExtractionResult("corrupt")

    ocr_status, recognized = recognize_image_array(
        image_array, engine=engine, min_confidence=min_confidence
    )
    if ocr_status == "unreadable":
        return ExtractionResult("unreadable")

    base_metadata: dict[str, str | int | float] = {
        "format": img_format,
        "width": width,
        "height": height,
        "line_count": len(recognized),
    }
    if image_path is not None:
        base_metadata["image_path"] = str(image_path)

    if not recognized:
        return ExtractionResult("empty", ocr_metadata=base_metadata)

    texts: list[str] = []
    ocr_lines: list[OcrLine] = []
    scores: list[float] = []
    offset = 0
    for line_text, score in recognized:
        end = offset + len(line_text)
        ocr_lines.append(OcrLine(text=line_text, confidence=score, start=offset, end=end))
        texts.append(line_text)
        scores.append(score)
        offset = end + 1

    base_metadata.update(
        mean_confidence=sum(scores) / len(scores),
        min_confidence=min(scores),
        max_confidence=max(scores),
    )
    return ExtractionResult(
        "ok",
        "\n".join(texts),
        ocr_lines=tuple(ocr_lines),
        ocr_metadata=base_metadata,
    )
