from io import BytesIO
import os
from unittest import TestCase, skipUnless
from unittest.mock import patch

from PIL import Image

from backend.app.clip_embeddings import CLIP_EMBEDDING_DIM
from backend.app.embeddings import EmbeddedChunk
from backend.evaluate_multimodal import (
    PHASE3_QUERIES,
    format_phase3_report,
    run_phase3_evaluation,
)


def _hash_vec(dim: int, text: str) -> list[float]:
    vec = [0.0] * dim
    for token in text.casefold().replace("_", " ").split():
        vec[sum(ord(ch) for ch in token) % dim] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def _basis(dim: int, idx: int) -> list[float]:
    vec = [0.0] * dim
    vec[idx] = 1.0
    return vec


class _StubMiniLM:
    model_name = "stub-minilm-384"

    def embed_chunks(self, chunks):
        for chunk in chunks:
            yield EmbeddedChunk(chunk, self.embed_query(chunk.text))

    def embed_query(self, text: str) -> list[float]:
        return _hash_vec(384, text)


class _StubClip:
    def encode_image(self, data: bytes) -> list[float]:
        with Image.open(BytesIO(data)) as img:
            r, g, b = img.convert("RGB").getpixel((img.width // 2, img.height // 2))
        if r > 150 and g < 80:
            return _basis(CLIP_EMBEDDING_DIM, 1)
        if b > 150 and r < 80:
            return _basis(CLIP_EMBEDDING_DIM, 2)
        if g > 130 and r < 80:
            return _basis(CLIP_EMBEDDING_DIM, 3)
        return _basis(CLIP_EMBEDDING_DIM, 4)

    def embed_query(self, query: str) -> list[float]:
        low = query.casefold()
        if "red" in low or "circle" in low:
            return _basis(CLIP_EMBEDDING_DIM, 1)
        if "blue" in low or "square" in low:
            return _basis(CLIP_EMBEDDING_DIM, 2)
        if "green" in low or "triangle" in low:
            return _basis(CLIP_EMBEDDING_DIM, 3)
        return _basis(CLIP_EMBEDDING_DIM, 5)


class _StubPaddleOcr:
    def predict(self, image_array):
        h, w, _ = image_array.shape
        # Check center & corner pixel so dark-blue square isn't confused with bright white documents.
        corner_r = int(image_array[2, 2, 0])
        if corner_r < 200:
            return [{"rec_texts": [], "rec_scores": []}]
        # Scanned PDF rendered at 200 DPI has much larger height (> 1000px).
        if h > 1000:
            return [{"rec_texts": ["VENDOR ACME LEDGER 8450", "TOTAL DUE NET 30"], "rec_scores": [0.95, 0.91]}]
        # Center pixel differentiates pure shape images (colored center) from white text screenshots.
        center = tuple(int(c) for c in image_array[h // 2, w // 2])
        if center == (225, 25, 25) or center == (25, 165, 45):
            return [{"rec_texts": [], "rec_scores": []}]
        if w == 860:
            # Differentiate the two synthetic text banners deterministically via bottom row ink density.
            ink_rows = sum(1 for y in range(110, 180, 5) if int(image_array[y, 120, 0]) < 150)
            if ink_rows > 0:
                return [{"rec_texts": ["ERR_DEPLOYMENT_LOCKED", "DEPLOYMENT LOCKED PIPELINE"], "rec_scores": [0.94, 0.90]}]
            return [{"rec_texts": ["TOKEN_BUCKET_THROTTLED", "RATE LIMIT BURST 100"], "rec_scores": [0.93, 0.89]}]
        return [{"rec_texts": [], "rec_scores": []}]


class Phase3ValidationTest(TestCase):
    def test_phase3_suite_covers_all_modalities_and_separate_lanes(self):
        categories = {q.category for q in PHASE3_QUERIES}
        self.assertEqual(categories, {"exact_text", "visual", "multimodal"})
        self.assertGreaterEqual(len(PHASE3_QUERIES), 15)

        with patch("backend.app.ocr_extractor._get_default_engine", return_value=_StubPaddleOcr()):
            report = run_phase3_evaluation(
                text_embedder=_StubMiniLM(),
                clip_embedder=_StubClip(),
            )
        rendered = format_phase3_report(report)
        self.assertIn("RecallX Phase 3 Multimodal Evaluation", rendered)
        # text_chunks holds PDF + DOCX + scanned PDF + code + md; image_ocr holds 2 OCR screenshots;
        # image_visual holds all 6 images (2 OCR screenshots + 3 visual shapes + 1 duplicate copy).
        self.assertGreaterEqual(report.counts.text_chunks, 5)
        self.assertEqual(report.counts.image_ocr, 2)
        self.assertEqual(report.counts.image_visual, 6)
        self.assertEqual(report.counts.duplicate_groups, 1)
        self.assertEqual(report.by_category["visual"].recall_at_5, 1.0)
        self.assertEqual(report.by_category["visual"].mrr, 1.0)
        self.assertGreaterEqual(report.overall.recall_at_5, 0.9)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires live MiniLM, PaddleOCR, and CLIP weights")
    def test_live_phase3_retrieval_accuracy_benchmarks(self):
        report = run_phase3_evaluation(local_files_only=True)
        rendered = format_phase3_report(report)
        print("\n" + rendered)
        self.assertEqual(report.counts.duplicate_groups, 1, rendered)
        self.assertEqual(report.counts.image_ocr, 2, rendered)
        self.assertEqual(report.counts.image_visual, 6, rendered)
        self.assertEqual(report.overall.recall_at_5, 1.0, rendered)
        self.assertEqual(report.overall.mrr, 1.0, rendered)
        self.assertEqual(report.overall.ndcg_at_5, 1.0, rendered)
        self.assertEqual(report.by_category["exact_text"].mrr, 1.0, rendered)
        self.assertEqual(report.by_category["visual"].mrr, 1.0, rendered)
        self.assertEqual(report.by_category["multimodal"].mrr, 1.0, rendered)
