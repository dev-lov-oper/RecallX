from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from backend.app.chunking import chunk_text
from backend.app.embeddings import EmbeddedChunk, TextEmbedder
from backend.app.extractors import extract_file
from backend.app.files import get_file_metadata, get_file_preview
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.metadata import MetadataStore
from backend.app.ocr_extractor import extract_ocr
from backend.app.scanner import ScannedFile
from backend.app.search import SearchRequest, hybrid_search, keyword_search, search
from backend.app.vector_store import TextChunkStore


def _make_image_bytes(
    fmt: str,
    lines: tuple[str, ...] = ("RecallX OCR Check", "Invoice #4829"),
    *,
    size: tuple[int, int] = (720, 240),
) -> bytes:
    image = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _load_font(34)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 64
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _load_font(size: int):
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


class _StubOcrEngine:
    def __init__(self, lines: list[tuple[str, float]] | Exception):
        self.lines = lines
        self.calls: list[tuple[int, int, int]] = []

    def predict(self, image_array):
        self.calls.append(tuple(image_array.shape))
        if isinstance(self.lines, Exception):
            raise self.lines
        return [
            {
                "rec_texts": [text for text, _ in self.lines],
                "rec_scores": [score for _, score in self.lines],
            }
        ]


class _HashEmbedder:
    model_name = "stub-hash-embedder"

    def embed_chunks(self, chunks):
        for chunk in chunks:
            yield EmbeddedChunk(chunk, self.embed_query(chunk.text))

    def embed_query(self, text):
        vec = [0.0] * 384
        for token in str(text).casefold().split():
            idx = sum(ord(ch) for ch in token) % 384
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


class OcrExtractorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extracts_supported_image_formats_with_confidence_and_path(self):
        cases = [
            (".png", "PNG", "image.png"),
            (".jpg", "JPEG", "photo.jpg"),
            (".jpeg", "JPEG", "scan.jpeg"),
            (".webp", "WEBP", "diagram.webp"),
        ]
        for ext, pil_fmt, name in cases:
            with self.subTest(ext=ext):
                path = self.root / name
                raw = _make_image_bytes(pil_fmt)
                path.write_bytes(raw)
                engine = _StubOcrEngine([("Invoice Total: $420.00", 0.965), ("Paid in Full", 0.892)])

                result = extract_ocr(raw, image_path=path, engine=engine)

                self.assertEqual(result.status, "ok")
                self.assertEqual(result.text, "Invoice Total: $420.00\nPaid in Full")
                self.assertEqual(len(result.ocr_lines), 2)
                self.assertEqual(result.ocr_lines[0].text, "Invoice Total: $420.00")
                self.assertEqual(result.ocr_lines[0].confidence, 0.965)
                self.assertEqual(
                    result.text[result.ocr_lines[0].start:result.ocr_lines[0].end],
                    "Invoice Total: $420.00",
                )
                self.assertEqual(
                    result.text[result.ocr_lines[1].start:result.ocr_lines[1].end],
                    "Paid in Full",
                )
                self.assertEqual(result.ocr_metadata["format"], pil_fmt)
                self.assertEqual(result.ocr_metadata["width"], 720)
                self.assertEqual(result.ocr_metadata["height"], 240)
                self.assertEqual(result.ocr_metadata["line_count"], 2)
                self.assertEqual(result.ocr_metadata["image_path"], str(path))
                self.assertEqual(result.ocr_metadata["mean_confidence"], 0.9285)
                self.assertEqual(result.ocr_metadata["min_confidence"], 0.892)
                self.assertEqual(result.ocr_metadata["max_confidence"], 0.965)

    def test_handles_empty_corrupt_blank_and_engine_failure_gracefully(self):
        empty = extract_ocr(b"", image_path=self.root / "empty.png", engine=_StubOcrEngine([]))
        self.assertEqual(empty.status, "empty")
        self.assertIsNone(empty.ocr_metadata)

        corrupt = extract_ocr(b"not an image", image_path=self.root / "bad.jpg", engine=_StubOcrEngine([]))
        self.assertEqual(corrupt.status, "corrupt")
        self.assertIsNone(corrupt.ocr_metadata)

        blank_raw = _make_image_bytes("PNG", lines=())
        blank = extract_ocr(blank_raw, image_path=self.root / "blank.png", engine=_StubOcrEngine([]))
        self.assertEqual(blank.status, "empty")
        self.assertEqual(blank.ocr_metadata["line_count"], 0)
        self.assertEqual(blank.ocr_metadata["format"], "PNG")
        self.assertEqual(blank.ocr_metadata["image_path"], str(self.root / "blank.png"))

        failed = extract_ocr(
            blank_raw,
            image_path=self.root / "boom.webp",
            engine=_StubOcrEngine(RuntimeError("paddle crashed")),
        )
        self.assertEqual(failed.status, "unreadable")
        self.assertIsNone(failed.ocr_metadata)

    def test_min_confidence_filters_low_scoring_lines(self):
        raw = _make_image_bytes("PNG")
        engine = _StubOcrEngine([("Reliable text", 0.91), ("Noisy artifact", 0.32)])
        filtered = extract_ocr(raw, image_path=self.root / "mixed.png", engine=engine, min_confidence=0.6)
        self.assertEqual(filtered.status, "ok")
        self.assertEqual(filtered.text, "Reliable text")
        self.assertEqual(len(filtered.ocr_lines), 1)
        self.assertEqual(filtered.ocr_metadata["mean_confidence"], 0.91)

        all_low = extract_ocr(raw, image_path=self.root / "low.png", engine=engine, min_confidence=0.99)
        self.assertEqual(all_low.status, "empty")
        self.assertEqual(all_low.ocr_lines, ())

        symbol_only = extract_ocr(
            raw,
            image_path=self.root / "shape.png",
            engine=_StubOcrEngine([("■", 0.95), ("●", 0.88), ("---", 0.91)]),
        )
        self.assertEqual(symbol_only.status, "empty")
        self.assertEqual(symbol_only.ocr_lines, ())

    def test_extract_file_and_chunking_preserve_ocr_confidence_and_metadata(self):
        img_path = self.root / "diagram.png"
        raw = _make_image_bytes("PNG")
        img_path.write_bytes(raw)
        scanned = ScannedFile(
            path=img_path,
            relative_path=Path("diagram.png"),
            kind="image",
            extension=".png",
            size_bytes=len(raw),
            modified_ns=img_path.stat().st_mtime_ns,
        )
        stub = _StubOcrEngine([("Gateway Retry Budget", 0.94), ("Circuit Breaker Open", 0.88)])
        with patch("backend.app.ocr_extractor._get_default_engine", return_value=stub):
            extraction = extract_file(scanned)
        self.assertEqual(extraction.status, "ok")
        chunks = list(chunk_text(scanned, extraction, file_id="img-1"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].ocr_confidence, 0.91)
        self.assertEqual(chunks[0].ocr_metadata["image_path"], str(img_path))

    def test_indexing_search_and_file_preview_round_trip_with_stub_ocr(self):
        docs = self.root / "docs"
        docs.mkdir()
        img_path = docs / "architecture.png"
        raw = _make_image_bytes("PNG")
        img_path.write_bytes(raw)
        corrupt_path = docs / "broken.jpg"
        corrupt_path.write_bytes(b"corrupt jpeg header")
        note_path = docs / "notes.md"
        note_path.write_text("Unrelated local scratchpad note.\n", encoding="utf-8")

        data_dir = self.root / "data"
        catalog = MetadataStore(data_dir / "catalog.db")
        vectors = TextChunkStore(data_dir / "chroma")
        self.addCleanup(vectors.close)
        keywords = KeywordChunkStore(data_dir / "catalog.db")
        embedder = _HashEmbedder()

        def fake_predict(image_array):
            return [
                {
                    "rec_texts": ["Kubernetes Ingress Timeout", "Retry Policy 30s"],
                    "rec_scores": [0.95, 0.85],
                }
            ]

        stub = type("FakeOcr", (), {"predict": staticmethod(fake_predict)})()
        events = []
        with patch("backend.app.ocr_extractor._get_default_engine", return_value=stub):
            directory_id = index_directory(
                docs, catalog, embedder, vectors, keywords=keywords, on_progress=events.append
            )

            self.assertEqual(events[-1].completed, 3)
            self.assertEqual(events[-1].errors, 1)
            self.assertEqual(events[-1].stage, "completed_with_errors")
            statuses = {row["relative_path"]: row["status"] for row in catalog.files(directory_id)}
            self.assertEqual(
                statuses,
                {"architecture.png": "indexed", "broken.jpg": "error", "notes.md": "indexed"},
            )

            self.assertEqual(vectors.text_count(), 1)
            self.assertEqual(vectors.image_ocr_count(), 1)
            self.assertEqual(vectors.image_ocr_collection.name, "image_ocr")
            ocr_rows = vectors.image_ocr_collection.get(include=["documents", "metadatas", "embeddings"])
            self.assertEqual(ocr_rows["documents"], ["Kubernetes Ingress Timeout\nRetry Policy 30s"])
            self.assertEqual(ocr_rows["metadatas"][0]["image_path"], str(img_path))
            self.assertEqual(ocr_rows["metadatas"][0]["ocr_confidence"], 0.9)
            self.assertEqual(len(ocr_rows["embeddings"][0]), 384)

            all_sem_resp = search(
                SearchRequest(query="Kubernetes Ingress Timeout"),
                lambda: embedder,
                catalog,
                vectors,
            )
            self.assertEqual(all_sem_resp.results[0].path, str(img_path))

            sem_resp = search(
                SearchRequest(query="Kubernetes Ingress Timeout", category="image", extension=".png"),
                lambda: embedder,
                catalog,
                vectors,
            )
            kw_resp = keyword_search(
                SearchRequest(query="Ingress Timeout", category="image", extension=".png"),
                catalog,
                keywords,
            )
            hyb_resp = hybrid_search(
                SearchRequest(query="Ingress Timeout", file_type="image"),
                lambda: embedder,
                catalog,
                vectors,
                keywords,
            )

            for resp in (sem_resp, kw_resp, hyb_resp):
                self.assertEqual(len(resp.results), 1)
                hit = resp.results[0]
                self.assertEqual(hit.kind, "image")
                self.assertEqual(hit.extension, ".png")
                self.assertEqual(hit.path, str(img_path))
                self.assertEqual(hit.ocr_confidence, 0.9)
                self.assertEqual(hit.ocr_metadata["image_path"], str(img_path))
                self.assertEqual(hit.ocr_metadata["format"], "PNG")

            meta = get_file_metadata(catalog, sem_resp.results[0].file_id)
            self.assertEqual(meta.path, str(img_path))
            self.assertEqual(meta.kind, "image")

            preview = get_file_preview(catalog, sem_resp.results[0].file_id, query="Ingress")
            self.assertIn("Kubernetes Ingress Timeout", preview.content)
            self.assertEqual(preview.kind, "image")

    @unittest.skipUnless(
        os.getenv("RECALLX_TEST_MODEL") == "1",
        "Set RECALLX_TEST_MODEL=1 to run live PaddleOCR integration test",
    )
    def test_real_paddleocr_extracts_rendered_text_from_png_and_webp(self):
        for ext, pil_fmt, text_line in (
            (".png", "PNG", "RECALLX OCR PIPELINE"),
            (".jpg", "JPEG", "INVOICE NUMBER 7742"),
            (".webp", "WEBP", "TOKEN REFRESH FLOW"),
        ):
            with self.subTest(ext=ext):
                img_path = self.root / f"live{ext}"
                raw = _make_image_bytes(pil_fmt, lines=(text_line,))
                img_path.write_bytes(raw)
                result = extract_ocr(raw, image_path=img_path)
                self.assertEqual(result.status, "ok")
                normalized = result.text.upper().replace(" ", "")
                self.assertIn(text_line.replace(" ", "")[:8], normalized)
                self.assertGreater(result.ocr_metadata["mean_confidence"], 0.5)
                self.assertEqual(result.ocr_metadata["image_path"], str(img_path))

    @unittest.skipUnless(
        os.getenv("RECALLX_TEST_MODEL") == "1",
        "Set RECALLX_TEST_MODEL=1 to run live PaddleOCR + Sentence Transformer integration test",
    )
    def test_real_paddleocr_and_minilm_indexing_into_image_ocr_collection(self):
        docs = self.root / "corpus"
        docs.mkdir()
        invoice_img = docs / "invoice.png"
        invoice_img.write_bytes(_make_image_bytes("PNG", lines=("INVOICE PAYMENT DUE", "TOTAL USD 4820")))
        auth_img = docs / "oauth.webp"
        auth_img.write_bytes(_make_image_bytes("WEBP", lines=("OAUTH REFRESH TOKEN", "SESSION EXPIRY")))
        readme = docs / "notes.md"
        readme.write_text("Database backup schedule runs nightly at midnight.\n", encoding="utf-8")

        data_dir = self.root / "data_live"
        catalog = MetadataStore(data_dir / "catalog.db")
        vectors = TextChunkStore(data_dir / "chroma")
        self.addCleanup(vectors.close)
        keywords = KeywordChunkStore(data_dir / "catalog.db")
        embedder = TextEmbedder(local_files_only=True)

        index_directory(docs, catalog, embedder, vectors, keywords=keywords)

        self.assertEqual(vectors.text_count(), 1)
        self.assertEqual(vectors.image_ocr_count(), 2)
        stored = vectors.image_ocr_collection.get(include=["documents", "metadatas", "embeddings"])
        stored_paths = {meta["image_path"] for meta in stored["metadatas"]}
        self.assertEqual(stored_paths, {str(invoice_img), str(auth_img)})
        self.assertTrue(all(len(vec) == 384 for vec in stored["embeddings"]))

        sem_invoice = search(
            SearchRequest(query="overdue invoice payment amount", limit=3),
            lambda: embedder,
            catalog,
            vectors,
        )
        self.assertEqual(sem_invoice.results[0].path, str(invoice_img))
        self.assertEqual(sem_invoice.results[0].kind, "image")
        self.assertGreater(sem_invoice.results[0].ocr_confidence, 0.5)
        self.assertEqual(sem_invoice.results[0].ocr_metadata["image_path"], str(invoice_img))

        hyb_auth = hybrid_search(
            SearchRequest(query="oauth refresh token", category="image", limit=3),
            lambda: embedder,
            catalog,
            vectors,
            keywords,
        )
        self.assertEqual(hyb_auth.results[0].path, str(auth_img))


if __name__ == "__main__":
    unittest.main()
