from io import BytesIO
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from backend.app.chunking import chunk_text
from backend.app.extractors import extract_file
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.metadata import MetadataStore
from backend.app.pdf_extractor import extract_pdf
from backend.app.scanner import scan_directory
from backend.app.search import SearchRequest, hybrid_search, keyword_search, search
from backend.app.vector_store import TextChunkStore


def make_pdf(*pages, password=None):
    with pymupdf.open() as doc:
        doc.set_metadata({"title": "Operations guide", "author": "RecallX QA"})
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((40, 60), text)
        if password:
            return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                               owner_pw="owner-pass", user_pw=password)
        return doc.tobytes()


def _make_text_png(*lines: str) -> bytes:
    image = Image.new("RGB", (900, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            font = ImageFont.truetype(str(candidate), size=42)
            break
    if font is None:
        font = ImageFont.load_default(size=42)
    y = 48
    for line in lines:
        draw.text((48, y), line, fill=(0, 0, 0), font=font)
        y += 80
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_mixed_scanned_pdf(native_text: str | None, scanned_lines: tuple[str, ...], *, include_blank: bool = True) -> bytes:
    with pymupdf.open() as doc:
        doc.set_metadata({"title": "Field Manual", "author": "RecallX Ops"})
        if native_text is not None:
            p1 = doc.new_page()
            p1.insert_text((40, 60), native_text)
        p_scan = doc.new_page()
        p_scan.insert_image(pymupdf.Rect(36, 36, 550, 240), stream=_make_text_png(*scanned_lines))
        if include_blank:
            doc.new_page()
        return doc.tobytes()


class PDFExtractorTest(TestCase):
    def test_page_scoped_windows_and_global_offsets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "sample.PDF").write_bytes(make_pdf("Account recovery", "", "Warehouse inventory"))
            file, = scan_directory(root)
            extraction = extract_file(file)
            self.assertEqual(extraction.status, "ok")
            self.assertEqual(extraction.pdf_metadata["author"], "RecallX QA")
            self.assertEqual([p.number for p in extraction.pages], [1, 2, 3])
            chunks = list(chunk_text(file, extraction, file_id=1, chunk_size=8, overlap=3))
            self.assertEqual({c.page_number for c in chunks}, {1, 3})
            for i, chunk in enumerate(chunks, 1):
                page = extraction.pages[chunk.page_number - 1]
                self.assertEqual(chunk.chunk_number, i)
                self.assertLessEqual(page.start, chunk.start_char)
                self.assertLessEqual(chunk.end_char, page.end)
                self.assertEqual(chunk.text, extraction.text[chunk.start_char:chunk.end_char])

    def test_unreadable_documents_and_blank_pages(self):
        for data, status in [(b"", "empty"), (make_pdf(""), "empty"),
                             (b"%PDF-1.7 broken", "corrupt"),
                             (make_pdf("confidential", password="locked"), "encrypted")]:
            with self.subTest(status=status):
                result = extract_pdf(data)
                self.assertEqual(result.status, status)
                self.assertFalse(result.text.strip())

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_pdf_ingestion_and_page_citations(self):
        from fastapi.testclient import TestClient
        from backend.app.embeddings import TextEmbedder
        from backend.app.indexing import index_directory
        from backend.app.main import create_app
        from backend.app.metadata import MetadataStore
        from backend.app.vector_store import TextChunkStore

        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        root, data = base / "selected", base / "index"
        root.mkdir()
        (root / "guide.pdf").write_bytes(make_pdf("Office hours", "", "Payroll reimbursement"))
        (root / "locked.pdf").write_bytes(make_pdf("private", password="secret"))
        (root / "broken.pdf").write_bytes(b"not a document")
        (root / "blank.pdf").write_bytes(make_pdf(""))
        catalog = MetadataStore(data / "catalog.sqlite3")
        with closing(TextChunkStore(data / "chroma")) as vectors:
            directory = index_directory(root, catalog, TextEmbedder(local_files_only=True), vectors)
        rows = {r["relative_path"]: r for r in catalog.files(directory)}
        self.assertEqual(rows["guide.pdf"]["status"], "indexed")
        self.assertEqual(rows["blank.pdf"]["status"], "empty")
        self.assertIn("encrypted", rows["locked.pdf"]["error"])
        self.assertIn("corrupt", rows["broken.pdf"]["error"])
        with TestClient(create_app(data)) as client:
            for route in ("/search", "/search/keyword", "/search/hybrid"):
                response = client.post(route, json={"query": "reimbursement", "extension": ".pdf"})
                self.assertEqual(response.status_code, 200, response.text)
                hit = response.json()["results"][0]
                self.assertEqual((hit["relative_path"], hit["page_number"]), ("guide.pdf", 3))
                self.assertEqual(hit["pdf_metadata"]["title"], "Operations guide")
                self.assertEqual(hit["pdf_metadata"]["page_count"], 3)

    def test_scanned_pdf_detection_skips_native_and_blank_pages_and_preserves_metadata(self):
        raw_pdf = make_mixed_scanned_pdf(
            "Native Executive Summary",
            ("SCANNED INVOICE 9042", "APPROVED BY FINANCE"),
            include_blank=True,
        )

        class _SpyOcr:
            def __init__(self):
                self.calls = 0

            def predict(self, image_array):
                self.calls += 1
                self.last_shape = tuple(image_array.shape)
                return [{"rec_texts": ["SCANNED INVOICE 9042", "APPROVED BY FINANCE"], "rec_scores": [0.96, 0.88]}]

        spy = _SpyOcr()
        result = extract_pdf(raw_pdf, ocr_engine=spy)

        self.assertEqual(spy.calls, 1)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.pdf_metadata["title"], "Field Manual")
        self.assertEqual(result.pdf_metadata["page_count"], 3)
        self.assertEqual(result.pdf_metadata["native_page_count"], 1)
        self.assertEqual(result.pdf_metadata["ocr_page_count"], 1)
        self.assertEqual(result.pdf_metadata["ocr_pages"], "2")

        p1, p2, p3 = result.pages
        self.assertFalse(p1.ocr_used)
        self.assertIsNone(p1.ocr_confidence)
        self.assertIn("Native Executive Summary", result.text[p1.start:p1.end])

        self.assertTrue(p2.ocr_used)
        self.assertEqual(p2.ocr_confidence, 0.92)
        self.assertEqual(result.text[p2.start:p2.end], "SCANNED INVOICE 9042\nAPPROVED BY FINANCE")

        self.assertFalse(p3.ocr_used)
        self.assertIsNone(p3.ocr_confidence)
        self.assertEqual(result.text[p3.start:p3.end], "")

    def test_scanned_pdf_ocr_failures_and_page_level_persistence(self):
        class _FailOcr:
            def predict(self, image_array):
                raise RuntimeError("ocr worker crashed")

        mixed_pdf = make_mixed_scanned_pdf("Native Opening Note", ("UNREADABLE SCAN",), include_blank=False)
        partial = extract_pdf(mixed_pdf, ocr_engine=_FailOcr())
        self.assertEqual(partial.status, "partial")
        self.assertEqual(partial.pdf_metadata["ocr_failed_pages"], "2")
        self.assertIn("Native Opening Note", partial.text)

        scan_only_pdf = make_mixed_scanned_pdf(None, ("ONLY SCAN",), include_blank=False)
        unreadable = extract_pdf(scan_only_pdf, ocr_engine=_FailOcr())
        self.assertEqual(unreadable.status, "unreadable")
        self.assertEqual(unreadable.pdf_metadata["ocr_failed_pages"], "1")

        base = Path(self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True))).resolve()
        docs, data = base / "docs", base / "data"
        docs.mkdir()
        (docs / "mixed.pdf").write_bytes(
            make_mixed_scanned_pdf("Native Opening Note", ("SCANNED AUDIT TOKEN",), include_blank=True)
        )

        class _StubEmbedder:
            model_name = "stub-embedder"

            def embed_chunks(self, chunks):
                from backend.app.embeddings import EmbeddedChunk
                for chunk in chunks:
                    yield EmbeddedChunk(chunk, self.embed_query(chunk.text))

            def embed_query(self, text):
                vec = [0.0] * 384
                for token in str(text).casefold().split():
                    vec[sum(ord(c) for c in token) % 384] += 1.0
                norm = sum(v * v for v in vec) ** 0.5 or 1.0
                return [v / norm for v in vec]

        stub_ocr = type(
            "StubOcr",
            (),
            {"predict": staticmethod(lambda img: [{"rec_texts": ["SCANNED AUDIT TOKEN"], "rec_scores": [0.93]}])},
        )()
        catalog = MetadataStore(data / "catalog.db")
        keywords = KeywordChunkStore(data / "catalog.db")
        embedder = _StubEmbedder()
        with closing(TextChunkStore(data / "chroma")) as vectors, patch(
            "backend.app.ocr_extractor._get_default_engine", return_value=stub_ocr
        ):
            directory_id = index_directory(docs, catalog, embedder, vectors, keywords=keywords)
            rows = catalog.files(directory_id)
            file_id = rows[0]["id"]
            with catalog.write() as db:
                page_rows = db.execute(
                    "SELECT page_number, ocr_used, ocr_confidence FROM pdf_pages WHERE file_id=? ORDER BY page_number",
                    (file_id,),
                ).fetchall()
            self.assertEqual(
                [(r["page_number"], r["ocr_used"], r["ocr_confidence"]) for r in page_rows],
                [(1, 0, None), (2, 1, 0.93), (3, 0, None)],
            )

            for resp in (
                search(SearchRequest(query="SCANNED AUDIT TOKEN", extension=".pdf"), lambda: embedder, catalog, vectors),
                keyword_search(SearchRequest(query="AUDIT TOKEN", extension=".pdf"), catalog, keywords),
                hybrid_search(SearchRequest(query="AUDIT TOKEN", extension=".pdf"), lambda: embedder, catalog, vectors, keywords),
            ):
                self.assertTrue(resp.results)
                hit = resp.results[0]
                self.assertEqual(hit.page_number, 2)
                self.assertEqual(hit.ocr_confidence, 0.93)
                self.assertEqual(hit.pdf_metadata["ocr_pages"], "2")

            native_kw = keyword_search(SearchRequest(query="Native Opening Note", extension=".pdf"), catalog, keywords)
            self.assertEqual(native_kw.results[0].page_number, 1)
            self.assertIsNone(native_kw.results[0].ocr_confidence)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires live PaddleOCR and cached MiniLM weights")
    def test_real_paddleocr_and_minilm_on_scanned_pdf(self):
        from backend.app.embeddings import TextEmbedder

        base = Path(self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True))).resolve()
        docs, data = base / "docs", base / "data"
        docs.mkdir()
        (docs / "scanned_report.pdf").write_bytes(
            make_mixed_scanned_pdf(
                "Table of Contents: Introduction",
                ("RECALLX SCANNED PDF", "CONFIDENTIAL LEDGER 5510"),
                include_blank=False,
            )
        )
        catalog = MetadataStore(data / "catalog.db")
        keywords = KeywordChunkStore(data / "catalog.db")
        embedder = TextEmbedder(local_files_only=True)
        with closing(TextChunkStore(data / "chroma")) as vectors:
            index_directory(docs, catalog, embedder, vectors, keywords=keywords)
            resp = hybrid_search(
                SearchRequest(query="confidential ledger number", extension=".pdf"),
                lambda: embedder,
                catalog,
                vectors,
                keywords,
            )
            self.assertTrue(resp.results)
            self.assertEqual(resp.results[0].page_number, 2)
            self.assertGreater(resp.results[0].ocr_confidence, 0.5)
            self.assertEqual(resp.results[0].pdf_metadata["ocr_pages"], "2")
