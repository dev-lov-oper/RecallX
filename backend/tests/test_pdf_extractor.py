import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import pymupdf

from backend.app.chunking import chunk_text
from backend.app.extractors import extract_file
from backend.app.pdf_extractor import extract_pdf
from backend.app.scanner import scan_directory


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
