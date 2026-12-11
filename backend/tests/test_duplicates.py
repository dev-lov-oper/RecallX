from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import fitz
from docx import Document
from PIL import Image

from backend.app.embeddings import EmbeddedChunk
from backend.app.extractors import ExtractionResult
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.metadata import MetadataStore
from backend.app.search import (
    SearchRequest,
    VisualSearchRequest,
    hybrid_search,
    keyword_search_files,
    search_images,
    search_paginated,
)
from backend.app.vector_store import TextChunkStore
from backend.app.visual_store import VisualImageStore


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(heading: str, body: str) -> bytes:
    doc = Document()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _unit_vec(index: int, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


class DuplicateDetectionTest(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.proj_a = base / "ProjectAlpha"
        self.proj_b = base / "ProjectBeta"
        self.proj_a.mkdir()
        self.proj_b.mkdir()

        self.database = base / "state" / "catalog.sqlite3"
        self.catalog = MetadataStore(self.database)
        self.keywords = KeywordChunkStore(self.database)
        self.vectors = TextChunkStore(base / "state" / "chroma")
        self.addCleanup(self.vectors.close)
        self.visual_store = VisualImageStore(client=self.vectors._client)

    def test_sha256_duplicate_detection_across_all_content_types_and_projects(self):
        extract_calls: list[str] = []
        text_embed_calls: list[list[str]] = []
        clip_embed_calls: int = 0

        from backend.app.extractors import extract_bytes as real_extract_bytes

        def spy_extract(file, data):
            extract_calls.append(file.path.name)
            if file.kind == "image":
                return ExtractionResult(
                    status="ok",
                    text="receipt duplicate ocr token",
                    ocr_metadata={"line_count": 1, "mean_confidence": 0.96},
                )
            return real_extract_bytes(file, data)

        class SpyTextEmbedder:
            def embed_chunks(self, chunks):
                chunk_list = list(chunks)
                text_embed_calls.append([c.text for c in chunk_list])
                return [EmbeddedChunk(c, _unit_vec(i + 1, 384)) for i, c in enumerate(chunk_list)]

            def embed_query(self, query: str) -> list[float]:
                return _unit_vec(1, 384)

        class SpyClipEmbedder:
            def encode_image(self, data: bytes) -> list[float]:
                nonlocal clip_embed_calls
                clip_embed_calls += 1
                return _unit_vec(2, 512)

            def embed_query(self, query: str) -> list[float]:
                return _unit_vec(2, 512)

        text_embedder = SpyTextEmbedder()
        clip_embedder = SpyClipEmbedder()

        samples = {
            "notes.md": b"markdown duplicate text marker",
            "module.py": b"def python_duplicate_symbol():\n    return 'ok'\n",
            "report.pdf": _make_pdf_bytes("pdf duplicate content marker"),
            "spec.docx": _make_docx_bytes("Spec Heading", "docx duplicate body marker"),
            "scan.png": _make_png_bytes((40, 80, 120)),
        }

        for name, content in samples.items():
            (self.proj_a / name).write_bytes(content)
            (self.proj_b / f"copy_{name}").write_bytes(content)

        with patch("backend.app.indexing.extract_bytes", side_effect=spy_extract):
            dir_a = index_directory(
                self.proj_a,
                self.catalog,
                text_embedder,
                self.vectors,
                project="ProjectAlpha",
                keywords=self.keywords,
                clip_embedder=clip_embedder,
                visual_store=self.visual_store,
            )
            self.assertEqual(len(extract_calls), 5)
            calls_after_a = len(text_embed_calls)
            self.assertGreaterEqual(calls_after_a, 1)
            self.assertEqual(clip_embed_calls, 1)

            # Indexing identical copies in ProjectBeta must NOT re-extract or re-embed
            dir_b = index_directory(
                self.proj_b,
                self.catalog,
                text_embedder,
                self.vectors,
                project="ProjectBeta",
                keywords=self.keywords,
                clip_embedder=clip_embedder,
                visual_store=self.visual_store,
            )
            self.assertEqual(len(extract_calls), 5)
            self.assertEqual(len(text_embed_calls), calls_after_a)
            self.assertEqual(clip_embed_calls, 1)

        rows_a = {r["relative_path"]: r for r in self.catalog.files(dir_a)}
        rows_b = {r["relative_path"]: r for r in self.catalog.files(dir_b)}

        for name in samples:
            orig = rows_a[name]
            dup = rows_b[f"copy_{name}"]
            self.assertEqual(orig["status"], "indexed", orig["error"])
            self.assertEqual(dup["status"], "indexed", dup["error"])
            self.assertIsNone(orig["duplicate_of"])
            self.assertEqual(dup["duplicate_of"], orig["id"])
            self.assertEqual(orig["sha256"], dup["sha256"])

        # Preserved DOCX / PDF / OCR metadata on duplicates
        with closing(self.catalog._connect()) as db:
            self.assertIsNotNone(
                db.execute("SELECT 1 FROM pdf_documents WHERE file_id=?", (rows_b["copy_report.pdf"]["id"],)).fetchone()
            )
            self.assertIsNotNone(
                db.execute("SELECT 1 FROM docx_documents WHERE file_id=?", (rows_b["copy_spec.docx"]["id"],)).fetchone()
            )
            self.assertIsNotNone(
                db.execute("SELECT 1 FROM ocr_documents WHERE file_id=?", (rows_b["copy_scan.png"]["id"],)).fetchone()
            )

        # Project-filtered search returns each copy's own path and project association
        for token in ("markdown", "python_duplicate_symbol", "pdf", "docx", "receipt"):
            alpha_hits = keyword_search_files(
                SearchRequest(query=token, project="ProjectAlpha", limit=10),
                self.catalog,
                self.keywords,
            )
            beta_hits = keyword_search_files(
                SearchRequest(query=token, project="ProjectBeta", limit=10),
                self.catalog,
                self.keywords,
            )
            self.assertEqual(len(alpha_hits.results), 1)
            self.assertEqual(len(beta_hits.results), 1)
            self.assertEqual(alpha_hits.results[0].project, "ProjectAlpha")
            self.assertEqual(beta_hits.results[0].project, "ProjectBeta")
            self.assertTrue(beta_hits.results[0].relative_path.startswith("copy_"))

        # Visual search returns both projects independently
        visual_beta = search_images(
            VisualSearchRequest(query="receipt", project="ProjectBeta", limit=5),
            lambda: clip_embedder,
            self.catalog,
            self.visual_store,
        )
        self.assertEqual(len(visual_beta.results), 1)
        self.assertEqual(visual_beta.results[0].relative_path, "copy_scan.png")

        # Delete ALL originals in ProjectAlpha and re-index ProjectAlpha
        for name in samples:
            (self.proj_a / name).unlink()
        index_directory(
            self.proj_a,
            self.catalog,
            text_embedder,
            self.vectors,
            project="ProjectAlpha",
            keywords=self.keywords,
            clip_embedder=clip_embedder,
            visual_store=self.visual_store,
        )

        # ProjectBeta duplicates must remain completely searchable across all modes
        for token in ("markdown", "python_duplicate_symbol", "pdf", "docx", "receipt"):
            sem = search_paginated(
                SearchRequest(query=token, limit=10),
                lambda: text_embedder,
                self.catalog,
                self.vectors,
            )
            kw = keyword_search_files(
                SearchRequest(query=token, limit=10), self.catalog, self.keywords
            )
            hyb = hybrid_search(
                SearchRequest(query=token, limit=10),
                lambda: text_embedder,
                self.catalog,
                self.vectors,
                self.keywords,
            )
            self.assertTrue(any(r.relative_path.startswith("copy_") for r in sem.results))
            self.assertEqual(len(kw.results), 1)
            self.assertTrue(kw.results[0].relative_path.startswith("copy_"))
            self.assertTrue(any(r.relative_path.startswith("copy_") for r in hyb.results))

        visual_after_delete = search_images(
            VisualSearchRequest(query="receipt", limit=5),
            lambda: clip_embedder,
            self.catalog,
            self.visual_store,
        )
        self.assertEqual([r.relative_path for r in visual_after_delete.results], ["copy_scan.png"])
