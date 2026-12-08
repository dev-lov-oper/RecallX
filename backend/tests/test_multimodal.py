from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError
import pymupdf

from backend.app.clip_embeddings import CLIP_EMBEDDING_DIM
from backend.app.embeddings import EmbeddedChunk
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.multimodal import MultimodalSearchRequest, search_multimodal
from backend.app.vector_store import TextChunkStore
from backend.app.visual_store import VisualImageStore


def _make_docx(path: Path, heading: str, body: str) -> None:
    doc = Document()
    doc.core_properties.title = "Design Spec"
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    doc.save(path)


def _make_pdf(path: Path, *pages: str) -> None:
    with pymupdf.open() as doc:
        doc.set_metadata({"title": "Ops Handbook"})
        for page_text in pages:
            page = doc.new_page()
            if page_text:
                page.insert_text((40, 60), page_text)
        path.write_bytes(doc.tobytes())


def _make_text_png(path: Path, *lines: str) -> None:
    image = Image.new("RGB", (760, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            font = ImageFont.truetype(str(candidate), size=34)
            break
    if font is None:
        font = ImageFont.load_default(size=34)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 64
    buf = BytesIO()
    image.save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


def _make_shape_jpg(path: Path, kind: str = "blue_square") -> None:
    image = Image.new("RGB", (320, 240), color=(15, 35, 95))
    draw = ImageDraw.Draw(image)
    if kind == "red_circle":
        image = Image.new("RGB", (320, 240), color=(255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.ellipse((60, 20, 260, 220), fill=(225, 25, 25))
    else:
        draw.rectangle((60, 40, 260, 200), fill=(35, 145, 255))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    path.write_bytes(buf.getvalue())


def _vec(dim: int, hot: dict[int, float]) -> list[float]:
    arr = [0.0] * dim
    for idx, val in hot.items():
        arr[idx % dim] += val
    norm = sum(v * v for v in arr) ** 0.5 or 1.0
    return [v / norm for v in arr]


class _StubMiniLM:
    model_name = "stub-minilm-384"

    def embed_chunks(self, chunks):
        for chunk in chunks:
            yield EmbeddedChunk(chunk, self.embed_query(chunk.text))

    def embed_query(self, text: str) -> list[float]:
        low = text.casefold()
        hot = {}
        if "gateway" in low or "timeout" in low or "retry" in low:
            hot[1] = 1.0
        if "ingress" in low or "diagram" in low:
            hot[2] = 1.0
        if "manual" in low or "deployment" in low or "ops" in low:
            hot[3] = 1.0
        if not hot:
            hot[10] = 1.0
        return _vec(384, hot)


class _StubClip:
    def encode_image(self, data: bytes) -> list[float]:
        with Image.open(BytesIO(data)) as img:
            r, g, b = img.convert("RGB").getpixel((img.width // 2, img.height // 2))
        if b > 150 and r < 80:
            return _vec(CLIP_EMBEDDING_DIM, {4: 1.0})
        return _vec(CLIP_EMBEDDING_DIM, {2: 1.0})

    def embed_query(self, query: str) -> list[float]:
        low = query.casefold()
        hot = {}
        if "blue" in low or "ocean" in low or "square" in low:
            hot[4] = 1.0
        if "diagram" in low or "gateway" in low or "ingress" in low:
            hot[2] = 1.0
        if not hot:
            hot[20] = 1.0
        return _vec(CLIP_EMBEDDING_DIM, hot)


class _StubOcr:
    def predict(self, image_array):
        # Recognize white-background text PNG while leaving dark-blue JPEG empty.
        pixel = int(image_array[5, 5, 0])
        if pixel > 200:
            return [{"rec_texts": ["Kubernetes Ingress Diagram", "Gateway Timeout 30s"], "rec_scores": [0.95, 0.89]}]
        return [{"rec_texts": [], "rec_scores": []}]


class MultimodalSearchTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_validation_and_empty_stores_skip_encoders(self):
        data_dir = self.root / "empty"
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        keywords = KeywordChunkStore(data_dir / "catalog.sqlite3")
        with closing(TextChunkStore(data_dir / "chroma")) as vectors:
            visual_store = VisualImageStore(client=vectors._client)
            resp = search_multimodal(
                MultimodalSearchRequest(query="anything"),
                lambda: self.fail("TextEmbedder should not be called on empty stores"),
                lambda: self.fail("ClipEmbedder should not be called on empty stores"),
                catalog,
                vectors,
                visual_store=visual_store,
                keywords=keywords,
            )
            self.assertEqual(resp.results, [])
            self.assertFalse(resp.has_more)

        for bad in (
            {"query": "   "},
            {"query": "test", "result_type": "video"},
            {"query": "test", "collections": "unknown"},
            {"query": "test", "text_weight": 0, "ocr_weight": 0, "visual_weight": 0, "keyword_weight": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                MultimodalSearchRequest(**bad)

    def test_unified_multimodal_search_preserves_metadata_and_separates_spaces(self):
        proj = self.root / "workspace"
        proj.mkdir()
        pdf_path = proj / "handbook.pdf"
        docx_path = proj / "spec.docx"
        code_path = proj / "retry.py"
        ocr_img_path = proj / "diagram.png"
        photo_path = proj / "blue_panel.jpg"

        _make_pdf(pdf_path, "Intro", "Gateway timeout recovery procedure in production.")
        _make_docx(docx_path, "Architecture", "Deployment runbook and gateway overview.")
        code_path.write_text("def handle_gateway_timeout(retry_budget):\n    return retry_budget - 1\n", encoding="utf-8")
        _make_text_png(ocr_img_path, "Kubernetes Ingress Diagram", "Gateway Timeout 30s")
        _make_shape_jpg(photo_path, "blue_square")

        data_dir = self.root / "data"
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        keywords = KeywordChunkStore(data_dir / "catalog.sqlite3")
        stub_minilm = _StubMiniLM()
        stub_clip = _StubClip()

        with closing(TextChunkStore(data_dir / "chroma")) as vectors, patch(
            "backend.app.ocr_extractor._get_default_engine", return_value=_StubOcr()
        ):
            visual_store = VisualImageStore(client=vectors._client)
            index_directory(
                proj,
                catalog,
                stub_minilm,
                vectors,
                project="Platform",
                keywords=keywords,
                clip_embedder=stub_clip,
                visual_store=visual_store,
            )

        with patch("backend.app.main.TextEmbedder", return_value=stub_minilm), patch(
            "backend.app.main.ClipEmbedder", return_value=stub_clip
        ), TestClient(create_app(data_dir)) as client:
            post_resp = client.post(
                "/search/multimodal",
                json={"query": "gateway timeout diagram", "limit": 10},
            )
            get_resp = client.get(
                "/search/multimodal",
                params={"query": "gateway timeout diagram", "limit": 10},
            )
            self.assertEqual(post_resp.status_code, 200, post_resp.text)
            self.assertEqual(get_resp.status_code, 200, get_resp.text)
            self.assertEqual(post_resp.json(), get_resp.json())

            results = post_resp.json()["results"]
            by_name = {}
            for item in results:
                by_name.setdefault(item["file_name"], item)
            self.assertIn("handbook.pdf", by_name)
            self.assertIn("spec.docx", by_name)
            self.assertIn("retry.py", by_name)
            self.assertIn("diagram.png", by_name)
            self.assertIn("blue_panel.jpg", by_name)

            # Single unified entry for diagram.png combining image_ocr + image_visual + keyword metadata!
            self.assertEqual(sum(1 for item in results if item["file_name"] == "diagram.png"), 1)
            diag = by_name["diagram.png"]
            self.assertEqual(diag["result_type"], "image")
            self.assertEqual(diag["path"], str(ocr_img_path))
            self.assertEqual(diag["ocr_confidence"], 0.92)
            self.assertEqual(diag["ocr_metadata"]["image_path"], str(ocr_img_path))
            self.assertEqual((diag["width"], diag["height"], diag["dimensions"]), (760, 220, "760x220"))
            self.assertEqual(diag["image_format"], "PNG")
            self.assertIn("image_ocr", diag["matched_sources"])
            self.assertIn("image_visual", diag["matched_sources"])
            self.assertIn("Ingress", diag["snippet"])

            # Document & code metadata preserved!
            pdf_hit = by_name["handbook.pdf"]
            self.assertEqual(pdf_hit["result_type"], "document")
            self.assertEqual(pdf_hit["page_number"], 2)
            self.assertEqual(pdf_hit["pdf_metadata"]["title"], "Ops Handbook")

            docx_hit = by_name["spec.docx"]
            self.assertEqual(docx_hit["result_type"], "document")
            self.assertEqual(docx_hit["docx_metadata"]["title"], "Design Spec")
            self.assertEqual(docx_hit["docx_block"]["heading_path"], ["Architecture"])

            code_hit = by_name["retry.py"]
            self.assertEqual(code_hit["result_type"], "code")
            self.assertEqual(code_hit["kind"], "source")
            self.assertEqual(code_hit["source_collection"], "text_chunks")

            # Visual-only photo has image dimensions preserved cleanly!
            photo_hit = by_name["blue_panel.jpg"]
            self.assertEqual(photo_hit["result_type"], "image")
            self.assertEqual(photo_hit["source_collection"], "image_visual")
            self.assertEqual(photo_hit["dimensions"], "320x240")

            # Filtering by result_type works across document, code, and image!
            code_only = client.post(
                "/search/multimodal",
                json={"query": "gateway timeout", "result_type": "code"},
            ).json()["results"]
            self.assertEqual([r["file_name"] for r in code_only], ["retry.py"])

            img_only = client.post(
                "/search/multimodal",
                json={"query": "blue ocean square", "result_type": "image"},
            ).json()["results"]
            self.assertTrue(img_only)
            self.assertTrue(all(r["result_type"] == "image" for r in img_only))
            self.assertEqual(img_only[0]["file_name"], "blue_panel.jpg")

        # Lazy encoder isolation: code filter must NOT invoke CLIP; visual-only collection must NOT invoke MiniLM.
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        keywords = KeywordChunkStore(data_dir / "catalog.sqlite3")
        with closing(TextChunkStore(data_dir / "chroma")) as vectors:
            visual_store = VisualImageStore(client=vectors._client)
            code_res = search_multimodal(
                MultimodalSearchRequest(query="gateway", result_type="code"),
                lambda: stub_minilm,
                lambda: self.fail("CLIP should not load for code-only query"),
                catalog,
                vectors,
                visual_store=visual_store,
                keywords=keywords,
            )
            self.assertEqual([r.file_name for r in code_res.results], ["retry.py"])

            vis_res = search_multimodal(
                MultimodalSearchRequest(query="blue square", collections=["image_visual"], include_keyword=False),
                lambda: self.fail("MiniLM should not load for image_visual-only query"),
                lambda: stub_clip,
                catalog,
                vectors,
                visual_store=visual_store,
                keywords=keywords,
            )
            self.assertEqual(vis_res.results[0].file_name, "blue_panel.jpg")

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires live MiniLM, PaddleOCR, and CLIP weights")
    def test_real_models_multimodal_retrieval_end_to_end(self):
        docs = self.root / "live_project"
        docs.mkdir()
        pdf_path = docs / "ops.pdf"
        code_path = docs / "auth.py"
        ocr_img = docs / "billing_error.png"
        circle_img = docs / "red_circle.jpg"

        _make_pdf(pdf_path, "Database backup policy and recovery checkpoints.")
        code_path.write_text("def verify_refresh_token(token: str) -> bool:\n    return token.startswith('rx_')\n", encoding="utf-8")
        _make_text_png(ocr_img, "PAYMENT GATEWAY", "ERROR 504 TIMEOUT")
        _make_shape_jpg(circle_img, "red_circle")

        data_dir = self.root / "live_data"
        with TestClient(create_app(data_dir)) as client:
            indexed = client.post("/projects/index", json={"path": str(docs), "project": "LiveMM"})
            self.assertEqual(indexed.status_code, 200, indexed.text)
            self.assertEqual(indexed.json()["indexed_files"], 4)

            all_res = client.post("/search/multimodal", json={"query": "payment gateway error timeout", "limit": 10})
            self.assertEqual(all_res.status_code, 200, all_res.text)
            items = all_res.json()["results"]
            self.assertEqual({item["result_type"] for item in items}, {"document", "code", "image"})
            self.assertEqual(items[0]["file_name"], "billing_error.png")
            self.assertGreater(items[0]["ocr_confidence"], 0.5)
            self.assertEqual(items[0]["image_format"], "PNG")

            vis_res = client.post(
                "/search/multimodal",
                json={"query": "a bright red circle on white background", "result_type": "image"},
            )
            self.assertEqual(vis_res.status_code, 200, vis_res.text)
            self.assertEqual(vis_res.json()["results"][0]["file_name"], "red_circle.jpg")
