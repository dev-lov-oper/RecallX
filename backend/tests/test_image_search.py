from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from backend.app.clip_embeddings import CLIP_EMBEDDING_DIM, ClipEmbedder
from backend.app.embeddings import EmbeddedChunk
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.search import VisualSearchRequest, search_images
from backend.app.vector_store import TextChunkStore
from backend.app.visual_store import VisualImageStore


def _make_scene_bytes(kind: str, fmt: str = "PNG", *, size: tuple[int, int] = (240, 180)) -> bytes:
    image = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    if kind == "red_circle":
        draw.ellipse((45, 25, size[0] - 45, size[1] - 25), fill=(225, 20, 20))
    elif kind == "blue_square":
        image = Image.new("RGB", size, color=(15, 35, 95))
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 30, size[0] - 45, size[1] - 30), fill=(35, 145, 255))
    elif kind == "green_triangle":
        draw.polygon([(size[0] // 2, 20), (30, size[1] - 20), (size[0] - 30, size[1] - 20)], fill=(25, 165, 45))
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _basis_512(index: int, secondary: float = 0.0) -> list[float]:
    vec = [0.0] * CLIP_EMBEDDING_DIM
    vec[index] = 1.0
    if secondary:
        vec[(index + 1) % CLIP_EMBEDDING_DIM] = secondary
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


class _StubTextEmbedder:
    model_name = "stub-text"

    def embed_chunks(self, chunks):
        for chunk in chunks:
            yield EmbeddedChunk(chunk, _basis_512(0)[:384])

    def embed_query(self, query):
        return _basis_512(0)[:384]


class _StubClipEmbedder:
    def encode_image(self, data: bytes) -> list[float]:
        with Image.open(BytesIO(data)) as img:
            r, g, b = img.convert("RGB").getpixel((img.width // 2, img.height // 2))
        if r > 150 and g < 80:
            return _basis_512(1)
        if b > 150 and r < 80:
            return _basis_512(2)
        return _basis_512(3)

    def embed_query(self, query: str) -> list[float]:
        text = query.casefold()
        if "red" in text or "circle" in text:
            return _basis_512(1, secondary=0.1)
        if "blue" in text or "square" in text:
            return _basis_512(2, secondary=0.1)
        return _basis_512(3, secondary=0.1)


class _EmptyOcr:
    def predict(self, image_array):
        return [{"rec_texts": [], "rec_scores": []}]


class ImageSemanticRetrievalTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_validation_and_empty_index_behavior(self):
        data_dir = self.root / "empty_data"
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        with closing(VisualImageStore(data_dir / "chroma")) as visual_store:
            resp = search_images(
                VisualSearchRequest(query="sunset over mountains"),
                lambda: self.fail("CLIP should not load for an empty visual index"),
                catalog,
                visual_store,
            )
            self.assertEqual(resp.results, [])
            self.assertFalse(resp.has_more)

        for kwargs in (
            {"query": "   "},
            {"query": "red", "limit": 0},
            {"query": "red", "offset": -1},
            {"query": "red", "extension": ".zip"},
            {"query": "red", "min_score": True},
            {"query": "red", "modified_after": "2026-05-02", "modified_before": "2026-05-01"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                VisualSearchRequest(**kwargs)

    def test_text_to_image_search_endpoints_filters_metadata_and_deduplication(self):
        album_a = self.root / "album_a"
        sub_a = album_a / "exports"
        album_b = self.root / "album_b"
        sub_a.mkdir(parents=True)
        album_b.mkdir(parents=True)

        red_bytes = _make_scene_bytes("red_circle", "PNG", size=(240, 180))
        blue_bytes = _make_scene_bytes("blue_square", "JPEG", size=(320, 240))
        green_bytes = _make_scene_bytes("green_triangle", "WEBP", size=(400, 300))

        red_path = album_a / "a_red_circle.png"
        red_dup_path = sub_a / "red_dup.png"
        blue_path = sub_a / "blue_square.jpg"
        green_path = album_b / "green_triangle.webp"

        red_path.write_bytes(red_bytes)
        red_dup_path.write_bytes(red_bytes)
        blue_path.write_bytes(blue_bytes)
        green_path.write_bytes(green_bytes)

        data_dir = self.root / "data"
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        keywords = KeywordChunkStore(data_dir / "catalog.sqlite3")
        stub_clip = _StubClipEmbedder()

        with closing(TextChunkStore(data_dir / "chroma")) as vectors, patch(
            "backend.app.ocr_extractor._get_default_engine", return_value=_EmptyOcr()
        ):
            visual_store = VisualImageStore(client=vectors._client)
            dir_a = index_directory(
                album_a, catalog, _StubTextEmbedder(), vectors,
                project="Marketing", keywords=keywords, clip_embedder=stub_clip, visual_store=visual_store,
            )
            dir_b = index_directory(
                album_b, catalog, _StubTextEmbedder(), vectors,
                project="Product", keywords=keywords, clip_embedder=stub_clip, visual_store=visual_store,
            )

        with patch("backend.app.main.ClipEmbedder", return_value=stub_clip):
            with TestClient(create_app(data_dir)) as client:
                post_resp = client.post("/search/images", json={"query": "bright red circle", "limit": 2})
                get_resp = client.get("/search/images", params={"query": "bright red circle", "limit": 2})
                self.assertEqual(post_resp.status_code, 200, post_resp.text)
                self.assertEqual(get_resp.status_code, 200, get_resp.text)
                self.assertEqual(post_resp.json(), get_resp.json())

                body = post_resp.json()
                self.assertTrue(body["has_more"])
                self.assertEqual(len(body["results"]), 2)
                top = body["results"][0]
                self.assertEqual(top["path"], str(red_path))
                self.assertEqual(top["file_uri"], red_path.as_uri())
                self.assertEqual(top["relative_path"], "a_red_circle.png")
                self.assertEqual(top["project"], "Marketing")
                self.assertEqual(top["project_id"], dir_a)
                self.assertEqual((top["width"], top["height"], top["dimensions"]), (240, 180, "240x180"))
                self.assertEqual(top["format"], "PNG")
                self.assertEqual(top["extension"], ".png")
                self.assertGreater(top["score"], body["results"][1]["score"])

                # Deduplicate=false exposes the identical-hash copy too.
                with_dups = client.post(
                    "/search/images",
                    json={"query": "bright red circle", "limit": 10, "deduplicate": False},
                ).json()
                self.assertEqual(len(with_dups["results"]), 4)
                dup_item = next(item for item in with_dups["results"] if item["relative_path"].endswith("red_dup.png"))
                self.assertEqual(dup_item["duplicate_of"], top["file_id"])

                # Project, directory, and extension filters.
                proj_b = client.post("/search/images", json={"query": "shapes", "project": "Product"}).json()
                self.assertEqual([r["path"] for r in proj_b["results"]], [str(green_path)])
                self.assertEqual(proj_b["results"][0]["project_id"], dir_b)

                dir_filtered = client.get(
                    "/search/images",
                    params={"query": "blue", "directory": "exports", "extension": ".jpg"},
                ).json()
                self.assertEqual([r["path"] for r in dir_filtered["results"]], [str(blue_path)])

                # High min_score filters out non-matching vectors cleanly.
                strict = client.post(
                    "/search/images",
                    json={"query": "bright red circle", "min_score": 0.9},
                ).json()
                self.assertEqual([r["path"] for r in strict["results"]], [str(red_path)])

                # Linked file navigation endpoint works with returned file_id.
                nav = client.get(f"/files/{top['file_id']}").json()
                self.assertEqual(nav["path"], str(red_path))

        # Stale/modified file mismatch is filtered safely by catalog lookup.
        with catalog.write() as db:
            db.execute("UPDATE files SET status='removed' WHERE id=?", (top["file_id"],))
        with patch("backend.app.main.ClipEmbedder", return_value=stub_clip), TestClient(create_app(data_dir, enable_watcher=False)) as client:
            after_remove = client.post("/search/images", json={"query": "bright red circle", "min_score": 0.9}).json()
            self.assertEqual(after_remove["results"], [])

        # Unavailable cached CLIP model reports 503 cleanly.
        with patch("backend.app.main.ClipEmbedder", side_effect=OSError("missing cache")), TestClient(create_app(data_dir, enable_watcher=False)) as client:
            err = client.post("/search/images", json={"query": "red circle"})
            self.assertEqual(err.status_code, 503)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached clip-ViT-B-32 and MiniLM weights")
    def test_real_clip_text_to_image_semantic_retrieval_via_api(self):
        docs = self.root / "gallery"
        docs.mkdir()
        red_path = docs / "red.png"
        blue_path = docs / "blue.jpg"
        green_path = docs / "green.webp"
        red_path.write_bytes(_make_scene_bytes("red_circle", "PNG", size=(224, 224)))
        blue_path.write_bytes(_make_scene_bytes("blue_square", "JPEG", size=(320, 240)))
        green_path.write_bytes(_make_scene_bytes("green_triangle", "WEBP", size=(280, 220)))

        data_dir = self.root / "live_data"
        with TestClient(create_app(data_dir)) as client:
            indexed = client.post("/projects/index", json={"path": str(docs), "project": "GalleryLive"})
            self.assertEqual(indexed.status_code, 200, indexed.text)
            self.assertEqual(indexed.json()["indexed_files"], 3)

            for query_text, expected_path, expected_dims in (
                ("a red circle on white background", red_path, "224x224"),
                ("a blue square", blue_path, "320x240"),
                ("a green triangle", green_path, "280x220"),
            ):
                with self.subTest(query_text=query_text):
                    resp = client.post("/search/images", json={"query": query_text, "limit": 3})
                    self.assertEqual(resp.status_code, 200, resp.text)
                    results = resp.json()["results"]
                    self.assertEqual(len(results), 3)
                    self.assertEqual(results[0]["path"], str(expected_path))
                    self.assertEqual(results[0]["dimensions"], expected_dims)
                    self.assertEqual(results[0]["project"], "GalleryLive")
                    self.assertGreater(results[0]["score"], results[1]["score"])
