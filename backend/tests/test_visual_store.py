from contextlib import closing
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from PIL import Image, ImageDraw

from backend.app.clip_embeddings import CLIP_EMBEDDING_DIM, ClipEmbedder
from backend.app.embeddings import EmbeddedChunk
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore
from backend.app.visual_store import IMAGE_VISUAL_COLLECTION, VisualImageRecord, VisualImageStore


def _make_visual_bytes(kind: str, fmt: str = "PNG", *, size: tuple[int, int] = (240, 180)) -> bytes:
    image = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    if kind == "red_circle":
        draw.ellipse((40, 20, size[0] - 40, size[1] - 20), fill=(220, 25, 25))
    elif kind == "blue_square":
        image = Image.new("RGB", size, color=(20, 40, 100))
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 30, size[0] - 40, size[1] - 30), fill=(40, 150, 255))
    elif kind == "green_triangle":
        draw.polygon([(size[0] // 2, 20), (30, size[1] - 20), (size[0] - 30, size[1] - 20)], fill=(30, 170, 50))
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _basis_512(index: int) -> list[float]:
    vec = [0.0] * CLIP_EMBEDDING_DIM
    vec[index % CLIP_EMBEDDING_DIM] = 1.0
    return vec


class _StubTextEmbedder:
    model_name = "stub-text"

    def embed_chunks(self, chunks):
        for chunk in chunks:
            yield EmbeddedChunk(chunk, _basis_512(0)[:384])

    def embed_query(self, query):
        return _basis_512(0)[:384]


class _SpyClipEmbedder:
    def __init__(self):
        self.calls: list[int] = []

    def encode_image(self, data: bytes) -> list[float]:
        self.calls.append(len(data))
        return _basis_512(sum(data) % 50 + 1)


class _StubEmptyOcr:
    def predict(self, image_array):
        return [{"rec_texts": [], "rec_scores": []}]


class VisualStoreTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def test_persistent_collection_metadata_and_duplicate_dedup_search(self):
        chroma_dir = self.root / "chroma"
        store = VisualImageStore(chroma_dir)
        self.assertEqual(store.collection.name, IMAGE_VISUAL_COLLECTION)

        rec_a = VisualImageRecord(
            file_id="f-1",
            directory_id=3,
            project="BrandAssets",
            path=str(self.root / "logo.png"),
            relative_path="logo.png",
            extension=".png",
            image_format="PNG",
            width=320,
            height=240,
            size_bytes=1234,
            modified_ns=1000,
            sha256="hash-same",
        )
        rec_dup = VisualImageRecord(
            file_id="f-2",
            directory_id=3,
            project="BrandAssets",
            path=str(self.root / "copy" / "logo_copy.png"),
            relative_path="copy/logo_copy.png",
            extension=".png",
            image_format="PNG",
            width=320,
            height=240,
            size_bytes=1234,
            modified_ns=2000,
            sha256="hash-same",
            duplicate_of="f-1",
        )
        rec_other = VisualImageRecord(
            file_id="f-3",
            directory_id=4,
            project="Shots",
            path=str(self.root / "chart.webp"),
            relative_path="chart.webp",
            extension=".webp",
            image_format="WEBP",
            width=640,
            height=480,
            size_bytes=4567,
            modified_ns=3000,
            sha256="hash-other",
        )
        store.upsert([(rec_a, _basis_512(5)), (rec_dup, _basis_512(5)), (rec_other, _basis_512(9))])
        store.close()

        reopened = VisualImageStore(chroma_dir)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.count(), 3)

        got_record, got_vec = reopened.get("f-1")
        self.assertEqual(got_record.width, 320)
        self.assertEqual(got_record.height, 240)
        self.assertEqual(got_record.directory_id, 3)
        self.assertEqual(len(got_vec), 512)

        raw = reopened.collection.get(ids=["f-2"], include=["metadatas", "documents"])
        self.assertEqual(raw["metadatas"][0]["project_id"], 3)
        self.assertEqual(raw["metadatas"][0]["dimensions"], "320x240")
        self.assertEqual(raw["metadatas"][0]["image_path"], rec_dup.path)
        self.assertEqual(raw["metadatas"][0]["duplicate_of"], "f-1")

        dups = reopened.find_duplicates()
        self.assertEqual(list(dups.keys()), ["hash-same"])
        self.assertEqual([r.file_id for r in dups["hash-same"]], ["f-2", "f-1"])

        deduped = reopened.search(_basis_512(5), limit=5, deduplicate=True)
        self.assertEqual([h.record.file_id for h in deduped], ["f-1", "f-3"])

        all_hits = reopened.search(_basis_512(5), limit=5, deduplicate=False)
        self.assertEqual([h.record.file_id for h in all_hits], ["f-1", "f-2", "f-3"])

        proj4 = reopened.search(_basis_512(5), limit=5, where={"project_id": 4})
        self.assertEqual([h.record.file_id for h in proj4], ["f-3"])

        with self.assertRaises(ValueError):
            reopened.upsert([(rec_other, [0.1] * 384)])

    def test_persistent_incremental_indexing_duplicate_detection_and_lifecycle(self):
        docs = self.root / "photos"
        sub = docs / "copies"
        sub.mkdir(parents=True)
        red_bytes = _make_visual_bytes("red_circle", "PNG", size=(200, 120))
        blue_bytes = _make_visual_bytes("blue_square", "WEBP", size=(300, 220))
        (docs / "a_red.png").write_bytes(red_bytes)
        (sub / "b_red_copy.png").write_bytes(red_bytes)
        (docs / "c_blue.webp").write_bytes(blue_bytes)
        (docs / "broken.jpg").write_bytes(b"bad jpeg bytes")

        data_dir = self.root / "data"
        catalog = MetadataStore(data_dir / "catalog.sqlite3")
        keywords = KeywordChunkStore(data_dir / "catalog.sqlite3")
        vectors = TextChunkStore(data_dir / "chroma")
        self.addCleanup(vectors.close)
        visual_store = VisualImageStore(client=vectors._client)
        spy_clip = _SpyClipEmbedder()

        with patch("backend.app.ocr_extractor._get_default_engine", return_value=_StubEmptyOcr()):
            dir_id = index_directory(
                docs,
                catalog,
                _StubTextEmbedder(),
                vectors,
                project="VisionAlbum",
                keywords=keywords,
                clip_embedder=spy_clip,
                visual_store=visual_store,
            )

            # 3 valid images, 1 duplicate hash -> CLIP invoked only twice!
            self.assertEqual(len(spy_clip.calls), 2)
            self.assertEqual(visual_store.count(), 3)

            statuses = {row["relative_path"]: row["status"] for row in catalog.files(dir_id)}
            self.assertEqual(
                statuses,
                {
                    "a_red.png": "indexed",
                    str(Path("copies/b_red_copy.png")): "indexed",
                    "c_blue.webp": "indexed",
                    "broken.jpg": "error",
                },
            )

            dups = visual_store.find_duplicates()
            expected_hash = sha256(red_bytes).hexdigest()
            self.assertEqual(list(dups.keys()), [expected_hash])
            canon, dup = dups[expected_hash]
            self.assertIsNone(canon.duplicate_of)
            self.assertEqual(dup.duplicate_of, canon.file_id)

            # Second run with no changes: persistent incremental indexing avoids re-encoding!
            index_directory(
                docs,
                catalog,
                _StubTextEmbedder(),
                vectors,
                project="VisionAlbum",
                keywords=keywords,
                clip_embedder=spy_clip,
                visual_store=visual_store,
            )
            self.assertEqual(len(spy_clip.calls), 2)

            # Modifying an image updates dimensions and re-runs CLIP once; removing copy cleans it up.
            new_blue = _make_visual_bytes("green_triangle", "WEBP", size=(400, 260))
            (docs / "c_blue.webp").write_bytes(new_blue)
            (sub / "b_red_copy.png").unlink()
            index_directory(
                docs,
                catalog,
                _StubTextEmbedder(),
                vectors,
                project="VisionAlbum",
                keywords=keywords,
                clip_embedder=spy_clip,
                visual_store=visual_store,
            )
            self.assertEqual(len(spy_clip.calls), 3)
            self.assertEqual(visual_store.count(), 2)
            self.assertEqual(visual_store.find_duplicates(), {})

            blue_id = next(r["id"] for r in catalog.files(dir_id) if r["relative_path"] == "c_blue.webp")
            updated_rec, _ = visual_store.get(blue_id)
            self.assertEqual((updated_rec.width, updated_rec.height), (400, 260))
            self.assertEqual(updated_rec.sha256, sha256(new_blue).hexdigest())

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached clip-ViT-B-32 and MiniLM weights")
    def test_real_clip_indexing_and_retrieval_with_api_index_endpoint(self):
        from fastapi.testclient import TestClient
        from backend.app.main import create_app

        docs = self.root / "album"
        docs.mkdir()
        red_bytes = _make_visual_bytes("red_circle", "PNG", size=(224, 224))
        (docs / "circle.png").write_bytes(red_bytes)
        (docs / "circle_dup.png").write_bytes(red_bytes)
        (docs / "square.jpg").write_bytes(_make_visual_bytes("blue_square", "JPEG", size=(320, 240)))

        data_dir = self.root / "app_data"
        with TestClient(create_app(data_dir)) as client:
            resp = client.post("/projects/index", json={"path": str(docs), "project": "AlbumQA"})
            self.assertEqual(resp.status_code, 200, resp.text)
            project_id = resp.json()["directory_id"]
            self.assertEqual(resp.json()["indexed_files"], 3)

        with closing(VisualImageStore(data_dir / "chroma")) as vs:
            self.assertEqual(vs.count(), 3)
            self.assertEqual(len(vs.find_duplicates()), 1)
            qvec = ClipEmbedder(local_files_only=True).embed_query("a bright red circle on white background")
            hits = vs.search(qvec, limit=5, where={"project_id": project_id}, deduplicate=True)
            self.assertEqual(len(hits), 2)
            self.assertIn("circle", hits[0].record.relative_path)
            self.assertEqual((hits[0].record.width, hits[0].record.height), (224, 224))
            self.assertEqual(hits[0].record.project, "AlbumQA")
