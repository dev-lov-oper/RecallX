from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from backend.app.clip_embeddings import (
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL_ID,
    CLIP_MODEL_REVISION,
    ClipEmbedder,
    EmbeddedImage,
    cosine_similarity,
    rank_visual_matches,
    validate_clip_vector,
)
from backend.app.scanner import ScannedFile


def _basis_vec(index: int) -> list[float]:
    vec = [0.0] * CLIP_EMBEDDING_DIM
    vec[index] = 1.0
    return vec


def _make_scene_image(kind: str, fmt: str = "PNG") -> bytes:
    image = Image.new("RGB", (224, 224), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    if kind == "red_circle":
        draw.ellipse((42, 42, 182, 182), fill=(220, 20, 20))
    elif kind == "blue_square":
        image = Image.new("RGB", (224, 224), color=(15, 35, 95))
        draw = ImageDraw.Draw(image)
        draw.rectangle((48, 48, 176, 176), fill=(30, 144, 255))
    elif kind == "green_triangle":
        draw.polygon([(112, 32), (32, 192), (192, 192)], fill=(25, 160, 45))
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def _scanned_image(path: Path) -> ScannedFile:
    return ScannedFile(
        path=path,
        relative_path=Path(path.name),
        kind="image",
        extension=path.suffix.casefold(),
        size_bytes=path.stat().st_size,
        modified_ns=path.stat().st_mtime_ns,
    )


class ClipEmbeddingTest(TestCase):
    @patch("backend.app.clip_embeddings.SentenceTransformer")
    def test_batch_encoding_shared_space_and_validation(self, constructor):
        def fake_encode(inputs, **kwargs):
            rows = []
            for idx, item in enumerate(inputs):
                if isinstance(item, Image.Image):
                    pixel = item.getpixel((112, 112))[0]
                    rows.append(_basis_vec(pixel % CLIP_EMBEDDING_DIM))
                else:
                    rows.append(_basis_vec(10 if "cat" in item else 20 + idx))
            return np.array(rows)

        constructor.return_value.encode.side_effect = fake_encode
        embedder = ClipEmbedder(batch_size=2, local_files_only=True)

        constructor.assert_called_once_with(
            CLIP_MODEL_ID,
            revision=CLIP_MODEL_REVISION,
            device="cpu",
            local_files_only=True,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p1, p2, p3 = root / "red.png", root / "blue.jpg", root / "green.webp"
            p1.write_bytes(_make_scene_image("red_circle", "PNG"))
            p2.write_bytes(_make_scene_image("blue_square", "JPEG"))
            p3.write_bytes(_make_scene_image("green_triangle", "WEBP"))
            files = [_scanned_image(p1), _scanned_image(p2), _scanned_image(p3)]

            embedded = list(embedder.embed_images(iter(files)))
            self.assertEqual([item.file for item in embedded], files)
            self.assertEqual(len(embedded[0].vector), CLIP_EMBEDDING_DIM)

            single = embedder.encode_image(p1)
            self.assertEqual(single, embedded[0].vector)

            query_vec = embedder.embed_query("cat photo")
            self.assertEqual(len(query_vec), CLIP_EMBEDDING_DIM)

        call_args = [call.args[0] for call in constructor.return_value.encode.call_args_list]
        self.assertEqual([len(batch) for batch in call_args], [2, 1, 1, 1])
        for call in constructor.return_value.encode.call_args_list:
            self.assertTrue(call.kwargs["normalize_embeddings"])

    @patch("backend.app.clip_embeddings.SentenceTransformer")
    def test_invalid_inputs_corrupt_images_and_dimension_guards(self, constructor):
        for bad_batch in (0, -1, True, 1.5):
            with self.subTest(bad_batch=bad_batch), self.assertRaises(ValueError):
                ClipEmbedder(bad_batch)
        constructor.assert_not_called()

        embedder = ClipEmbedder()
        for bad_query in ("", "   ", None):
            with self.subTest(bad_query=bad_query), self.assertRaises(ValueError):
                embedder.embed_query(bad_query)
        for bad_image in (b"", b"not an image"):
            with self.subTest(bad_image=bad_image), self.assertRaises(ValueError):
                embedder.encode_image(bad_image)
        constructor.return_value.encode.assert_not_called()

        with self.assertRaises(ValueError):
            validate_clip_vector([0.1] * 384)
        with self.assertRaises(ValueError):
            validate_clip_vector([0.0] * CLIP_EMBEDDING_DIM)
        with self.assertRaises(ValueError):
            validate_clip_vector([float("nan")] + [0.1] * (CLIP_EMBEDDING_DIM - 1))

        constructor.return_value.encode.return_value = np.array([[0.1] * 384])
        with self.assertRaises(ValueError):
            embedder.embed_query("wrong dimension")

    @patch("backend.app.clip_embeddings.SentenceTransformer")
    def test_similarity_retrieval_ranks_matching_vector_highest(self, constructor):
        v_red = _basis_vec(1)
        v_blue = _basis_vec(2)
        constructor.return_value.encode.return_value = np.array([v_blue])
        embedder = ClipEmbedder()

        f_red = ScannedFile(Path("/tmp/red.png"), Path("red.png"), "image", ".png", 10, 1)
        f_blue = ScannedFile(Path("/tmp/blue.webp"), Path("blue.webp"), "image", ".webp", 10, 1)
        matches = rank_visual_matches(
            "deep blue ocean square",
            [EmbeddedImage(f_red, v_red), EmbeddedImage(f_blue, v_blue)],
            embedder,
            limit=2,
        )
        self.assertEqual([m.file.relative_path.name for m in matches], ["blue.webp", "red.png"])
        self.assertAlmostEqual(matches[0].score, 1.0)
        self.assertAlmostEqual(matches[1].score, 0.0)
        self.assertAlmostEqual(cosine_similarity(v_blue, v_blue), 1.0)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached clip-ViT-B-32 weights")
    def test_cached_clip_shared_embedding_space_and_similarity_retrieval(self):
        embedder = ClipEmbedder(batch_size=2, local_files_only=True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            red_path = root / "red_circle.png"
            blue_path = root / "blue_square.jpg"
            green_path = root / "green_triangle.webp"
            red_path.write_bytes(_make_scene_image("red_circle", "PNG"))
            blue_path.write_bytes(_make_scene_image("blue_square", "JPEG"))
            green_path.write_bytes(_make_scene_image("green_triangle", "WEBP"))

            embedded = list(
                embedder.embed_images(
                    [_scanned_image(red_path), _scanned_image(blue_path), _scanned_image(green_path)]
                )
            )
            vectors = np.array([item.vector for item in embedded])
            self.assertEqual(vectors.shape, (3, CLIP_EMBEDDING_DIM))
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

            for query_text, expected_name in (
                ("a red circle on a white background", "red_circle.png"),
                ("a blue square", "blue_square.jpg"),
                ("a green triangle", "green_triangle.webp"),
            ):
                with self.subTest(query_text=query_text):
                    qvec = embedder.embed_query(query_text)
                    self.assertEqual(len(qvec), CLIP_EMBEDDING_DIM)
                    self.assertAlmostEqual(float(np.linalg.norm(qvec)), 1.0, places=4)
                    ranked = rank_visual_matches(query_text, embedded, embedder)
                    self.assertEqual(ranked[0].file.relative_path.name, expected_name)
                    self.assertGreater(ranked[0].score, ranked[1].score)
