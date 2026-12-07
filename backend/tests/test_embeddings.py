import os
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from backend.app.chunking import chunk_text
from backend.app.embeddings import MODEL_ID, MODEL_REVISION, TextEmbedder
from backend.app.extractors import ExtractionResult
from backend.app.scanner import ScannedFile


def sample_chunks(*texts):
    for number, text in enumerate(texts):
        path = Path(f"sample{number}.txt")
        file = ScannedFile(path, path, "text", ".txt", len(text.encode()), 0)
        yield from chunk_text(file, ExtractionResult("ok", text), file_id=number)


class EmbeddingTest(TestCase):
    @patch("backend.app.embeddings.SentenceTransformer")
    def test_batch_order_metadata_and_shared_encoder(self, constructor):
        encode = constructor.return_value.encode
        encode.side_effect = lambda texts, **kwargs: np.array([[len(s)] for s in texts])
        embedder = TextEmbedder(batch_size=2, local_files_only=True)
        chunks = list(sample_chunks("a", "bb", "ccc", "dddd", "eeeee"))
        results = list(embedder.embed_chunks(iter(chunks)))
        self.assertEqual([r.chunk for r in results], chunks)
        self.assertEqual([r.vector for r in results], [[1], [2], [3], [4], [5]])
        self.assertEqual(embedder.embed_query("ccc"), results[2].vector)
        constructor.assert_called_once_with(MODEL_ID, revision=MODEL_REVISION,
                                            device="cpu", local_files_only=True)
        self.assertEqual([c.args[0] for c in encode.call_args_list],
                         [["a", "bb"], ["ccc", "dddd"], ["eeeee"], ["ccc"]])
        for call in encode.call_args_list:
            self.assertTrue(call.kwargs["normalize_embeddings"])

    @patch("backend.app.embeddings.SentenceTransformer")
    def test_empty_inputs_and_invalid_batch_size(self, constructor):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TextEmbedder(value)
        constructor.assert_not_called()
        embedder = TextEmbedder()
        self.assertEqual(list(embedder.embed_chunks([])), [])
        with self.assertRaises(ValueError):
            embedder.embed_query("   ")
        constructor.return_value.encode.assert_not_called()

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_cached_model_semantic_ranking(self):
        embedder = TextEmbedder(batch_size=2, local_files_only=True)
        chunks = sample_chunks("How to reset a forgotten password.",
                               "Bake bread until the crust is golden.",
                               "Quarterly revenue and operating expenses.")
        results = list(embedder.embed_chunks(chunks))
        vectors = np.array([item.vector for item in results])
        self.assertEqual(vectors.shape, (3, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(embedder.embed_query(results[0].chunk.text),
                                   vectors[0], atol=1e-5)
        query = embedder.embed_query("I forgot my login credentials")
        self.assertEqual(int(np.argmax(vectors @ query)), 0)
