import multiprocessing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from backend.app.chunking import TextChunk
from backend.app.embeddings import EmbeddedChunk
from backend.app.scanner import ScannedFile
from backend.app.vector_store import IMAGE_OCR_COLLECTION, TEXT_COLLECTION, TextChunkStore


def _sample(file_id, number, text, dimension):
    path = Path("project") / "notes.md"
    file = ScannedFile(path.absolute(), Path(path.name), "text", ".md", 120,
                       1796670000123456789)
    chunk = TextChunk(file_id, file, number, 0, len(text), text, None, "partial")
    vector = [0.0] * 384
    vector[dimension] = 1.0
    return EmbeddedChunk(chunk, vector)


def _write_index(directory):
    store = TextChunkStore(directory)
    first = _sample(7, 1, "draft", 0)
    store.upsert([first, _sample(7, 2, "second", 1), _sample("7", 1, "other", 2)])
    revised = replace(first.chunk, text="final", encoding="utf-8")
    store.upsert([EmbeddedChunk(revised, first.vector)])
    store.close()


class VectorStoreTest(TestCase):
    def test_operations_across_process_restart(self):
        directory = self.enterContext(TemporaryDirectory())
        writer = multiprocessing.get_context("spawn").Process(target=_write_index, args=(directory,))
        writer.start()
        writer.join(180)
        if writer.is_alive():
            writer.terminate()
            writer.join()
            self.fail("Index writer timed out")
        self.assertEqual(writer.exitcode, 0)

        store = TextChunkStore(directory)
        self.addCleanup(store.close)
        expected = _sample(7, 1, "final", 0)
        expected = replace(expected, chunk=replace(expected.chunk, encoding="utf-8"))
        self.assertEqual(store.get(7, 1), expected)
        hits = store.search(expected.vector, limit=10)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0].chunk, expected.chunk)
        self.assertAlmostEqual(hits[0].distance, 0)
        store.delete(7, 1)
        self.assertIsNone(store.get(7, 1))
        self.assertIsNotNone(store.get(7, 2))
        store.delete_file(7)
        self.assertIsNone(store.get(7, 2))
        self.assertEqual(store.get("7", 1), _sample("7", 1, "other", 2))
        self.assertEqual([hit.chunk.file_id for hit in store.search(expected.vector, where={"file_id": "7"})],
                         ["7"])
        with self.assertRaises(ValueError):
            store.search(expected.vector, where={})
        store.delete_file("7")
        self.assertEqual(store.search(expected.vector), [])

    def test_dedicated_image_ocr_collection_routing_metadata_and_queries(self):
        directory = self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True))
        store = TextChunkStore(directory)
        self.addCleanup(store.close)
        self.assertEqual(store.text_collection.name, TEXT_COLLECTION)
        self.assertEqual(store.image_ocr_collection.name, IMAGE_OCR_COLLECTION)

        note = _sample("doc-1", 1, "deployment checklist", 0)
        img_path = Path("images/diagram.png").absolute()
        img_file = ScannedFile(img_path, Path("images/diagram.png"), "image", ".png", 2048, 1796670000123456789)
        ocr_chunk = TextChunk(
            "img-1",
            img_file,
            1,
            0,
            26,
            "Kubernetes Ingress Diagram",
            None,
            "ok",
            ocr_confidence=0.94,
            ocr_metadata={
                "format": "PNG",
                "width": 800,
                "height": 600,
                "line_count": 1,
                "image_path": str(img_path),
                "mean_confidence": 0.94,
                "min_confidence": 0.94,
                "max_confidence": 0.94,
            },
        )
        ocr_vec = [0.0] * 384
        ocr_vec[1] = 1.0
        store.upsert([note, EmbeddedChunk(ocr_chunk, ocr_vec)])

        self.assertEqual(store.text_count(), 1)
        self.assertEqual(store.image_ocr_count(), 1)
        self.assertEqual(store.count(), 2)

        raw = store.image_ocr_collection.get(include=["documents", "metadatas", "embeddings"])
        self.assertEqual(raw["documents"], ["Kubernetes Ingress Diagram"])
        self.assertEqual(raw["metadatas"][0]["image_path"], str(img_path))
        self.assertEqual(raw["metadatas"][0]["path"], str(img_path))
        self.assertEqual(raw["metadatas"][0]["ocr_confidence"], 0.94)
        self.assertEqual(len(raw["embeddings"][0]), 384)

        image_hits = store.search(ocr_vec, limit=5, where={"kind": "image"})
        self.assertEqual([h.chunk.file_id for h in image_hits], ["img-1"])
        self.assertEqual(image_hits[0].chunk.ocr_confidence, 0.94)
        self.assertEqual(image_hits[0].chunk.ocr_metadata["image_path"], str(img_path))

        ext_hits = store.search(ocr_vec, limit=5, where={"extension": ".png"})
        self.assertEqual([h.chunk.file_id for h in ext_hits], ["img-1"])

        text_only_hits = store.search(ocr_vec, limit=5, where={"kind": "text"})
        self.assertEqual([h.chunk.file_id for h in text_only_hits], ["doc-1"])

        unfiltered = store.search(ocr_vec, limit=5)
        self.assertEqual([h.chunk.file_id for h in unfiltered], ["img-1", "doc-1"])

        store.delete_file("img-1")
        self.assertEqual(store.image_ocr_count(), 0)
        self.assertEqual(store.text_count(), 1)
