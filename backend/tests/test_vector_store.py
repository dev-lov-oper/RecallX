import multiprocessing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from backend.app.chunking import TextChunk
from backend.app.embeddings import EmbeddedChunk
from backend.app.scanner import ScannedFile
from backend.app.vector_store import TextChunkStore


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
