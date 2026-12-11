import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.embeddings import EmbeddedChunk
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore
from backend.app.watcher import DirectoryWatcherService


class SpyTextEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_chunks(self, chunks):
        chunk_list = list(chunks)
        self.calls.append([c.text for c in chunk_list])
        return [EmbeddedChunk(c, [float(len(c.text))] + [0.1] * 383) for c in chunk_list]


class WatcherTest(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = base / "watched"
        self.root.mkdir()
        self.database = base / "state" / "catalog.sqlite3"
        self.catalog = MetadataStore(self.database)
        self.keywords = KeywordChunkStore(self.database)
        self.vectors = TextChunkStore(base / "state" / "chroma")
        self.addCleanup(self.vectors.close)
        self.embedder = SpyTextEmbedder()

    def _new_watcher(self, *, debounce_seconds: float = 0.08, reconcile_on_start: bool = True):
        watcher = DirectoryWatcherService(
            self.catalog,
            lambda: self.embedder,
            self.vectors,
            keywords=self.keywords,
            debounce_seconds=debounce_seconds,
            reconcile_on_start=reconcile_on_start,
        )
        self.addCleanup(watcher.stop)
        return watcher

    def _wait_for(self, watcher, predicate, timeout: float = 8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            watcher.wait_for_idle(timeout=0.2)
            if predicate():
                return
            time.sleep(0.05)
        watcher.wait_for_idle(timeout=0.5)
        self.assertTrue(predicate())

    def test_watchdog_detects_create_modify_rename_and_delete(self):
        seed = self.root / "seed.md"
        seed.write_text("initial seed file", encoding="utf-8")
        directory_id = index_directory(self.root, self.catalog, self.embedder, self.vectors, keywords=self.keywords)

        watcher = self._new_watcher(debounce_seconds=0.08, reconcile_on_start=False)
        watcher.start()
        self.assertTrue(watcher.status()["running"])
        time.sleep(0.1)

        # Create
        alpha = self.root / "alpha.md"
        alpha.write_text("alpha creation payload", encoding="utf-8")
        self._wait_for(watcher, lambda: [h.relative_path for h in self.keywords.search("creation")] == ["alpha.md"])
        alpha_row = self.catalog.get_file_by_path(directory_id, Path("alpha.md"))
        self.assertIsNotNone(alpha_row)
        self.assertEqual(alpha_row["status"], "indexed")
        self.assertIsNotNone(self.vectors.get(alpha_row["id"], 1))

        # Modify
        alpha.write_text("alpha updated content", encoding="utf-8")
        self._wait_for(watcher, lambda: [h.relative_path for h in self.keywords.search("updated")] == ["alpha.md"])
        self.assertEqual(self.keywords.search("creation"), [])

        # Rename
        beta = self.root / "beta.md"
        alpha.rename(beta)
        self._wait_for(
            watcher,
            lambda: (
                (row := self.catalog.get_file_by_path(directory_id, Path("alpha.md"))) is not None
                and row["status"] == "removed"
                and [h.relative_path for h in self.keywords.search("updated")] == ["beta.md"]
            ),
        )
        alpha_after = self.catalog.get_file_by_path(directory_id, Path("alpha.md"))
        beta_row = self.catalog.get_file_by_path(directory_id, Path("beta.md"))
        self.assertIsNone(self.vectors.get(alpha_after["id"], 1))
        self.assertIsNotNone(beta_row)
        self.assertEqual(beta_row["status"], "indexed")

        # Delete
        beta.unlink()
        self._wait_for(
            watcher,
            lambda: (
                (row := self.catalog.get_file_by_path(directory_id, Path("beta.md"))) is not None
                and row["status"] == "removed"
            ),
        )
        beta_after = self.catalog.get_file_by_path(directory_id, Path("beta.md"))
        self.assertIsNone(self.vectors.get(beta_after["id"], 1))
        self.assertEqual(self.keywords.search("updated"), [])

    def test_debouncing_and_deduplication_avoid_repeated_processing(self):
        seed = self.root / "seed.md"
        seed.write_text("seed", encoding="utf-8")
        index_directory(self.root, self.catalog, self.embedder, self.vectors, keywords=self.keywords)
        initial_calls = len(self.embedder.calls)

        watcher = self._new_watcher(debounce_seconds=0.2, reconcile_on_start=False)
        watcher.start()

        burst = self.root / "burst.md"
        for i in range(6):
            burst.write_text(f"burst version {i}", encoding="utf-8")
            time.sleep(0.015)

        self.assertTrue(watcher.wait_for_idle(timeout=8.0))
        self.assertEqual(len(self.embedder.calls), initial_calls + 1)
        self.assertEqual(self.embedder.calls[-1], ["burst version 5"])

        # Spurious duplicate event for unchanged file should not re-embed
        watcher._enqueue_debounced_file(self.root, burst)
        self.assertTrue(watcher.wait_for_idle(timeout=8.0))
        self.assertEqual(len(self.embedder.calls), initial_calls + 1)

    def test_error_handling_does_not_crash_watcher(self):
        seed = self.root / "seed.md"
        seed.write_text("seed", encoding="utf-8")
        directory_id = index_directory(self.root, self.catalog, self.embedder, self.vectors, keywords=self.keywords)

        watcher = self._new_watcher(debounce_seconds=0.05, reconcile_on_start=False)
        watcher.start()
        time.sleep(0.1)

        from backend.app.extractors import extract_bytes as real_extract_bytes

        def flaky_extract(file, data):
            if file.path.name == "bad.md":
                raise RuntimeError("Simulated extractor failure")
            return real_extract_bytes(file, data)

        with patch("backend.app.indexing.extract_bytes", side_effect=flaky_extract):
            (self.root / "bad.md").write_text("bad payload", encoding="utf-8")
            self._wait_for(
                watcher,
                lambda: (row := self.catalog.get_file_by_path(directory_id, Path("bad.md"))) is not None
                and row["status"] == "error",
            )
            self.assertGreaterEqual(watcher.status()["errors"], 1)

            # Subsequent valid file still processes cleanly
            (self.root / "good.md").write_text("good payload", encoding="utf-8")
            self._wait_for(
                watcher,
                lambda: (row := self.catalog.get_file_by_path(directory_id, Path("good.md"))) is not None
                and row["status"] == "indexed",
            )

    def test_restart_recovery_reconciles_missed_changes_and_interrupted_runs(self):
        keep = self.root / "keep.md"
        stale = self.root / "stale.md"
        keep.write_text("keep original", encoding="utf-8")
        stale.write_text("stale original", encoding="utf-8")
        directory_id = index_directory(self.root, self.catalog, self.embedder, self.vectors, keywords=self.keywords)

        # Simulate offline changes + interrupted indexing state before restart
        stale.unlink()
        keep.write_text("keep modified offline", encoding="utf-8")
        offline_new = self.root / "offline_new.md"
        offline_new.write_text("created while closed", encoding="utf-8")
        with self.catalog.write() as db:
            db.execute("UPDATE directories SET status='indexing' WHERE id=?", (directory_id,))
            db.execute("UPDATE files SET status='pending' WHERE directory_id=?", (directory_id,))

        restarted = self._new_watcher(debounce_seconds=0.05, reconcile_on_start=True)
        restarted.start()
        self.assertTrue(restarted.wait_for_idle(timeout=10.0))

        dir_row = self.catalog.get_directory(self.root)
        self.assertEqual(dir_row["status"], "indexed")
        stale_row = self.catalog.get_file_by_path(directory_id, Path("stale.md"))
        self.assertEqual(stale_row["status"], "removed")
        self.assertIsNone(self.vectors.get(stale_row["id"], 1))
        self.assertEqual([h.relative_path for h in self.keywords.search("modified offline")], ["keep.md"])
        self.assertEqual([h.relative_path for h in self.keywords.search("closed")], ["offline_new.md"])

    def test_fastapi_lifespan_and_watcher_status_endpoint(self):
        data_dir = Path(self.enterContext(TemporaryDirectory())).resolve()
        with TestClient(create_app(data_dir=data_dir)) as client:
            response = client.get("/watcher/status")
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertTrue(payload["running"])
            self.assertEqual(payload["watched_directories"], [])
