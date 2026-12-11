from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.chunking import TextChunk
from backend.app.embeddings import EmbeddedChunk
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.main import create_app
from backend.app.metadata import MetadataStore, SupersededRun
from backend.app.recovery import check_and_repair_consistency, retry_operation
from backend.app.scanner import ScannedFile
from backend.app.vector_store import TextChunkStore
from backend.app.visual_store import VisualImageRecord, VisualImageStore
from backend.app.watcher import DirectoryWatcherService


class _SpyEmbedder:
    def embed_chunks(self, chunks):
        return [EmbeddedChunk(c, [0.1] * 384) for c in chunks]


class RecoveryTest(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base = base
        self.database = base / "state" / "catalog.sqlite3"
        self.catalog = MetadataStore(self.database)
        self.keywords = KeywordChunkStore(self.database)
        self.vectors = TextChunkStore(base / "state" / "chroma")
        self.addCleanup(self.vectors.close)
        self.visual_store = VisualImageStore(client=self.vectors._client)

    def test_retry_operation_retries_transient_errors_and_stops_on_permanent(self):
        attempts = 0

        def flaky_lock():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

        sleeps: list[float] = []
        self.assertEqual(retry_operation(flaky_lock, max_attempts=3, base_delay=0.01, sleep_fn=sleeps.append), "ok")
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [0.01, 0.02])

        perm_attempts = 0

        def permanent():
            nonlocal perm_attempts
            perm_attempts += 1
            raise SupersededRun("superseded")

        with self.assertRaises(SupersededRun):
            retry_operation(permanent, max_attempts=3, sleep_fn=sleeps.append)
        self.assertEqual(perm_attempts, 1)

    def test_consistency_check_prunes_orphans_across_chroma_and_fts_and_logs_recovery(self):
        root = self.base / "proj"
        root.mkdir()
        (root / "ok.md").write_text("healthy indexed document", encoding="utf-8")
        index_directory(root, self.catalog, _SpyEmbedder(), self.vectors, keywords=self.keywords)

        # Inject orphaned entries across text_chunks, image_ocr, image_visual, and chunk_fts
        orphan_text_file = ScannedFile(root / "ghost.md", Path("ghost.md"), "text", ".md", 10, 100)
        orphan_img_file = ScannedFile(root / "ghost.png", Path("ghost.png"), "image", ".png", 10, 100)
        self.vectors.upsert([
            EmbeddedChunk(TextChunk("orphan_txt", orphan_text_file, 1, 0, 5, "ghost", "utf-8", "ok"), [0.1] * 384),
            EmbeddedChunk(TextChunk("orphan_ocr", orphan_img_file, 1, 0, 5, "ghost", "utf-8", "ok"), [0.1] * 384),
        ])
        self.visual_store.upsert([(
            VisualImageRecord(
                file_id="orphan_vis",
                directory_id=1,
                project="proj",
                path=str(root / "ghost.png"),
                relative_path="ghost.png",
                extension=".png",
                image_format="PNG",
                width=8,
                height=8,
                size_bytes=10,
                modified_ns=100,
                sha256="deadbeef",
            ),
            [0.1] * 512,
        )])
        self.keywords.replace_file(
            "orphan_fts",
            orphan_text_file,
            [TextChunk("orphan_fts", orphan_text_file, 1, 0, 5, "ghost", "utf-8", "ok")],
        )

        pre = check_and_repair_consistency(
            self.catalog, self.vectors, keywords=self.keywords, visual_store=self.visual_store, repair=False
        )
        self.assertFalse(pre.consistent)
        self.assertEqual(pre.orphaned_vector_ids, 2)
        self.assertEqual(pre.orphaned_visual_ids, 1)
        self.assertEqual(pre.orphaned_fts_ids, 1)

        repaired = check_and_repair_consistency(
            self.catalog, self.vectors, keywords=self.keywords, visual_store=self.visual_store, repair=True
        )
        self.assertTrue(repaired.consistent)
        self.assertGreaterEqual(repaired.repaired_actions, 4)
        self.assertIsNone(self.vectors.get("orphan_txt", 1))
        self.assertIsNone(self.vectors.get("orphan_ocr", 1))
        self.assertIsNone(self.visual_store.get("orphan_vis"))
        self.assertEqual(self.keywords.search("ghost"), [])
        logs = self.catalog.recovery_logs(limit=5)
        self.assertTrue(any(row["event_type"] == "consistency_repair" for row in logs))

    def test_interrupted_indexing_corrupted_files_and_unavailable_directory_recovery(self):
        root = self.base / "mixed"
        root.mkdir()
        (root / "healthy.md").write_text("healthy markdown content", encoding="utf-8")
        (root / "corrupt.pdf").write_bytes(b"%PDF-1.4\ncorrupt-payload-not-real-pdf")
        (root / "corrupt.docx").write_bytes(b"not-a-zip-docx")

        dir_id = index_directory(root, self.catalog, _SpyEmbedder(), self.vectors, keywords=self.keywords)
        rows = {r["relative_path"]: r for r in self.catalog.files(dir_id)}
        self.assertEqual(rows["healthy.md"]["status"], "indexed")
        self.assertEqual(rows["corrupt.pdf"]["status"], "error")
        self.assertEqual(rows["corrupt.docx"]["status"], "error")
        self.assertIsNone(self.vectors.get(rows["corrupt.pdf"]["id"], 1))

        # Unavailable directory on startup is recorded gracefully without crashing
        missing_root = self.base / "unmounted_drive"
        missing_root.mkdir()
        (missing_root / "note.md").write_text("offline drive note", encoding="utf-8")
        missing_dir_id = index_directory(
            missing_root, self.catalog, _SpyEmbedder(), self.vectors, keywords=self.keywords
        )
        (missing_root / "note.md").unlink()
        missing_root.rmdir()

        # Simulate crash during indexing on `root`
        with self.catalog.write() as db:
            db.execute("UPDATE directories SET status='indexing' WHERE id=?", (dir_id,))
            db.execute("UPDATE files SET status='pending' WHERE id=?", (rows["healthy.md"]["id"],))

        watcher = DirectoryWatcherService(
            self.catalog,
            lambda: _SpyEmbedder(),
            self.vectors,
            keywords=self.keywords,
            visual_store=self.visual_store,
            debounce_seconds=0.05,
            reconcile_on_start=True,
        )
        self.addCleanup(watcher.stop)
        watcher.start()
        self.assertTrue(watcher.wait_for_idle(timeout=10.0))

        self.assertEqual(self.catalog.get_directory(root)["error"], "2 file(s) failed")
        self.assertEqual(self.catalog.get_file(rows["healthy.md"]["id"])["status"], "indexed")
        missing_row = next(r for r in self.catalog.directories() if r["id"] == missing_dir_id)
        self.assertEqual(missing_row["status"], "error")
        self.assertIn("unavailable", missing_row["error"].casefold())
        logs = self.catalog.recovery_logs(limit=10)
        event_types = {row["event_type"] for row in logs}
        self.assertIn("directory_unavailable", event_types)
        self.assertIn("interrupted_index_recovery", event_types)

    def test_model_loading_failure_handled_gracefully_without_crashing(self):
        root = self.base / "model_fail"
        root.mkdir()
        (root / "a.md").write_text("hello", encoding="utf-8")
        self.catalog.finish(self.catalog.start(root))

        def broken_embedder():
            raise OSError("Cached model weights missing")

        watcher = DirectoryWatcherService(
            self.catalog,
            broken_embedder,
            self.vectors,
            keywords=self.keywords,
            debounce_seconds=0.05,
            reconcile_on_start=True,
        )
        self.addCleanup(watcher.stop)
        watcher.start()
        self.assertTrue(watcher.wait_for_idle(timeout=5.0))
        status = watcher.status()
        self.assertTrue(status["running"])
        self.assertGreaterEqual(status["errors"], 1)
        logs = self.catalog.recovery_logs(limit=5)
        self.assertTrue(any(row["event_type"] == "model_load_error" for row in logs))

    def test_recovery_status_and_repair_api_endpoints(self):
        data_dir = self.base / "api_data"
        with TestClient(create_app(data_dir=data_dir, enable_watcher=False)) as client:
            status_resp = client.get("/recovery/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertTrue(status_resp.json()["consistent"])

            repair_resp = client.post("/recovery/repair")
            self.assertEqual(repair_resp.status_code, 200)
            self.assertTrue(repair_resp.json()["consistent"])
