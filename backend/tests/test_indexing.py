import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from backend.app.indexing import index_directory
from backend.app.metadata import MetadataStore


class IndexingTest(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = base / "selected"
        self.root.mkdir()
        self.file = self.root / "notes.md"
        self.file.write_bytes(b"first")
        self.database = base / "state" / "catalog.sqlite3"
        self.catalog = MetadataStore(self.database)
        self.embedder = Mock()
        self.embedder.embed_chunks.side_effect = iter
        self.vectors = Mock()
        self.vectors.upsert.side_effect = list

    def scan(self):
        return index_directory(self.root, self.catalog, self.embedder, self.vectors)

    def test_restart_hash_change_removal_and_reappearance(self):
        directory_id = self.scan()
        old, = self.catalog.files(directory_id)
        self.assertEqual(old["sha256"], sha256(b"first").hexdigest())
        self.assertEqual(old["modified_ns"], self.file.stat().st_mtime_ns)
        self.catalog = MetadataStore(self.database)
        self.assertEqual(self.scan(), directory_id)
        self.vectors.upsert.assert_called_once()
        self.file.write_bytes(b"other")
        os.utime(self.file, ns=(old["modified_ns"], old["modified_ns"]))
        self.scan()
        changed, = self.catalog.files(directory_id)
        self.assertEqual(changed["id"], old["id"])
        self.assertEqual(changed["sha256"], sha256(b"other").hexdigest())
        self.assertEqual(self.vectors.upsert.call_count, 2)
        self.file.unlink()
        self.scan()
        self.assertEqual(self.catalog.files(directory_id)[0]["status"], "removed")
        self.vectors.delete_file.assert_called_with(old["id"])
        self.file.touch()
        self.scan()
        restored, = self.catalog.files(directory_id)
        self.assertEqual((restored["id"], restored["status"]), (old["id"], "empty"))

    def test_vector_failure_and_retry(self):
        self.vectors.upsert.side_effect = RuntimeError("vector write failed")
        directory_id = self.scan()
        row, = self.catalog.files(directory_id)
        self.assertEqual(row["status"], "error")
        self.assertIn("vector write failed", row["error"])
        self.assertEqual(self.catalog.directories()[0]["status"], "error")
        self.vectors.upsert.side_effect = list
        self.scan()
        row, = self.catalog.files(directory_id)
        self.assertEqual((row["status"], row["error"]), ("indexed", None))
        self.assertEqual(self.catalog.directories()[0]["status"], "indexed")

    def test_incomplete_scan_preserves_files_and_read_failure_is_recorded(self):
        directory_id = self.scan()
        with patch("backend.app.indexing.scan_directory", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                self.scan()
        self.assertEqual(self.catalog.files(directory_id)[0]["status"], "indexed")
        self.assertIn("denied", self.catalog.directories()[0]["error"])
        with patch("backend.app.indexing.read_regular_file", side_effect=PermissionError("locked")):
            self.scan()
        row, = self.catalog.files(directory_id)
        self.assertEqual(row["status"], "error")
        self.assertIn("locked", row["error"])

    def test_concurrent_rescan_supersedes_earlier_writer(self):
        old = self.catalog.start(self.root)
        self.scan()
        with self.assertRaisesRegex(RuntimeError, "superseded"):
            self.catalog.finish(old, "stale failure")
        self.assertEqual(self.catalog.directories()[0]["status"], "indexed")

    def test_progress_on_extractor_failure_and_continuation(self):
        from backend.app.extractors import extract_bytes

        def extract(file, data):
            if file.path == self.file:
                raise ValueError("invalid document")
            return extract_bytes(file, data)

        events = []
        (self.root / "second.txt").write_text("still index this")
        with patch("backend.app.indexing.extract_bytes", side_effect=extract):
            directory_id = index_directory(self.root, self.catalog, self.embedder, self.vectors,
                                           on_progress=events.append)
        self.assertEqual(events[0].stage, "scanning")
        outcomes = [event for event in events if event.outcome]
        self.assertEqual([(e.completed, e.total, e.outcome) for e in outcomes],
                         [(1, 2, "error"), (2, 2, "indexed")])
        self.assertEqual(outcomes[0].path, self.file.relative_to(self.root))
        self.assertIn("invalid document", outcomes[0].error)
        self.assertEqual((events[-1].stage, events[-1].errors), ("completed_with_errors", 1))
        self.assertEqual([r["status"] for r in self.catalog.files(directory_id)], ["error", "indexed"])

    def test_interrupted_vector_write_replays_after_restart(self):
        self.vectors.upsert.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.scan()
        self.catalog = MetadataStore(self.database)
        directory, = self.catalog.directories()
        row, = self.catalog.files(directory["id"])
        self.assertEqual(row["status"], "pending")
        self.vectors.upsert.side_effect = list
        self.scan()
        self.assertEqual(self.catalog.get_file(row["id"])["status"], "indexed")

    def test_project_naming_migration_and_reindexing(self):
        # Simulate an older SQLite database lacking the project column.
        legacy_db = self.root.parent / "state" / "legacy.sqlite3"
        legacy = MetadataStore(legacy_db)
        with legacy.write() as db:
            db.execute("ALTER TABLE directories DROP COLUMN project")
        migrated = MetadataStore(legacy_db)
        directory_id = index_directory(self.root, migrated, self.embedder, self.vectors, project="WorkNotes")
        summary, = migrated.project_summaries(directory_id)
        self.assertEqual((summary["project"], summary["indexed_files"]), ("WorkNotes", 1))
        # Re-indexing without an explicit project preserves the assigned project name.
        index_directory(self.root, migrated, self.embedder, self.vectors)
        self.assertEqual(migrated.project_summaries(directory_id)[0]["project"], "WorkNotes")
        with self.assertRaises(ValueError):
            index_directory(self.root, migrated, self.embedder, self.vectors, project="bad/name")

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_catalog_ids_match_real_chroma_records(self):
        from backend.app.embeddings import TextEmbedder
        from backend.app.vector_store import TextChunkStore

        self.embedder = TextEmbedder(local_files_only=True)
        self.vectors = TextChunkStore(self.database.parent / "chroma")
        self.addCleanup(self.vectors.close)
        row, = self.catalog.files(self.scan())
        self.assertEqual(self.catalog.get_file(row["id"])["root_path"], str(self.root))
        self.assertEqual(self.vectors.get(row["id"], 1).chunk.text, "first")
        self.file.unlink()
        self.scan()
        self.assertIsNone(self.vectors.get(row["id"], 1))
        self.assertEqual(self.catalog.get_file(row["id"])["status"], "removed")

    def test_indexing_syncs_and_removes_fts5_keyword_entries(self):
        from backend.app.keyword_store import KeywordChunkStore

        keywords = KeywordChunkStore(self.database)
        self.file.write_text("def calculate_checksum(): return 'sha256'\n", encoding="utf-8")
        directory_id = self.scan()
        row, = self.catalog.files(directory_id)
        hits = keywords.search("calculate_checksum")
        self.assertEqual([h.file_id for h in hits], [row["id"]])
        self.assertEqual(keywords.search("notes.md")[0].file_id, row["id"])

        self.file.write_text("def updated_signature(): return True\n", encoding="utf-8")
        self.scan()
        self.assertEqual(keywords.search("calculate_checksum"), [])
        self.assertEqual([h.file_id for h in keywords.search("updated_signature")], [row["id"]])

        self.file.unlink()
        self.scan()
        self.assertEqual(keywords.search("updated_signature"), [])

    def test_unchanged_pre_fts_file_is_backfilled_without_reembedding(self):
        from backend.app.keyword_store import KeywordChunkStore

        self.file.write_text("def legacy_symbol(): return 1\n", encoding="utf-8")
        directory_id = self.scan()
        row, = self.catalog.files(directory_id)
        keywords = KeywordChunkStore(self.database)
        keywords.delete_file(row["id"])
        self.assertEqual(keywords.search("legacy_symbol"), [])

        self.vectors.upsert.reset_mock()
        self.embedder.embed_chunks.reset_mock()
        self.scan()
        self.vectors.upsert.assert_not_called()
        self.embedder.embed_chunks.assert_not_called()
        self.assertEqual([h.file_id for h in keywords.search("legacy_symbol")], [row["id"]])
