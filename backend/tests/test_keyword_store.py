from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from backend.app.chunking import TextChunk
from backend.app.keyword_store import KeywordChunkStore, build_fts_query
from backend.app.metadata import MetadataStore
from backend.app.scanner import ScannedFile


class KeywordStoreTest(TestCase):
    def test_build_fts_query_handles_identifiers_filenames_and_operators(self):
        self.assertEqual(build_fts_query("verify_work_token"), '"verify_work_token"')
        self.assertEqual(build_fts_query("search.py"), '"search py"')
        self.assertEqual(build_fts_query("backend/app/auth.py"), '"backend app auth py"')
        self.assertEqual(build_fts_query("utf-8"), '"utf 8"')
        self.assertEqual(build_fts_query("def verify_work_token():"), '"def" AND "verify_work_token"')
        self.assertEqual(build_fts_query("verify*"), '"verify"*')
        self.assertEqual(build_fts_query("if not"), '"if" AND "not"')
        self.assertEqual(build_fts_query("foo OR bar"), '"foo" OR "bar"')
        self.assertEqual(build_fts_query("StripeSignature"), '("StripeSignature" OR "Stripe Signature")')
        self.assertIsNone(build_fts_query("--- ???"))

    def test_exact_identifier_filename_technical_term_and_filters(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            db_path = base / "catalog.sqlite3"
            catalog = MetadataStore(db_path)
            keywords = KeywordChunkStore(db_path)
            proj = base / "Repo"
            run = catalog.start(proj, project="Repo")

            files_spec = [
                ("auth", Path("routes/auth.py"), "source", ".py", 100,
                 "def verify_work_token(user_id):\n    return encode_utf8('utf-8')\n"),
                ("prose", Path("docs/notes.md"), "text", ".md", 200,
                 "Please verify your work token before accessing auth.\n"),
                ("config", Path("settings/http2.txt"), "text", ".txt", 300,
                 "Enable HTTP/2 and sha256 verification.\n"),
            ]
            ids: dict[str, str] = {}
            for key, rel, kind, ext, mtime, text in files_spec:
                scanned = ScannedFile(proj / rel, rel, kind, ext, len(text), mtime)
                file_id, _ = catalog.observe(run, scanned, f"hash-{key}")
                with catalog.write(run) as db:
                    db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
                    keywords.replace_file(
                        file_id,
                        scanned,
                        [TextChunk(file_id, scanned, 1, 0, len(text), text, "utf-8", "ok")],
                        db=db,
                    )
                ids[key] = file_id
            catalog.finish(run)

            # Exact snake_case identifier matches only auth.py, not prose containing separate words.
            ident_hits = keywords.search("verify_work_token")
            self.assertEqual([h.file_id for h in ident_hits], [ids["auth"]])

            # Filename and relative path searches match via FTS5 filename/path columns.
            self.assertEqual([h.file_id for h in keywords.search("auth.py")], [ids["auth"]])
            self.assertEqual([h.file_id for h in keywords.search("docs/notes.md")], [ids["prose"]])

            # Technical terms with punctuation.
            self.assertEqual([h.file_id for h in keywords.search("utf-8")], [ids["auth"]])
            self.assertEqual([h.file_id for h in keywords.search("HTTP/2")], [ids["config"]])

            # Filename column weight prioritizes auth.py over prose mentioning 'auth'.
            ranked_auth = keywords.search("auth")
            self.assertEqual(ranked_auth[0].file_id, ids["auth"])

            # Metadata filters work in SQLite FTS5 queries.
            self.assertEqual([h.file_id for h in keywords.search("verify*", categories=["text"])], [ids["prose"]])
            self.assertEqual([h.file_id for h in keywords.search("verify*", extensions=[".py"])], [ids["auth"]])
            self.assertEqual(
                [h.file_id for h in keywords.search("sha256", modified_after_ns=250)],
                [ids["config"]],
            )

            # Deletion cleans up FTS entries.
            keywords.delete_file(ids["config"])
            self.assertEqual(keywords.search("HTTP/2"), [])

    def test_camel_case_and_snake_case_subtoken_matching_and_legacy_migration(self):
        import sqlite3

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            db_path = base / "catalog.sqlite3"
            with closing(sqlite3.connect(db_path)) as conn, conn:
                conn.execute("CREATE VIRTUAL TABLE chunk_fts USING fts5(file_id UNINDEXED, content)")
            catalog = MetadataStore(db_path)
            keywords = KeywordChunkStore(db_path)
            proj = base / "Repo"
            run = catalog.start(proj, project="Repo")
            rel = Path("scripts/backup_index.sh")
            text = "def verifyStripeSignature():\n    return 'backup_index'\n"
            scanned = ScannedFile(proj / rel, rel, "source", ".sh", len(text), 50)
            file_id, _ = catalog.observe(run, scanned, "hash-sub")
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
                keywords.replace_file(
                    file_id,
                    scanned,
                    [TextChunk(file_id, scanned, 1, 0, len(text), text, "utf-8", "ok")],
                    db=db,
                )
            catalog.finish(run)

            self.assertEqual([h.file_id for h in keywords.search("StripeSignature")], [file_id])
            self.assertEqual([h.file_id for h in keywords.search("backup")], [file_id])
