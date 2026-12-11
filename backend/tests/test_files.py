import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.app.embeddings import EmbeddedChunk
from backend.app.files import UnsafeFilePathError, resolve_catalog_path, validate_file_id
from backend.app.indexing import index_directory
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore


def _vec(primary: int = 0) -> list[float]:
    vector = [0.0] * 384
    vector[primary] = 1.0
    return vector


class FileNavigationTest(TestCase):
    def test_path_and_id_validation_blocks_traversal_and_exclusions(self):
        for bad_id in ("", "   ", "../x", "a/b", "a\\b", "id\x00"):
            with self.subTest(bad_id=bad_id), self.assertRaises(ValueError):
                validate_file_id(bad_id)

        root = Path(__file__).resolve().parent
        for bad_rel in ("../secret.txt", "sub/../../secret.txt", ".git/config", "node_modules/pkg/a.js", "secrets.json"):
            with self.subTest(bad_rel=bad_rel), self.assertRaises(UnsafeFilePathError):
                resolve_catalog_path(str(root), bad_rel)
        with self.assertRaises(UnsafeFilePathError):
            resolve_catalog_path(str(root), str(root / "inside.txt"))

        safe = resolve_catalog_path(str(root), "sub/file.py")
        self.assertEqual(safe, root / "sub" / "file.py")

    def test_file_metadata_and_contextual_preview_endpoints(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            proj = base / "Repo"
            (proj / "src").mkdir(parents=True)
            lines = [f"line {i:02d}: filler content for navigation preview\n" for i in range(1, 41)]
            lines[24] = "line 25: def verify_navigation_target(): return 'found'\n"
            file_path = proj / "src" / "app.py"
            file_path.write_bytes("".join(lines).encode("utf-8"))
            (proj / "empty.txt").touch()
            outside = base / "outside_secret.txt"
            outside.write_text("TOP SECRET OUTSIDE PROJECT", encoding="utf-8")

            catalog = MetadataStore(data / "catalog.sqlite3")
            embedder = Mock()
            embedder.embed_chunks.side_effect = lambda chunks: [EmbeddedChunk(c, _vec()) for c in chunks]
            with closing(TextChunkStore(data / "chroma")) as vectors:
                dir_id = index_directory(proj, catalog, embedder, vectors, project="Repo")

            rows = {Path(r["relative_path"]): r for r in catalog.files(dir_id)}
            app_id = rows[Path("src/app.py")]["id"]
            empty_id = rows[Path("empty.txt")]["id"]

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec()
                with TestClient(create_app(data, enable_watcher=False)) as client:
                    # Metadata endpoint returns validated path, URI, and project info.
                    meta_resp = client.get(f"/files/{app_id}")
                    self.assertEqual(meta_resp.status_code, 200)
                    meta = meta_resp.json()
                    self.assertEqual(meta["path"], str(file_path))
                    self.assertEqual(meta["file_uri"], file_path.as_uri())
                    self.assertEqual((meta["project"], meta["exists_on_disk"]), ("Repo", True))

                    # Empty, missing, and malformed IDs cannot be accessed.
                    self.assertEqual(client.get(f"/files/{empty_id}").status_code, 404)
                    self.assertEqual(client.get("/files/does-not-exist").status_code, 404)
                    self.assertEqual(client.get("/files/..").status_code, 404)
                    self.assertEqual(client.get("/files/%20%20/preview").status_code, 422)

                    # Preview by chunk_number returns line numbers and offsets.
                    chunk_preview = client.get(
                        f"/files/{app_id}/preview",
                        params={"chunk_number": 2, "max_chars": 400, "context_chars": 150},
                    )
                    self.assertEqual(chunk_preview.status_code, 200)
                    cp = chunk_preview.json()
                    self.assertEqual(cp["chunk_number"], 2)
                    self.assertGreater(cp["start_line"], 1)
                    self.assertEqual(cp["content"], "".join(lines)[cp["start_char"]:cp["end_char"]])
                    self.assertFalse(cp["stale"])

                    # Preview by query centers on line 25 and highlights the term.
                    query_preview = client.get(
                        f"/files/{app_id}/preview",
                        params={"query": "verify_navigation_target", "max_chars": 300, "context_chars": 100},
                    ).json()
                    self.assertEqual(query_preview["target_line"], 25)
                    self.assertIn("verify_navigation_target", query_preview["content"])
                    self.assertIn("<mark>verify_navigation_target</mark>", query_preview["highlighted_content"])

                    # Invalid preview bounds return 422; out-of-range chunk returns 404.
                    self.assertEqual(
                        client.get(f"/files/{app_id}/preview", params={"start_char": 50, "end_char": 10}).status_code,
                        422,
                    )
                    self.assertEqual(
                        client.get(f"/files/{app_id}/preview", params={"chunk_number": 99}).status_code,
                        404,
                    )

                    # Modifying the file on disk marks the preview stale without crashing.
                    file_path.write_text("line 01: modified content\n", encoding="utf-8")
                    stale_preview = client.get(f"/files/{app_id}/preview").json()
                    self.assertTrue(stale_preview["stale"])

                    # Replacing with a symlink/reparse redirect is blocked.
                    with patch("backend.app.filesystem._redirect", return_value=True):
                        self.assertEqual(client.get(f"/files/{app_id}/preview").status_code, 422)

                    # Tampered relative_path in SQLite cannot read outside project root.
                    with closing(catalog._connect()) as db, db:
                        db.execute("UPDATE files SET relative_path=? WHERE id=?", ("../../outside_secret.txt", app_id))
                    self.assertEqual(client.get(f"/files/{app_id}/preview").status_code, 422)
                    self.assertEqual(client.get(f"/files/{app_id}").status_code, 422)
