import os
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


@skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
class PipelineTest(TestCase):
    def test_sample_directory_via_cli(self):
        from backend.index import main
        from backend.app.embeddings import TextEmbedder
        from backend.app.metadata import MetadataStore
        from backend.app.vector_store import TextChunkStore
        from backend.app.main import create_app
        from fastapi.testclient import TestClient

        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        root = base / "sample"
        data = base / "data"
        (root / "src").mkdir(parents=True)
        (root / "notes.md").write_text("Reset a forgotten login password via account recovery. " * 30)
        (root / "src" / "math.py").write_text("def square(number):\n    return number ** 2\n")
        (root / "empty.txt").touch()
        (root / ".hidden").mkdir()
        (root / ".hidden" / "private.txt").write_text("excluded")

        output = StringIO()
        with redirect_stdout(output):
            result = main([str(root), "--project", "SampleNotes", "--data-dir", str(data), "--offline"])
        self.assertEqual(result, 0)
        self.assertIn("[3/3] completed", output.getvalue())
        catalog = MetadataStore(data / "catalog.sqlite3")
        directory, = catalog.directories()
        self.assertEqual(directory["project"], "SampleNotes")
        files = {Path(row["relative_path"]): row for row in catalog.files(directory["id"])}
        self.assertEqual({path: row["status"] for path, row in files.items()},
                         {Path("notes.md"): "indexed", Path("src/math.py"): "indexed",
                          Path("empty.txt"): "empty"})
        with closing(TextChunkStore(data / "chroma")) as vectors:
            note_id = files[Path("notes.md")]["id"]
            self.assertIsNotNone(vectors.get(note_id, 2))
            query = TextEmbedder(local_files_only=True).embed_query("I forgot my password")
            hit, = vectors.search(query, limit=1)
            self.assertEqual(hit.chunk.file_id, note_id)
        with TestClient(create_app(data)) as client:
            response = client.post("/search", json={"query": "I forgot my login credentials", "limit": 3})
            self.assertEqual(response.status_code, 200)
            results = response.json()["results"]
            self.assertEqual(len(results), 3)
            self.assertEqual(results[0]["path"], str(root / "notes.md"))
            self.assertEqual(results[0]["file_id"], note_id)
            text = (root / "notes.md").read_text()
            first = results[0]
            self.assertEqual(first["snippet"], text[first["start_char"]:first["end_char"]][:320])
            self.assertIn("<mark>login</mark>", first["highlighted_snippet"])
            self.assertGreaterEqual(first["snippet_start_char"], first["start_char"])
            self.assertEqual(
                first["snippet"],
                text[first["snippet_start_char"]:first["snippet_end_char"]],
            )
            scores = [r["score"] for r in results]
            self.assertEqual(scores, sorted(scores, reverse=True))
            projects = client.get("/projects").json()["projects"]
            self.assertEqual(len(projects), 1)
            self.assertEqual(projects[0]["indexed_files"], 2)
            filtered = client.get(
                "/search",
                params={
                    "query": "square number",
                    "category": "source",
                    "extension": ".py",
                    "directory": "src",
                    "modified_after": "2020-01-01",
                    "limit": 1,
                },
            )
            self.assertEqual(filtered.status_code, 200)
            payload = filtered.json()
            self.assertFalse(payload["has_more"])
            self.assertEqual(Path(payload["results"][0]["relative_path"]), Path("src/math.py"))
            grouped = client.post("/search/files", json={"query": "I forgot my login credentials", "limit": 5})
            self.assertEqual(grouped.status_code, 200)
            file_results = grouped.json()["results"]
            self.assertEqual(file_results[0]["file_id"], note_id)
            self.assertEqual(file_results[0]["matched_chunks"], 2)
            kw = client.post("/search/keyword", json={"query": "square"})
            self.assertEqual(kw.status_code, 200)
            self.assertEqual(Path(kw.json()["results"][0]["relative_path"]), Path("src/math.py"))
            kw_files = client.get("/search/keyword/files", params={"query": "notes.md"})
            self.assertEqual(kw_files.status_code, 200)
            self.assertEqual(kw_files.json()["results"][0]["file_id"], note_id)
            # Representative hybrid queries: natural-language paraphrase + exact symbol.
            hybrid_nl = client.post("/search/hybrid", json={"query": "I forgot my login credentials", "limit": 5})
            self.assertEqual(hybrid_nl.status_code, 200)
            nl_results = hybrid_nl.json()["results"]
            self.assertEqual(nl_results[0]["file_id"], note_id)
            self.assertEqual(len({(r["file_id"], r["chunk_number"]) for r in nl_results}), len(nl_results))
            hybrid_sym = client.get("/search/hybrid/files", params={"query": "square"})
            self.assertEqual(hybrid_sym.status_code, 200)
            self.assertEqual(Path(hybrid_sym.json()["results"][0]["relative_path"]), Path("src/math.py"))
            math_id = hybrid_sym.json()["results"][0]["file_id"]
            math_meta = client.get(f"/files/{math_id}")
            self.assertEqual(math_meta.status_code, 200)
            self.assertEqual(math_meta.json()["path"], str(root / "src" / "math.py"))
            math_preview = client.get(f"/files/{math_id}/preview", params={"query": "square"})
            self.assertEqual(math_preview.status_code, 200)
            self.assertIn("<mark>square</mark>", math_preview.json()["highlighted_content"])
