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
            result = main([str(root), "--data-dir", str(data), "--offline"])
        self.assertEqual(result, 0)
        self.assertIn("[3/3] completed", output.getvalue())
        catalog = MetadataStore(data / "catalog.sqlite3")
        directory, = catalog.directories()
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
