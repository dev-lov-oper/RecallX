from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.app.chunking import TextChunk
from backend.app.main import create_app
from backend.app.scanner import ScannedFile
from backend.app.search import SearchRequest, search
from backend.app.vector_store import SearchHit


class SearchTest(TestCase):
    def test_empty_index_and_invalid_requests(self):
        with TemporaryDirectory() as directory, patch("backend.app.main.TextEmbedder") as model:
            with TestClient(create_app(directory)) as client:
                self.assertEqual(client.post("/search", json={"query": "hello"}).json(),
                                 {"results": []})
                for body in ({}, {"query": "  "}, {"query": "hello", "limit": 0},
                             {"query": "hello", "limit": 101}):
                    self.assertEqual(client.post("/search", json=body).status_code, 422)
            model.assert_not_called()

    def test_ineligible_nearest_hit_does_not_hide_a_valid_result(self):
        file = ScannedFile(Path("sample.txt"), Path("sample.txt"), "text", ".txt", 400, 17)
        hits = [SearchHit(TextChunk(key, file, 1, 0, 400, "a" * 400, "utf-8", "ok"), distance)
                for key, distance in (("unmanaged", 0.1), ("valid", 0.25))]
        vectors = Mock()
        vectors.count.return_value = 2
        vectors.search.side_effect = lambda vector, limit: hits[:limit]
        catalog = Mock()
        catalog.indexed_files.return_value = {"valid": {
            "id": "valid", "directory_id": 3, "root_path": "selected",
            "relative_path": "sample.txt", "modified_ns": 17,
        }}
        encoder = Mock()
        result, = search(SearchRequest(query=" query ", limit=1), encoder, catalog, vectors).results
        encoder.return_value.embed_query.assert_called_once_with("query")
        self.assertEqual((result.file_id, result.score, result.snippet), ("valid", 0.75, "a" * 320))
        self.assertEqual(result.path, str(Path("selected/sample.txt")))
