import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.app.chunking import TextChunk
from backend.app.embeddings import EmbeddedChunk
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.scanner import ScannedFile
from backend.app.search import SearchRequest, search
from backend.app.vector_store import SearchHit, TextChunkStore


def _vec(primary: int, secondary: int = 0, weight: float = 0.0) -> list[float]:
    vector = [0.0] * 384
    vector[primary] = 1.0
    if weight:
        vector[secondary] = weight
    return vector


def _seed_two_projects(base: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    data = base / "data"
    proj_a = (base / "Alpha").resolve()
    proj_b = (base / "Beta").resolve()
    catalog = MetadataStore(data / "catalog.sqlite3")
    files = {
        "a_py": (proj_a, Path("src/auth.py"), "source", ".py", 101, "def authenticate(): return True", _vec(0)),
        "a_md": (proj_a, Path("docs/guide.md"), "text", ".md", 102, "Authentication guide for users.", _vec(0, 1, 0.2)),
        "a_root": (proj_a, Path("README.md"), "text", ".md", 103, "Alpha project overview.", _vec(0, 2, 0.3)),
        "b_py": (proj_b, Path("src/billing.py"), "source", ".py", 201, "def invoice(): return 42", _vec(0, 3, 0.4)),
        "b_txt": (proj_b, Path("notes/todo.txt"), "text", ".txt", 202, "Remember billing password.", _vec(0, 4, 0.5)),
    }
    runs = {proj_a: catalog.start(proj_a), proj_b: catalog.start(proj_b)}
    ids: dict[str, str] = {}
    with closing(TextChunkStore(data / "chroma")) as store:
        for key, (root, rel, kind, ext, mtime, text, vec) in files.items():
            scanned = ScannedFile(root / rel, rel, kind, ext, len(text), mtime)
            file_id, _ = catalog.observe(runs[root], scanned, f"hash-{key}")
            with catalog.write(runs[root]) as db:
                db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
            store.upsert([EmbeddedChunk(TextChunk(file_id, scanned, 1, 0, len(text), text, "utf-8", "ok"), vec)])
            ids[key] = file_id
    for run in runs.values():
        catalog.finish(run)
    return data, proj_a, proj_b, ids


class SearchTest(TestCase):
    def test_empty_index_and_invalid_requests(self):
        with TemporaryDirectory() as directory, patch("backend.app.main.TextEmbedder") as model:
            with TestClient(create_app(directory)) as client:
                self.assertEqual(client.get("/health").json(), {"status": "ok", "indexed_chunks": 0})
                self.assertEqual(client.get("/projects").json(), {"projects": []})
                self.assertEqual(client.post("/search", json={"query": "hello"}).json(),
                                 {"results": []})
                self.assertEqual(
                    client.get("/search", params={"query": "hello"}).json(),
                    {"results": [], "limit": 5, "offset": 0, "has_more": False},
                )
                for body in (
                    {},
                    {"query": "  "},
                    {"query": 123},
                    {"query": "hello", "limit": 0},
                    {"query": "hello", "limit": 101},
                    {"query": "hello", "limit": True},
                    {"query": "hello", "offset": -1},
                    {"query": "hello", "offset": True},
                    {"query": "hello", "project": 0},
                    {"query": "hello", "project": True},
                    {"query": "hello", "project": "  "},
                    {"query": "hello", "project": "sub/folder"},
                    {"query": "hello", "project": "../escape"},
                    {"query": "hello", "project": []},
                    {"query": "hello", "file_type": ""},
                    {"query": "hello", "file_type": ".exe"},
                    {"query": "hello", "file_type": ["source", "invalid"]},
                    {"query": "hello", "file_type": []},
                    {"query": "hello", "directory": ""},
                    {"query": "hello", "directory": "."},
                    {"query": "hello", "directory": "../secret"},
                    {"query": "hello", "directory": []},
                ):
                    self.assertEqual(client.post("/search", json=body).status_code, 422, msg=body)
                self.assertEqual(client.get("/search", params={"query": "  "}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "project": "0"}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "file_type": ".exe"}).status_code, 422)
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

    def test_metadata_filtering_and_pagination(self):
        with TemporaryDirectory() as tmp:
            data, proj_a, proj_b, ids = _seed_two_projects(Path(tmp))
            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    self.assertEqual(client.get("/health").json(), {"status": "ok", "indexed_chunks": 5})
                    projects = client.get("/projects").json()["projects"]
                    self.assertEqual([(p["name"], p["indexed_files"]) for p in projects],
                                     [("Alpha", 3), ("Beta", 2)])

                    # Unfiltered searches across all projects and supports pagination.
                    all_results = client.post("/search", json={"query": "auth", "limit": 10}).json()["results"]
                    self.assertEqual(len(all_results), 5)
                    page1 = client.get("/search", params={"query": "auth", "limit": 2, "offset": 0}).json()
                    page2 = client.get("/search", params={"query": "auth", "limit": 2, "offset": 2}).json()
                    page3 = client.get("/search", params={"query": "auth", "limit": 2, "offset": 4}).json()
                    self.assertEqual((page1["has_more"], page2["has_more"], page3["has_more"]), (True, True, False))
                    self.assertEqual(
                        [r["file_id"] for r in page1["results"] + page2["results"] + page3["results"]],
                        [r["file_id"] for r in all_results],
                    )
                    post_page2 = client.post("/search", json={"query": "auth", "limit": 2, "offset": 2}).json()["results"]
                    self.assertEqual([r["file_id"] for r in post_page2], [r["file_id"] for r in page2["results"]])

                    # Filter by project (ID, name, root path).
                    by_id = client.post("/search", json={"query": "auth", "project": 2}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_id}, {ids["b_py"], ids["b_txt"]})
                    by_name = client.get("/search", params={"query": "auth", "project": "Alpha"}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_name}, {ids["a_py"], ids["a_md"], ids["a_root"]})
                    by_path = client.post("/search", json={"query": "auth", "project": str(proj_b)}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_path}, {ids["b_py"], ids["b_txt"]})

                    # Filter by file_type (kind, extension with/without dot, mixed list).
                    by_kind = client.post("/search", json={"query": "auth", "file_type": "source"}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_kind}, {ids["a_py"], ids["b_py"]})
                    by_ext = client.get("/search", params={"query": "auth", "file_type": "md"}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_ext}, {ids["a_md"], ids["a_root"]})
                    mixed = client.post("/search", json={"query": "auth", "file_type": ["text", ".py"]}).json()["results"]
                    self.assertEqual(len(mixed), 5)

                    # Filter by directory (relative and absolute) and combine filters.
                    by_rel_dir = client.post("/search", json={"query": "auth", "directory": "src"}).json()["results"]
                    self.assertEqual({r["file_id"] for r in by_rel_dir}, {ids["a_py"], ids["b_py"]})
                    by_abs_dir = client.post(
                        "/search", json={"query": "auth", "directory": str(proj_a / "docs")}
                    ).json()["results"]
                    self.assertEqual([r["file_id"] for r in by_abs_dir], [ids["a_md"]])
                    combined = client.post(
                        "/search",
                        json={"query": "auth", "project": "Alpha", "directory": "src", "file_type": ".py"},
                    ).json()["results"]
                    self.assertEqual([r["file_id"] for r in combined], [ids["a_py"]])

                    # Valid filter matching zero files returns empty results without embedding.
                    model.return_value.embed_query.reset_mock()
                    empty = client.post("/search", json={"query": "auth", "project": 999}).json()["results"]
                    self.assertEqual(empty, [])
                    model.return_value.embed_query.assert_not_called()

    def test_error_handling_for_unavailable_model_and_storage(self):
        with TemporaryDirectory() as tmp:
            data, _, _, _ = _seed_two_projects(Path(tmp))
            with patch("backend.app.main.TextEmbedder", side_effect=OSError("no weights")):
                with TestClient(create_app(data)) as client:
                    response = client.post("/search", json={"query": "auth"})
                    self.assertEqual(response.status_code, 503)
                    self.assertIn("unavailable", response.json()["detail"].lower())

            uninitialized = TestClient(create_app(data))
            self.assertEqual(uninitialized.get("/health").status_code, 503)

            with TestClient(create_app(data)) as client:
                with patch.object(MetadataStore, "project_summaries", side_effect=sqlite3.OperationalError("locked")):
                    self.assertEqual(client.get("/projects").status_code, 503)
