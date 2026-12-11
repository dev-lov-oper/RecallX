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
                    {"query": "hello", "group_by_file": "yes"},
                    {"query": "hello", "max_chunks_per_file": 0},
                    {"query": "hello", "max_chunks_per_file": True},
                    {"query": "hello", "min_score": True},
                    {"query": "hello", "min_score": 1.5},
                    {"query": "hello", "ranking_strategy": "invalid"},
                    {"query": "hello", "snippet_length": 10},
                    {"query": "hello", "snippet_length": True},
                    {"query": "hello", "extension": ""},
                    {"query": "hello", "extension": "source"},
                    {"query": "hello", "extension": ".exe"},
                    {"query": "hello", "extension": []},
                    {"query": "hello", "category": ""},
                    {"query": "hello", "category": ".py"},
                    {"query": "hello", "category": "binary"},
                    {"query": "hello", "category": []},
                    {"query": "hello", "modified_after": -1},
                    {"query": "hello", "modified_after": True},
                    {"query": "hello", "modified_after": "not-a-date"},
                    {"query": "hello", "modified_before": "1969-12-31"},
                    {"query": "hello", "modified_after": "2026-12-09", "modified_before": "2026-12-01"},
                    {"query": "hello", "modified_after": 200, "modified_before": 100},
                    {"query": "hello", "fusion_strategy": "bad"},
                    {"query": "hello", "rrf_k": 0},
                    {"query": "hello", "rrf_k": True},
                    {"query": "hello", "semantic_weight": -1},
                    {"query": "hello", "keyword_weight": True},
                    {"query": "hello", "semantic_weight": 0, "keyword_weight": 0},
                ):
                    self.assertEqual(client.post("/search", json=body).status_code, 422, msg=body)
                self.assertEqual(client.get("/search", params={"query": "  "}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "project": "0"}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "file_type": ".exe"}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "extension": ".exe"}).status_code, 422)
                self.assertEqual(client.get("/search", params={"query": "hello", "category": "unknown"}).status_code, 422)
                self.assertEqual(
                    client.get("/search", params={"query": "hello", "modified_after": "bad-date"}).status_code,
                    422,
                )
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

    def test_file_grouped_search_deduplication_and_prioritization(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "data"
            proj = (base / "Repo").resolve()
            catalog = MetadataStore(data / "catalog.sqlite3")
            run = catalog.start(proj)

            def add_chunks(rel: Path, mtime: int, entries: list[tuple[int, str, list[float]]]):
                scanned = ScannedFile(proj / rel, rel, "source", ".py", 100, mtime)
                file_id, _ = catalog.observe(run, scanned, f"hash-{rel.name}")
                with catalog.write(run) as db:
                    db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
                with closing(TextChunkStore(data / "chroma")) as store:
                    store.upsert([
                        EmbeddedChunk(TextChunk(file_id, scanned, num, num * 10, num * 10 + len(txt), txt, "utf-8", "ok"), vec)
                        for num, txt, vec in entries
                    ])
                return file_id

            # isolated.py has one top score (~0.82), rich.py has multiple high-scoring chunks (~0.80, ~0.79, ~0.78)
            # plus a duplicate snippet chunk.
            isolated_id = add_chunks(Path("isolated.py"), 10, [
                (1, "isolated best match", _vec(0, 1, 0.65)),
            ])
            rich_id = add_chunks(Path("rich.py"), 20, [
                (1, "rich first match", _vec(0, 2, 0.72)),
                (2, "rich second match", _vec(0, 3, 0.74)),
                (3, "rich third match", _vec(0, 4, 0.76)),
                (4, "rich first match", _vec(0, 5, 0.78)),  # duplicate snippet inside rich.py
            ])
            weak_id = add_chunks(Path("weak.py"), 30, [
                (1, "weak match", _vec(1)),  # orthogonal -> score 0.0
            ])
            catalog.finish(run)

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    # Default boosted_max prioritizes rich.py over isolated.py and removes duplicate snippet.
                    grouped = client.post("/search/files", json={"query": "match", "limit": 1, "min_score": 0.5}).json()
                    self.assertTrue(grouped["has_more"])
                    self.assertEqual(grouped["results"][0]["file_id"], rich_id)
                    self.assertEqual(grouped["results"][0]["matched_chunks"], 3)
                    self.assertEqual(len(grouped["results"][0]["chunks"]), 3)

                    # Pagination returns isolated.py on page 2, excluding weak.py via min_score.
                    page2 = client.get(
                        "/search/files",
                        params={"query": "match", "limit": 1, "offset": 1, "min_score": 0.5},
                    ).json()
                    self.assertFalse(page2["has_more"])
                    self.assertEqual(page2["results"][0]["file_id"], isolated_id)

                    # Strategy="max" prioritizes isolated.py's single higher peak chunk and caps chunks per file.
                    max_ranked = client.post(
                        "/search/files",
                        json={"query": "match", "ranking_strategy": "max", "max_chunks_per_file": 1},
                    ).json()
                    self.assertEqual([r["file_id"] for r in max_ranked["results"]], [isolated_id, rich_id, weak_id])
                    self.assertTrue(all(r["matched_chunks"] == 1 for r in max_ranked["results"]))

                    # Chunk search with group_by_file=True keeps chunks grouped by prioritized file.
                    chunk_grouped = client.post(
                        "/search",
                        json={"query": "match", "group_by_file": True, "min_score": 0.5, "limit": 10},
                    ).json()["results"]
                    self.assertEqual(
                        [r["file_id"] for r in chunk_grouped],
                        [rich_id, rich_id, rich_id, isolated_id],
                    )

    def test_contextual_snippet_offsets_and_highlighting_in_api(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "data"
            proj = (base / "Docs").resolve()
            catalog = MetadataStore(data / "catalog.sqlite3")
            run = catalog.start(proj)
            long_text = ("unrelated intro words " * 25) + "Reset forgotten recovery token via email." + (" tail words" * 20)
            rel = Path("guides/auth.md")
            scanned = ScannedFile(proj / rel, rel, "text", ".md", len(long_text), 55)
            file_id, _ = catalog.observe(run, scanned, "hash-auth")
            with catalog.write(run) as db:
                db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
            with closing(TextChunkStore(data / "chroma")) as store:
                store.upsert([EmbeddedChunk(
                    TextChunk(file_id, scanned, 3, 1000, 1000 + len(long_text), long_text, "utf-8", "ok"),
                    _vec(0),
                )])
            catalog.finish(run)

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    hit, = client.post(
                        "/search",
                        json={"query": "recovery token", "snippet_length": 120},
                    ).json()["results"]
                    self.assertEqual(hit["path"], str(proj / rel))
                    self.assertEqual(hit["chunk_number"], 3)
                    self.assertGreater(hit["snippet_start_char"], 1000)
                    self.assertEqual(
                        hit["snippet"],
                        long_text[hit["snippet_start_char"] - 1000:hit["snippet_end_char"] - 1000],
                    )
                    self.assertIn("<mark>recovery</mark>", hit["highlighted_snippet"])
                    self.assertIn("<mark>token</mark>", hit["highlighted_snippet"])
                    self.assertEqual([h["text"] for h in hit["highlights"]], ["recovery", "token"])

                    file_hit, = client.get(
                        "/search/files",
                        params={"query": "recovery token", "snippet_length": 120},
                    ).json()["results"]
                    self.assertEqual(file_hit["path"], str(proj / rel))
                    chunk_hit, = file_hit["chunks"]
                    self.assertEqual(chunk_hit["chunk_number"], 3)
                    self.assertEqual(chunk_hit["highlighted_snippet"], hit["highlighted_snippet"])

    def test_project_aware_indexing_endpoint_and_collision_safe_search(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            work_dir = base / "work" / "api"
            personal_dir = base / "personal" / "api"
            (work_dir / "routes").mkdir(parents=True)
            (personal_dir / "notes").mkdir(parents=True)
            (work_dir / "routes" / "auth.py").write_text("def verify_work_token(): return True\n")
            (work_dir / "README.md").write_text("Work API docs.\n")
            (personal_dir / "notes" / "todo.md").write_text("Personal API notes.\n")

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_chunks.side_effect = lambda chunks: [
                    EmbeddedChunk(chunk, _vec(0, idx + 1, 0.1 * (idx + 1)))
                    for idx, chunk in enumerate(chunks)
                ]
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    # Invalid indexing inputs return 422.
                    for body in (
                        {"path": "relative/dir"},
                        {"path": str(base / "missing")},
                        {"path": str(work_dir), "project": "bad/name"},
                    ):
                        self.assertEqual(client.post("/projects/index", json=body).status_code, 422)

                    r1 = client.post("/projects/index", json={"path": str(work_dir), "project": "WorkAPI"})
                    self.assertEqual(r1.status_code, 200)
                    p1 = r1.json()
                    self.assertEqual((p1["name"], p1["indexed_files"], p1["errors"]), ("WorkAPI", 2, 0))

                    r2 = client.post("/projects/index", json={"path": str(personal_dir), "project": "PersonalAPI"})
                    self.assertEqual(r2.status_code, 200)
                    p2 = r2.json()
                    self.assertEqual((p2["name"], p2["indexed_files"], p2["errors"]), ("PersonalAPI", 1, 0))

                    self.assertEqual(client.get(f"/projects/{p1['directory_id']}").json()["name"], "WorkAPI")
                    self.assertEqual(client.get("/projects/999").status_code, 404)

                    # Old folder name does not collide once directories have distinct project names.
                    self.assertEqual(
                        client.post("/search", json={"query": "api", "project": "api"}).json()["results"],
                        [],
                    )
                    # Excluded/hidden directory returns 422 rather than 503 storage error.
                    hidden_dir = base / ".hidden_proj"
                    hidden_dir.mkdir()
                    self.assertEqual(
                        client.post("/projects/index", json={"path": str(hidden_dir)}).status_code,
                        422,
                    )

                    # Search across all indexed projects when no filter is given.
                    all_hits = client.post("/search", json={"query": "api", "limit": 10}).json()["results"]
                    self.assertEqual({h["project"] for h in all_hits}, {"WorkAPI", "PersonalAPI"})

                    # Filter by custom project name, directory + file_type, and selected directory.
                    work_py = client.post(
                        "/search",
                        json={"query": "token", "project": "WorkAPI", "file_type": ".py"},
                    ).json()["results"]
                    self.assertEqual([(h["project"], Path(h["relative_path"])) for h in work_py],
                                     [("WorkAPI", Path("routes/auth.py"))])

                    personal_only = client.get(
                        "/search",
                        params={"query": "notes", "directory": str(personal_dir)},
                    ).json()["results"]
                    self.assertEqual([(h["project"], h["directory_id"]) for h in personal_only],
                                     [("PersonalAPI", p2["directory_id"])])

    def test_keyword_search_endpoints_are_separate_from_vector_retrieval(self):
        from backend.app.indexing import index_directory

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            proj_a = base / "BackendApp"
            proj_b = base / "NotesApp"
            (proj_a / "services").mkdir(parents=True)
            (proj_b / "guides").mkdir(parents=True)
            (proj_a / "services" / "token_service.py").write_text(
                "def refresh_oauth_token(client_id):\n    return f'utf-8:{client_id}'\n"
            )
            (proj_a / "services" / "helper.py").write_text(
                "def refresh_helper():\n    return 'oauth helper'\n"
            )
            (proj_b / "guides" / "oauth.md").write_text(
                "Refresh oauth token documentation for BackendApp.\n"
            )

            catalog = MetadataStore(data / "catalog.sqlite3")
            dummy_embedder = Mock()
            dummy_embedder.embed_chunks.side_effect = lambda chunks: [
                EmbeddedChunk(chunk, _vec(0, idx + 1, 0.05))
                for idx, chunk in enumerate(chunks)
            ]
            with closing(TextChunkStore(data / "chroma")) as vectors:
                index_directory(proj_a, catalog, dummy_embedder, vectors, project="BackendApp")
                index_directory(proj_b, catalog, dummy_embedder, vectors, project="NotesApp")

            # Keyword endpoints must succeed even when the embedding model is unavailable and Chroma is unused.
            with patch("backend.app.main.TextEmbedder", side_effect=OSError("no model")), \
                 patch.object(TextChunkStore, "search", side_effect=AssertionError("vector search called")):
                with TestClient(create_app(data)) as client:
                    exact = client.post("/search/keyword", json={"query": "refresh_oauth_token"}).json()
                    self.assertFalse(exact["has_more"])
                    self.assertEqual(len(exact["results"]), 1)
                    hit = exact["results"][0]
                    self.assertEqual(hit["project"], "BackendApp")
                    self.assertEqual(Path(hit["relative_path"]), Path("services/token_service.py"))
                    self.assertIn("<mark>refresh_oauth_token</mark>", hit["highlighted_snippet"])

                    # Filename search via GET /search/keyword with metadata filters.
                    by_name = client.get(
                        "/search/keyword",
                        params={"query": "oauth.md", "category": "text", "project": "NotesApp"},
                    ).json()
                    self.assertEqual(len(by_name["results"]), 1)
                    self.assertEqual(by_name["results"][0]["project"], "NotesApp")

                    # File-grouped keyword search with pagination.
                    grouped = client.post(
                        "/search/keyword/files",
                        json={"query": "oauth", "limit": 1, "offset": 0},
                    ).json()
                    self.assertTrue(grouped["has_more"])
                    self.assertEqual(len(grouped["results"]), 1)

                    page2 = client.get(
                        "/search/keyword/files",
                        params={"query": "oauth", "limit": 1, "offset": 1},
                    ).json()
                    self.assertEqual(len(page2["results"]), 1)
                    self.assertNotEqual(page2["results"][0]["file_id"], grouped["results"][0]["file_id"])

                    # Invalid inputs still return 422.
                    self.assertEqual(client.post("/search/keyword", json={"query": "  "}).status_code, 422)
                    self.assertEqual(
                        client.get("/search/keyword", params={"query": "oauth", "extension": ".exe"}).status_code,
                        422,
                    )

    def test_hybrid_search_rrf_deduplication_and_filtering(self):
        from backend.app.indexing import index_directory

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            proj = base / "HybridRepo"
            (proj / "src").mkdir(parents=True)
            (proj / "docs").mkdir(parents=True)
            # Semantic vector will prefer docs/overview.md, while FTS5 matches src/dual.py.
            (proj / "docs" / "overview.md").write_text("General resilience backoff guide for clients.\n")
            (proj / "src" / "retry.py").write_text(
                "def calculate_retry_backoff(attempt):\n    return attempt * 2\n"
            )
            (proj / "src" / "dual.py").write_text(
                "def retry_policy_handler():\n    # retry policy with calculate_retry_backoff\n    return True\n"
            )

            catalog = MetadataStore(data / "catalog.sqlite3")
            vectors_by_name = {
                "overview.md": _vec(0),
                "dual.py": _vec(0, 1, 0.2),
                "retry.py": _vec(1),
            }
            dummy_embedder = Mock()
            dummy_embedder.embed_chunks.side_effect = lambda chunks: [
                EmbeddedChunk(chunk, vectors_by_name[chunk.file.relative_path.name])
                for chunk in chunks
            ]
            with closing(TextChunkStore(data / "chroma")) as vectors:
                index_directory(proj, catalog, dummy_embedder, vectors, project="HybridRepo")

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    # Dual-signal query: dual.py ranks #1 via RRF and is never duplicated.
                    rrf = client.post(
                        "/search/hybrid",
                        json={"query": "retry policy", "limit": 5},
                    ).json()
                    ids = [(r["file_id"], r["chunk_number"]) for r in rrf["results"]]
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertEqual(Path(rrf["results"][0]["relative_path"]), Path("src/dual.py"))
                    self.assertEqual(rrf["results"][0]["retrieval_sources"], ["semantic", "keyword"])

                    # Exact symbol query finds calculate_retry_backoff in both src/*.py files via FTS5.
                    symbol = client.get(
                        "/search/hybrid",
                        params={"query": "calculate_retry_backoff", "extension": ".py"},
                    ).json()
                    self.assertEqual(
                        {Path(r["relative_path"]) for r in symbol["results"]},
                        {Path("src/dual.py"), Path("src/retry.py")},
                    )

                    # File-grouped hybrid search with weighted_score and pagination.
                    grouped = client.post(
                        "/search/hybrid/files",
                        json={
                            "query": "retry policy",
                            "fusion_strategy": "weighted_score",
                            "semantic_weight": 0.7,
                            "keyword_weight": 0.3,
                            "limit": 1,
                            "offset": 0,
                        },
                    ).json()
                    self.assertTrue(grouped["has_more"])
                    self.assertEqual(len(grouped["results"]), 1)

                    page2 = client.get(
                        "/search/hybrid/files",
                        params={"query": "retry policy", "limit": 1, "offset": 1},
                    ).json()
                    self.assertEqual(len(page2["results"]), 1)
                    self.assertNotEqual(page2["results"][0]["file_id"], grouped["results"][0]["file_id"])

    def test_extension_category_and_modification_date_filters_with_chromadb(self):
        from datetime import datetime, timezone

        def ts(year: int, month: int, day: int, hour: int = 0) -> int:
            epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
            delta = datetime(year, month, day, hour, 0, 0, tzinfo=timezone.utc) - epoch
            return (delta.days * 86_400 + delta.seconds) * 1_000_000_000

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            proj = base / "ProjectX"
            catalog = MetadataStore(data / "catalog.sqlite3")
            run = catalog.start(proj, project="ProjectX")
            entries = {
                "old_py": (Path("src/old.py"), "source", ".py", ts(2026, 1, 10, 9), "legacy python token", _vec(0)),
                "mid_md": (Path("docs/spec.md"), "text", ".md", ts(2026, 6, 15, 14), "architecture spec doc", _vec(0, 1, 0.2)),
                "new_py": (Path("src/new.py"), "source", ".py", ts(2026, 12, 5, 16), "modern python token", _vec(0, 2, 0.3)),
            }
            ids: dict[str, str] = {}
            with closing(TextChunkStore(data / "chroma")) as store:
                for key, (rel, kind, ext, mtime, text, vec) in entries.items():
                    scanned = ScannedFile(proj / rel, rel, kind, ext, len(text), mtime)
                    file_id, _ = catalog.observe(run, scanned, f"hash-{key}")
                    with catalog.write(run) as db:
                        db.execute("UPDATE files SET status='indexed' WHERE id=?", (file_id,))
                    store.upsert([EmbeddedChunk(TextChunk(file_id, scanned, 1, 0, len(text), text, "utf-8", "ok"), vec)])
                    ids[key] = file_id
            catalog.finish(run)

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    # Extension filter and category filter.
                    py_only = client.post("/search", json={"query": "token", "extension": "py"}).json()["results"]
                    self.assertEqual({r["file_id"] for r in py_only}, {ids["old_py"], ids["new_py"]})

                    text_only = client.get("/search", params={"query": "spec", "category": "text"}).json()["results"]
                    self.assertEqual([r["file_id"] for r in text_only], [ids["mid_md"]])

                    # Date-only modified_before includes files modified later that same UTC day.
                    mid_range = client.post(
                        "/search",
                        json={"query": "spec", "modified_after": "2026-06-01", "modified_before": "2026-06-15"},
                    ).json()["results"]
                    self.assertEqual([r["file_id"] for r in mid_range], [ids["mid_md"]])

                    # Exact nanosecond / ISO datetime filters combined with all metadata filters.
                    combined = client.get(
                        "/search/files",
                        params={
                            "query": "python",
                            "project": "ProjectX",
                            "directory": "src",
                            "category": "source",
                            "extension": ".py",
                            "modified_after": "2026-12-05T10:00:00Z",
                            "modified_before": str(ts(2026, 12, 6)),
                        },
                    ).json()["results"]
                    self.assertEqual([r["file_id"] for r in combined], [ids["new_py"]])

                    # Incompatible intersection (source category + .md extension) returns empty.
                    none_matched = client.post(
                        "/search",
                        json={"query": "spec", "category": "source", "extension": ".md"},
                    ).json()["results"]
                    self.assertEqual(none_matched, [])
