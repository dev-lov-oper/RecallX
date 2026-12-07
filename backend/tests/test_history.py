from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.app.embeddings import EmbeddedChunk
from backend.app.history import DuplicateQueryNameError, SearchHistoryStore
from backend.app.indexing import index_directory
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore


def _vec(primary: int, secondary: int = 0, weight: float = 0.0) -> list[float]:
    vector = [0.0] * 384
    vector[primary] = 1.0
    if weight:
        vector[secondary] = weight
    return vector


class HistoryTest(TestCase):
    def test_store_records_deduplicates_saves_suggests_and_clears(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "catalog.sqlite3"
            store = SearchHistoryStore(db_path)

            first = store.record({"query": "OAuth Token", "extension": ".py"}, mode="keyword", grouped=False, result_count=2)
            second = store.record({"query": "oauth token", "extension": ".py"}, mode="keyword", grouped=False, result_count=3)
            self.assertEqual(first.id, second.id)
            self.assertEqual((second.query, second.use_count, second.result_count), ("oauth token", 2, 3))

            different_filter = store.record({"query": "oauth token"}, mode="keyword", grouped=False, result_count=5)
            self.assertNotEqual(different_filter.id, second.id)

            semantic_entry = store.record({"query": "login recovery"}, mode="semantic", grouped=True, result_count=1)
            self.assertEqual([e.id for e in store.list_history(mode="keyword")], [different_filter.id, second.id])
            self.assertEqual([e.id for e in store.list_history(mode="semantic")], [semantic_entry.id])

            saved = store.save_query(
                name="Python Auth",
                mode="hybrid",
                grouped=False,
                description="Find python auth helpers",
                request_data={"query": "verify_work_token", "extension": ".py"},
            )
            with self.assertRaises(DuplicateQueryNameError):
                store.save_query(name="python auth", mode="keyword", grouped=False, request_data={"query": "other"})

            self.assertEqual([s.text for s in store.suggestions("oauth")], ["oauth token"])
            self.assertEqual([s.source for s in store.suggestions("verify_")], ["saved"])

            self.assertTrue(store.delete_history(semantic_entry.id))
            self.assertFalse(store.delete_history(999))
            self.assertEqual(store.clear_history(), 2)
            self.assertEqual(store.list_history(), [])
            # Saved reusable queries remain intact when recent history is cleared.
            self.assertEqual([q.id for q in store.list_saved_queries()], [saved.id])

    def test_history_saved_queries_and_suggestions_api(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data = base / "data"
            proj_a = base / "Alpha"
            proj_b = base / "Beta"
            (proj_a / "src").mkdir(parents=True)
            (proj_b / "docs").mkdir(parents=True)
            (proj_a / "src" / "verify_auth.py").write_text(
                "def verify_work_token():\n    return True\n"
            )
            (proj_b / "docs" / "billing_guide.md").write_text(
                "Billing invoice workflow and verification.\n"
            )

            catalog = MetadataStore(data / "catalog.sqlite3")
            dummy_embedder = Mock()
            dummy_embedder.embed_chunks.side_effect = lambda chunks: [
                EmbeddedChunk(chunk, _vec(0, idx + 1, 0.1))
                for idx, chunk in enumerate(chunks)
            ]
            with closing(TextChunkStore(data / "chroma")) as vectors:
                index_directory(proj_a, catalog, dummy_embedder, vectors, project="Alpha")
                index_directory(proj_b, catalog, dummy_embedder, vectors, project="Beta")

            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    r = client.post("/search/keyword", json={"query": "verify_work_token", "project": "Alpha"})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(len(r.json()["results"]), 1)

                    client.post("/search/hybrid", json={"query": "billing", "category": "text"})

                    history = client.get("/history").json()["history"]
                    self.assertEqual([h["query"] for h in history], ["billing", "verify_work_token"])
                    self.assertEqual(history[1]["filters"], {"project": "Alpha"})

                    # Rerun recent history entry with overrides.
                    rerun = client.post(
                        f"/history/{history[1]['id']}/run",
                        json={"limit": 1, "offset": 0},
                    )
                    self.assertEqual(rerun.status_code, 200)
                    self.assertEqual(len(rerun.json()["results"]), 1)
                    self.assertEqual(client.get("/history", params={"mode": "keyword"}).json()["history"][0]["use_count"], 2)
                    self.assertEqual(client.post("/history/999/run").status_code, 404)

                    # Create and run a saved reusable query.
                    created = client.post("/queries", json={
                        "name": "Alpha Token Search",
                        "mode": "hybrid",
                        "grouped": True,
                        "request": {"query": "verify_work_token", "project": "Alpha"},
                    })
                    self.assertEqual(created.status_code, 200)
                    saved_id = created.json()["id"]
                    self.assertEqual(client.post("/queries", json={
                        "name": "alpha token search",
                        "mode": "keyword",
                        "request": {"query": "billing"},
                    }).status_code, 409)

                    # Clear recent history, then verify saved query still runs and suggestions work.
                    cleared = client.delete("/history").json()
                    self.assertEqual(cleared, {"deleted": 2})
                    self.assertEqual(client.get("/history").json(), {"history": []})

                    ran_saved = client.post(f"/queries/{saved_id}/run")
                    self.assertEqual(ran_saved.status_code, 200)
                    self.assertEqual(ran_saved.json()["results"][0]["project"], "Alpha")
                    self.assertEqual(client.get(f"/queries/{saved_id}").json()["use_count"], 1)

                    # Suggestions combine history, saved queries, filenames, and FTS5 identifiers.
                    suggestions = client.get("/suggestions", params={"q": "ver", "project": "Alpha"}).json()["suggestions"]
                    texts = [s["text"] for s in suggestions]
                    self.assertIn("verify_work_token", texts)
                    self.assertIn("verify_auth.py", texts)
                    self.assertNotIn("billing_guide.md", texts)

                    # Escaped wildcard characters don't match unrelated history rows.
                    self.assertEqual(client.get("/suggestions", params={"q": "%_"}).json()["suggestions"], [])
                    self.assertEqual(client.get("/suggestions", params={"q": "ver", "project": "0"}).status_code, 422)

                    # Delete saved query and verify 404 thereafter.
                    self.assertEqual(client.delete(f"/queries/{saved_id}").json(), {"deleted": 1})
                    self.assertEqual(client.get(f"/queries/{saved_id}").status_code, 404)

            # History recorded from saved query run persists across app restarts.
            with patch("backend.app.main.TextEmbedder") as model:
                model.return_value.embed_query.return_value = _vec(0)
                with TestClient(create_app(data)) as client:
                    persisted = client.get("/history").json()["history"]
                    self.assertEqual([h["query"] for h in persisted], ["verify_work_token"])
                    self.assertEqual(client.delete(f"/history/{persisted[0]['id']}").json(), {"deleted": 1})
                    self.assertEqual(client.delete(f"/history/{persisted[0]['id']}").status_code, 404)
