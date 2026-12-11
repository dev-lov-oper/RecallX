import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, skipUnless

from fastapi.testclient import TestClient

from backend.app.clip_embeddings import ClipEmbedder
from backend.app.embeddings import EmbeddedChunk, TextEmbedder
from backend.app.indexing import index_directory
from backend.app.keyword_store import KeywordChunkStore
from backend.app.main import create_app
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore
from backend.benchmark import format_benchmark_report, run_benchmark


class PerformanceTest(TestCase):
    def test_controlled_batch_indexing_and_async_job_endpoints(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        root = base / "proj"
        root.mkdir()
        for i in range(15):
            (root / f"note_{i:02d}.md").write_text(f"batched content item {i}", encoding="utf-8")

        embed_calls = 0

        class BatchSpyEmbedder:
            def embed_chunks(self, chunks):
                nonlocal embed_calls
                chunk_list = list(chunks)
                embed_calls += 1
                return [EmbeddedChunk(c, [0.1] * 384) for c in chunk_list]

            def embed_query(self, query: str):
                return [0.1] * 384

        catalog = MetadataStore(base / "catalog.sqlite3")
        keywords = KeywordChunkStore(base / "catalog.sqlite3")
        vectors = TextChunkStore(base / "chroma")
        self.addCleanup(vectors.close)

        directory_id = index_directory(
            root, catalog, BatchSpyEmbedder(), vectors, keywords=keywords, batch_size=32
        )
        # All 15 1-chunk files were embedded in 1 controlled batch instead of 15 separate calls
        self.assertEqual(embed_calls, 1)
        self.assertEqual(len(catalog.files(directory_id)), 15)
        self.assertEqual(vectors.count(), 15)

        # Async background indexing endpoint + job status polling
        data_dir = base / "api_data"
        with TestClient(create_app(data_dir=data_dir, enable_watcher=False)) as client:
            client.app.state.search_resources = (
                lambda: BatchSpyEmbedder(),
                client.app.state.search_resources[1],
                client.app.state.search_resources[2],
            )
            resp = client.post("/projects/index/async", json={"path": str(root), "project": "AsyncProj"})
            self.assertEqual(resp.status_code, 202)
            job_id = resp.json()["job_id"]

            deadline = time.monotonic() + 10.0
            status_payload = None
            while time.monotonic() < deadline:
                poll = client.get(f"/projects/index/jobs/{job_id}")
                self.assertEqual(poll.status_code, 200)
                status_payload = poll.json()
                if status_payload["status"] in ("completed", "completed_with_errors", "failed"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(status_payload)
            self.assertEqual(status_payload["status"], "completed")
            self.assertEqual(status_payload["completed"], 15)
            self.assertEqual(status_payload["errors"], 0)
            self.assertEqual(client.get("/projects/index/jobs/nonexistent").status_code, 404)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM and CLIP weights")
    def test_model_caching_query_cache_and_live_benchmark(self):
        e1 = TextEmbedder(local_files_only=True)
        e2 = TextEmbedder(local_files_only=True)
        self.assertIs(e1._model, e2._model)

        c1 = ClipEmbedder(local_files_only=True)
        c2 = ClipEmbedder(local_files_only=True)
        self.assertIs(c1._model, c2._model)

        # Query embedding cache avoids re-encoding identical queries
        v1 = e1.embed_query("cached query benchmark")
        v2 = e1.embed_query("cached query benchmark")
        self.assertEqual(v1, v2)
        self.assertIn("cached query benchmark", e1._query_cache)

        report = run_benchmark(local_files_only=True, file_count=20)
        print("\n" + format_benchmark_report(report))
        self.assertTrue(report.text_model_reused)
        self.assertTrue(report.clip_model_reused)
        self.assertLess(report.rss_after_second_embedder_delta_mb, 10.0)
        self.assertGreater(report.batched_files_per_sec, report.unbatched_files_per_sec)
        self.assertLess(report.cached_repeat_p50_ms, 50.0)
