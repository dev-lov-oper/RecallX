"""Performance benchmark measuring indexing throughput, query latency, RAM, and CPU usage."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import psutil

from .app.clip_embeddings import ClipEmbedder
from .app.embeddings import TextEmbedder
from .app.indexing import index_directory
from .app.keyword_store import KeywordChunkStore
from .app.metadata import MetadataStore
from .app.search import SearchRequest, hybrid_search, keyword_search, search_paginated
from .app.vector_store import TextChunkStore


@dataclass(frozen=True)
class BenchmarkReport:
    rss_before_mb: float
    rss_after_models_mb: float
    rss_after_second_embedder_delta_mb: float
    rss_peak_mb: float
    unbatched_files_per_sec: float
    batched_files_per_sec: float
    batched_chunks_per_sec: float
    incremental_files_per_sec: float
    indexing_cpu_percent: float
    semantic_p50_ms: float
    semantic_p95_ms: float
    keyword_p50_ms: float
    hybrid_p50_ms: float
    cached_repeat_p50_ms: float
    text_model_reused: bool
    clip_model_reused: bool


def _rss_mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024 * 1024)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_benchmark(*, local_files_only: bool = True, file_count: int = 24) -> BenchmarkReport:
    proc = psutil.Process(os.getpid())
    rss_before = _rss_mb(proc)

    embedder = TextEmbedder(local_files_only=local_files_only)
    clip = ClipEmbedder(local_files_only=local_files_only)
    rss_after_models = _rss_mb(proc)

    rss_pre_second = _rss_mb(proc)
    embedder_2 = TextEmbedder(local_files_only=local_files_only)
    clip_2 = ClipEmbedder(local_files_only=local_files_only)
    rss_second_delta = max(0.0, _rss_mb(proc) - rss_pre_second)

    text_model_reused = embedder._model is embedder_2._model
    clip_model_reused = clip._model is clip_2._model

    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        corpus = base / "corpus"
        corpus.mkdir()
        for i in range(file_count):
            (corpus / f"doc_{i:02d}.md").write_text(
                f"# Document {i}\n\n"
                f"RecallX local search benchmark topic_{i % 6} token_{i} "
                f"hybrid retrieval, vector indexing, and SQLite FTS5 keyword lookup.\n",
                encoding="utf-8",
            )

        # 1. Unbatched indexing (batch_size=1)
        cat_u = MetadataStore(base / "u.sqlite3")
        kw_u = KeywordChunkStore(base / "u.sqlite3")
        with closing(TextChunkStore(base / "chroma_u")) as vec_u:
            t0 = time.perf_counter()
            index_directory(corpus, cat_u, embedder, vec_u, keywords=kw_u, batch_size=1)
            unbatched_elapsed = max(1e-6, time.perf_counter() - t0)

        # 2. Batched indexing (batch_size=32) + CPU & RSS measurement
        cat_b = MetadataStore(base / "b.sqlite3")
        kw_b = KeywordChunkStore(base / "b.sqlite3")
        with closing(TextChunkStore(base / "chroma_b")) as vec_b:
            cpu_start = time.process_time()
            t0 = time.perf_counter()
            index_directory(corpus, cat_b, embedder, vec_b, keywords=kw_b, batch_size=32)
            batched_elapsed = max(1e-6, time.perf_counter() - t0)
            cpu_elapsed = max(0.0, time.process_time() - cpu_start)
            chunk_count = vec_b.count()
            rss_peak = max(rss_after_models, _rss_mb(proc))

            # 3. Incremental unchanged re-scan
            t0 = time.perf_counter()
            index_directory(corpus, cat_b, embedder, vec_b, keywords=kw_b, batch_size=32)
            inc_elapsed = max(1e-6, time.perf_counter() - t0)

            # 4. Query latency measurements
            queries = [f"topic_{i % 6} vector indexing" for i in range(10)]
            sem_times: list[float] = []
            kw_times: list[float] = []
            hyb_times: list[float] = []
            repeat_times: list[float] = []

            for q in queries:
                req = SearchRequest(query=q, limit=5)
                t_s = time.perf_counter()
                search_paginated(req, lambda: embedder, cat_b, vec_b)
                sem_times.append((time.perf_counter() - t_s) * 1000.0)

                t_k = time.perf_counter()
                keyword_search(req, cat_b, kw_b)
                kw_times.append((time.perf_counter() - t_k) * 1000.0)

                t_h = time.perf_counter()
                hybrid_search(req, lambda: embedder, cat_b, vec_b, kw_b)
                hyb_times.append((time.perf_counter() - t_h) * 1000.0)

            # Cached repeat query latency
            repeat_req = SearchRequest(query=queries[0], limit=5)
            for _ in range(10):
                t_r = time.perf_counter()
                hybrid_search(repeat_req, lambda: embedder, cat_b, vec_b, kw_b)
                repeat_times.append((time.perf_counter() - t_r) * 1000.0)

    return BenchmarkReport(
        rss_before_mb=rss_before,
        rss_after_models_mb=rss_after_models,
        rss_after_second_embedder_delta_mb=rss_second_delta,
        rss_peak_mb=rss_peak,
        unbatched_files_per_sec=file_count / unbatched_elapsed,
        batched_files_per_sec=file_count / batched_elapsed,
        batched_chunks_per_sec=chunk_count / batched_elapsed,
        incremental_files_per_sec=file_count / inc_elapsed,
        indexing_cpu_percent=(cpu_elapsed / batched_elapsed) * 100.0,
        semantic_p50_ms=statistics.median(sem_times),
        semantic_p95_ms=_percentile(sem_times, 95.0),
        keyword_p50_ms=statistics.median(kw_times),
        hybrid_p50_ms=statistics.median(hyb_times),
        cached_repeat_p50_ms=statistics.median(repeat_times),
        text_model_reused=text_model_reused,
        clip_model_reused=clip_model_reused,
    )


def format_benchmark_report(report: BenchmarkReport) -> str:
    return "\n".join([
        "RecallX Performance Benchmark",
        "-" * 50,
        f"RAM before models:            {report.rss_before_mb:.1f} MB",
        f"RAM after MiniLM + CLIP:      {report.rss_after_models_mb:.1f} MB",
        f"RAM delta on 2nd init:        {report.rss_after_second_embedder_delta_mb:.2f} MB",
        f"RAM peak during indexing:     {report.rss_peak_mb:.1f} MB",
        f"Model singleton reuse:        text={report.text_model_reused}, clip={report.clip_model_reused}",
        f"Unbatched indexing (b=1):     {report.unbatched_files_per_sec:.2f} files/s",
        f"Batched indexing (b=32):      {report.batched_files_per_sec:.2f} files/s ({report.batched_chunks_per_sec:.2f} chunks/s)",
        f"Incremental unchanged scan:   {report.incremental_files_per_sec:.2f} files/s",
        f"Indexing CPU utilization:     {report.indexing_cpu_percent:.1f}%",
        f"Semantic latency p50 / p95:   {report.semantic_p50_ms:.2f} / {report.semantic_p95_ms:.2f} ms",
        f"Keyword FTS5 latency p50:     {report.keyword_p50_ms:.2f} ms",
        f"Hybrid search latency p50:    {report.hybrid_p50_ms:.2f} ms",
        f"Cached repeat query p50:      {report.cached_repeat_p50_ms:.2f} ms",
    ])


if __name__ == "__main__":
    print(format_benchmark_report(run_benchmark(local_files_only=True)))
