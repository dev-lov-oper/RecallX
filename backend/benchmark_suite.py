"""Comprehensive RecallX multimodal benchmark suite across code, docs, PDFs, screenshots, and images."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import fitz
from docx import Document
from PIL import Image, ImageDraw
import psutil

from .app.clip_embeddings import ClipEmbedder
from .app.embeddings import TextEmbedder
from .app.indexing import index_directory
from .app.keyword_store import KeywordChunkStore
from .app.metadata import MetadataStore
from .app.multimodal import MultimodalSearchRequest, search_multimodal
from .app.search import (
    SearchRequest,
    VisualSearchRequest,
    hybrid_search_files,
    keyword_search_files,
    search_files,
    search_images,
)
from .app.vector_store import TextChunkStore
from .app.visual_store import VisualImageStore
from .evaluate import EvaluationQuery, _compute_metrics


@dataclass(frozen=True)
class RetrievalMetrics:
    mode: str
    precision_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    p50_latency_ms: float
    p95_latency_ms: float


@dataclass(frozen=True)
class ComprehensiveBenchmarkReport:
    total_files: int
    total_text_ocr_chunks: int
    total_visual_images: int
    rss_before_mb: float
    rss_after_models_mb: float
    rss_peak_mb: float
    cold_index_elapsed_s: float
    cold_index_files_per_sec: float
    cold_index_chunks_per_sec: float
    incremental_unchanged_elapsed_s: float
    incremental_unchanged_files_per_sec: float
    incremental_delta_elapsed_s: float
    incremental_correct: bool
    semantic_metrics: RetrievalMetrics
    hybrid_metrics: RetrievalMetrics
    keyword_p50_ms: float
    visual_p50_ms: float
    visual_recall_at_5: float
    multimodal_p50_ms: float


def _rss_mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024 * 1024)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _make_pdf_bytes(title: str, body: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), f"{title}\n\n{body}")
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(heading: str, body: str) -> bytes:
    doc = Document()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_screenshot_png(lines: list[str]) -> bytes:
    img = Image.new("RGB", (900, 260), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for line in lines:
        draw.text((30, y), line, fill=(0, 0, 0))
        y += 45
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_visual_png(bg: tuple[int, int, int], shape_color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (240, 180), color=bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 30, 180, 150), fill=shape_color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_representative_corpus(root: Path) -> None:
    files: dict[str, bytes] = {
        "src/oauth_client.py": (
            '"""OAuth2 PKCE token refresh client."""\n\n'
            "def refresh_access_token(refresh_token: str, client_id: str) -> dict:\n"
            "    return {'grant_type': 'refresh_token', 'token': refresh_token, 'client_id': client_id}\n"
        ).encode("utf-8"),
        "src/rate_limiter.py": (
            '"""Token bucket rate limiter for API gateway."""\n\n'
            "def allow_request(bucket_tokens: int, cost: int = 1) -> bool:\n"
            "    return bucket_tokens >= cost\n"
        ).encode("utf-8"),
        "src/invoice_calculator.ts": (
            "// Subscription proration calculator\n"
            "export function calculateProratedAmount(cents: number, remaining: number, total: number): number {\n"
            "  return Math.round((cents * remaining) / total);\n"
            "}\n"
        ).encode("utf-8"),
        "db/migrations.sql": (
            "CREATE TABLE IF NOT EXISTS user_accounts (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL);\n"
            "CREATE INDEX IF NOT EXISTS idx_user_email ON user_accounts(email);\n"
        ).encode("utf-8"),
        "docs/security_runbook.md": (
            "# Security Incident Runbook\n\n"
            "If an API key is compromised, revoke the credential immediately and rotate vault secrets.\n"
        ).encode("utf-8"),
        "docs/architecture_overview.md": (
            "# RecallX Architecture\n\n"
            "Local hybrid search combines ChromaDB semantic vectors with SQLite FTS5 keyword matching.\n"
        ).encode("utf-8"),
        "docs/deployment_spec.docx": _make_docx_bytes(
            "Windows Packaging Specification",
            "RecallX persists SQLite and ChromaDB data in RECALLX_DATA_DIR outside the installation folder.",
        ),
        "docs/incident_report.pdf": _make_pdf_bytes(
            "Postmortem Incident 402",
            "Root cause: webhook signature verification timeout during peak traffic spike.",
        ),
        "docs/quarterly_metrics.pdf": _make_pdf_bytes(
            "Q4 Latency Report",
            "P95 query latency dropped below 40ms after model caching and SQLite WAL optimization.",
        ),
        "screenshots/error_dialog.png": _make_screenshot_png([
            "ALERT: GATEWAY_TIMEOUT_504",
            "Service payment-gateway failed health check",
        ]),
        "images/red_circle.png": _make_visual_png((255, 255, 255), (220, 30, 30)),
        "images/blue_circle.png": _make_visual_png((245, 245, 255), (25, 80, 225)),
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


BENCHMARK_QUERIES: tuple[EvaluationQuery, ...] = (
    EvaluationQuery("code", "hybrid", "refresh_access_token", ("BenchProj/src/oauth_client.py",)),
    EvaluationQuery("code", "hybrid", "calculateProratedAmount", ("BenchProj/src/invoice_calculator.ts",)),
    EvaluationQuery("code", "hybrid", "token bucket throttling", ("BenchProj/src/rate_limiter.py",)),
    EvaluationQuery("code", "hybrid", "idx_user_email", ("BenchProj/db/migrations.sql",)),
    EvaluationQuery("docs", "hybrid", "compromised API key rotation", ("BenchProj/docs/security_runbook.md",)),
    EvaluationQuery("docs", "hybrid", "RECALLX_DATA_DIR", ("BenchProj/docs/deployment_spec.docx",)),
    EvaluationQuery("pdf", "hybrid", "webhook signature verification timeout", ("BenchProj/docs/incident_report.pdf",)),
    EvaluationQuery("pdf", "hybrid", "P95 query latency WAL", ("BenchProj/docs/quarterly_metrics.pdf",)),
    EvaluationQuery("ocr", "hybrid", "GATEWAY_TIMEOUT_504", ("BenchProj/screenshots/error_dialog.png",)),
    EvaluationQuery("docs", "hybrid", "ChromaDB semantic vectors FTS5", ("BenchProj/docs/architecture_overview.md",)),
)


def run_comprehensive_benchmark(*, local_files_only: bool = True) -> ComprehensiveBenchmarkReport:
    proc = psutil.Process(os.getpid())
    rss_before = _rss_mb(proc)

    embedder = TextEmbedder(local_files_only=local_files_only)
    clip = ClipEmbedder(local_files_only=local_files_only)
    rss_after_models = _rss_mb(proc)

    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        corpus = base / "BenchProj"
        corpus.mkdir()
        _build_representative_corpus(corpus)

        catalog = MetadataStore(base / "catalog.sqlite3")
        keywords = KeywordChunkStore(base / "catalog.sqlite3")
        with closing(TextChunkStore(base / "chroma")) as vectors:
            visual_store = VisualImageStore(client=vectors._client)

            # 1. Cold full multimodal index
            t0 = time.perf_counter()
            dir_id = index_directory(
                corpus,
                catalog,
                embedder,
                vectors,
                project="BenchProj",
                keywords=keywords,
                clip_embedder=clip,
                visual_store=visual_store,
                batch_size=32,
            )
            cold_elapsed = max(1e-6, time.perf_counter() - t0)
            rss_peak = max(rss_after_models, _rss_mb(proc))
            total_files = len(catalog.files(dir_id))
            total_chunks = vectors.count()
            total_visual = visual_store.count()

            # 2. Incremental unchanged re-scan
            t0 = time.perf_counter()
            index_directory(
                corpus,
                catalog,
                embedder,
                vectors,
                project="BenchProj",
                keywords=keywords,
                clip_embedder=clip,
                visual_store=visual_store,
                batch_size=32,
            )
            inc_unchanged_elapsed = max(1e-6, time.perf_counter() - t0)

            # 3. Semantic-only vs Hybrid evaluation & latency
            def evaluate_mode(mode: str) -> RetrievalMetrics:
                p5s, r5s, mrrs, ndcgs, times = [], [], [], [], []
                for spec in BENCHMARK_QUERIES:
                    req = SearchRequest(query=spec.query, limit=5)
                    t_q = time.perf_counter()
                    if mode == "semantic_only":
                        resp = search_files(req, lambda: embedder, catalog, vectors)
                    else:
                        resp = hybrid_search_files(req, lambda: embedder, catalog, vectors, keywords)
                    times.append((time.perf_counter() - t_q) * 1000.0)
                    retrieved = tuple(f"{h.project}/{Path(h.relative_path).as_posix()}" for h in resp.results)
                    p5, r5, rr, ndcg5 = _compute_metrics(retrieved, spec.expected, k=5)
                    p5s.append(p5)
                    r5s.append(r5)
                    mrrs.append(rr)
                    ndcgs.append(ndcg5)
                return RetrievalMetrics(
                    mode=mode,
                    precision_at_5=statistics.fmean(p5s),
                    recall_at_5=statistics.fmean(r5s),
                    mrr=statistics.fmean(mrrs),
                    ndcg_at_5=statistics.fmean(ndcgs),
                    p50_latency_ms=statistics.median(times),
                    p95_latency_ms=_percentile(times, 95.0),
                )

            sem_metrics = evaluate_mode("semantic_only")
            hyb_metrics = evaluate_mode("hybrid_rrf")

            # Keyword latency
            kw_times = []
            for spec in BENCHMARK_QUERIES:
                t_k = time.perf_counter()
                keyword_search_files(SearchRequest(query=spec.query, limit=5), catalog, keywords)
                kw_times.append((time.perf_counter() - t_k) * 1000.0)

            # Visual CLIP accuracy & latency
            vis_times = []
            vis_recalls = []
            for q, expected_rel in (("bright red circle", "images/red_circle.png"), ("blue circle", "images/blue_circle.png")):
                t_v = time.perf_counter()
                v_resp = search_images(VisualSearchRequest(query=q, limit=5), lambda: clip, catalog, visual_store)
                vis_times.append((time.perf_counter() - t_v) * 1000.0)
                vis_paths = [Path(r.relative_path).as_posix() for r in v_resp.results]
                vis_recalls.append(1.0 if expected_rel in vis_paths else 0.0)

            # Multimodal unified search latency
            mm_times = []
            for q in ("oauth token refresh", "GATEWAY_TIMEOUT_504", "red circle"):
                t_m = time.perf_counter()
                search_multimodal(
                    MultimodalSearchRequest(query=q, limit=5),
                    lambda: embedder,
                    lambda: clip,
                    catalog,
                    vectors,
                    visual_store,
                    keywords=keywords,
                )
                mm_times.append((time.perf_counter() - t_m) * 1000.0)

            # 4. Incremental delta correctness (1 new, 1 modified, 1 deleted)
            (corpus / "src/new_helper.py").write_text("def brand_new_helper(): return 42\n", encoding="utf-8")
            (corpus / "docs/security_runbook.md").write_text(
                "# Updated Security Runbook\n\nRotate rotated_vault_secret_v2 immediately.\n", encoding="utf-8"
            )
            (corpus / "images/blue_circle.png").unlink()

            t0 = time.perf_counter()
            index_directory(
                corpus,
                catalog,
                embedder,
                vectors,
                project="BenchProj",
                keywords=keywords,
                clip_embedder=clip,
                visual_store=visual_store,
                batch_size=32,
            )
            inc_delta_elapsed = max(1e-6, time.perf_counter() - t0)

            rows_by_rel = {Path(r["relative_path"]).as_posix(): r for r in catalog.files(dir_id)}
            new_ok = rows_by_rel["src/new_helper.py"]["status"] == "indexed"
            mod_ok = bool(keywords.search("rotated_vault_secret_v2")) and not keywords.search("compromised")
            del_row = rows_by_rel["images/blue_circle.png"]
            del_ok = del_row["status"] == "removed" and visual_store.get(del_row["id"]) is None
            incremental_correct = bool(new_ok and mod_ok and del_ok)

    return ComprehensiveBenchmarkReport(
        total_files=total_files,
        total_text_ocr_chunks=total_chunks,
        total_visual_images=total_visual,
        rss_before_mb=rss_before,
        rss_after_models_mb=rss_after_models,
        rss_peak_mb=rss_peak,
        cold_index_elapsed_s=cold_elapsed,
        cold_index_files_per_sec=total_files / cold_elapsed,
        cold_index_chunks_per_sec=total_chunks / cold_elapsed,
        incremental_unchanged_elapsed_s=inc_unchanged_elapsed,
        incremental_unchanged_files_per_sec=total_files / inc_unchanged_elapsed,
        incremental_delta_elapsed_s=inc_delta_elapsed,
        incremental_correct=incremental_correct,
        semantic_metrics=sem_metrics,
        hybrid_metrics=hyb_metrics,
        keyword_p50_ms=statistics.median(kw_times),
        visual_p50_ms=statistics.median(vis_times),
        visual_recall_at_5=statistics.fmean(vis_recalls),
        multimodal_p50_ms=statistics.median(mm_times),
    )


def format_comprehensive_report(report: ComprehensiveBenchmarkReport) -> str:
    return "\n".join([
        "RecallX Comprehensive Multimodal Benchmark",
        "=" * 64,
        f"Corpus: {report.total_files} files ({report.total_text_ocr_chunks} text/OCR chunks, {report.total_visual_images} visual images)",
        f"RAM RSS: before={report.rss_before_mb:.1f} MB, after_models={report.rss_after_models_mb:.1f} MB, peak={report.rss_peak_mb:.1f} MB",
        f"Cold multimodal index:      {report.cold_index_elapsed_s:.2f}s ({report.cold_index_files_per_sec:.2f} files/s, {report.cold_index_chunks_per_sec:.2f} chunks/s)",
        f"Incremental unchanged scan: {report.incremental_unchanged_elapsed_s:.3f}s ({report.incremental_unchanged_files_per_sec:.2f} files/s)",
        f"Incremental delta update:   {report.incremental_delta_elapsed_s:.3f}s (correct={report.incremental_correct})",
        "-" * 64,
        f"{'Mode':<16} {'P@5':>8} {'R@5':>8} {'MRR':>8} {'NDCG@5':>8} {'p50(ms)':>10} {'p95(ms)':>10}",
        f"{report.semantic_metrics.mode:<16} {report.semantic_metrics.precision_at_5:>8.3f} {report.semantic_metrics.recall_at_5:>8.3f} {report.semantic_metrics.mrr:>8.3f} {report.semantic_metrics.ndcg_at_5:>8.3f} {report.semantic_metrics.p50_latency_ms:>10.2f} {report.semantic_metrics.p95_latency_ms:>10.2f}",
        f"{report.hybrid_metrics.mode:<16} {report.hybrid_metrics.precision_at_5:>8.3f} {report.hybrid_metrics.recall_at_5:>8.3f} {report.hybrid_metrics.mrr:>8.3f} {report.hybrid_metrics.ndcg_at_5:>8.3f} {report.hybrid_metrics.p50_latency_ms:>10.2f} {report.hybrid_metrics.p95_latency_ms:>10.2f}",
        "-" * 64,
        f"Keyword FTS5 p50: {report.keyword_p50_ms:.2f} ms | Visual CLIP p50: {report.visual_p50_ms:.2f} ms (R@5={report.visual_recall_at_5:.3f}) | Multimodal p50: {report.multimodal_p50_ms:.2f} ms",
    ])


if __name__ == "__main__":
    print(format_comprehensive_report(run_comprehensive_benchmark(local_files_only=True)))
