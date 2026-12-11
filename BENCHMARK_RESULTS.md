# RecallX Benchmark Results & Bottleneck Analysis

## 1. Comprehensive Multimodal Benchmark (`backend/benchmark_suite.py`)
Run with live local models (`RECALLX_TEST_MODEL=1`: `all-MiniLM-L6-v2`, `clip-ViT-B-32`, `PP-OCRv6_medium_det`/`rec`) on a 12-file multimodal corpus (Python, TypeScript, SQL, Markdown, DOCX, 2 PDFs, 1 OCR screenshot, 2 visual images):

- **Corpus**: `12` files (`12` text/OCR chunks, `3` visual images)
- **RAM Consumption**:
  - Before models: `489.2 MB`
  - After MiniLM + CLIP loaded: `522.1 MB` (`0.00 MB` delta on subsequent instantiations via singleton model cache)
  - Peak RSS during multimodal indexing (with PaddleOCR): `1375.2 MB`
- **Indexing Throughput**:
  - Cold full multimodal index: `41.34s` (`0.29 files/s`, `0.29 chunks/s`)
  - Incremental unchanged scan: `11.093s` (`1.08 files/s`)
  - Incremental delta update (1 new, 1 modified, 1 deleted): `13.156s` (`incremental_correct=True`)
- **Retrieval Quality & Latency**:

| Mode | P@5 | R@5 | MRR | NDCG@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `semantic_only` | 0.200 | 1.000 | 1.000 | 1.000 | 105.33 | 136.32 |
| `hybrid_rrf` | 0.200 | 1.000 | 1.000 | 1.000 | 69.46 | 77.19 |

- **Additional Lane Latencies**:
  - Keyword FTS5 `p50`: `23.92 ms`
  - Visual CLIP `p50`: `210.73 ms` (`R@5 = 1.000`)
  - Unified Multimodal `p50`: `221.47 ms`

## 2. Throughput & Caching Benchmark (`backend/benchmark.py`, 20 text files)
- **Unbatched indexing (`batch_size=1`)**: `8.38 files/s`
- **Batched indexing (`batch_size=32`)**: `29.14 files/s` (`29.14 chunks/s`, `387.0%` multi-core CPU utilization — **3.48x faster**)
- **Incremental unchanged scan**: `61.69 files/s`
- **Query latency**: Semantic `p50/p95 = 32.14 / 36.06 ms`, Keyword `p50 = 12.29 ms`, Hybrid `p50 = 35.05 ms`, Cached repeat query `p50 = 25.13 ms`

## 3. Retrieval Quality Comparisons (`backend/evaluate.py`)
- **40-query Semantic vs Hybrid suite**:
  - `semantic_only`: `P@5 = 0.338, R@5 = 1.000, MRR = 0.975, NDCG@5 = 0.982`
  - `hybrid_rrf`: `P@5 = 0.338, R@5 = 1.000, MRR = 0.988, NDCG@5 = 0.991`
- **8-query Ranking Before vs After suite** (metadata weighting, diversity penalty, duplicate suppression, relevance thresholds):
  - `before_baseline`: `P@5 = 0.225, R@5 = 1.000, MRR = 0.615, NDCG@5 = 0.693`
  - `after_improved`: `P@5 = 0.552, R@5 = 1.000, MRR = 0.750, NDCG@5 = 0.815`

## 4. Identified Bottlenecks & Fixes Applied
1. **Spurious OCR backfill on pure-visual images (Fixed)**: Images without OCR text had 0 rows in `chunk_fts`/`image_ocr`, causing `_index_file` to re-run PaddleOCR on every incremental scan. Fixed in `backend/app/indexing.py` by checking `ocr_documents` membership before backfilling text/FTS for images.
2. **Repeated model loading (Fixed)**: Added process-wide singleton caches in `embeddings.py` and `clip_embeddings.py` (`0.00 MB` RAM delta on subsequent instantiations) plus bounded query embedding caches.
3. **Unbatched per-file embedding & SQLite commits (Fixed)**: Added `batch_size=32` chunk batching in `index_directory()` and WAL/cache SQLite PRAGMA tuning (`3.48x` indexing speedup on text files).
4. **Remaining primary bottleneck**: PaddleOCR model initialization and CPU inference (`~853 MB` RSS spike and multi-second latency per image/scanned PDF page) remains the dominant cost during cold multimodal indexing.
