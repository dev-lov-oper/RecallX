# RecallX

A local-first AI search engine for searching across your computer's documents and codebases using natural-language queries, exact keyword search, and hybrid ranking.

---

## Quick Start

### 1. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

The first indexing or search run caches the CPU embedding model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 384 dimensions). Pass `--offline` (CLI) or ensure cached weights exist when running offline.

### 2. Index a directory

```powershell
python -m backend.index "C:\Projects\MyNotes" --project "MyNotes" --data-dir ".\data"
```

- Pass multiple directory paths to index several projects in one run.
- Add `--offline` to use cached model weights only.
- Re-run against the same `--data-dir` for incremental indexing (unchanged files skip re-embedding; modified/removed files update SQLite, ChromaDB, and SQLite FTS5).
- Exit codes: `0` success, `1` indexing errors, `130` interrupted.

### 3. Start the FastAPI server

Set `RECALLX_DATA_DIR` to the same directory used with `--data-dir` (both default to `data`):

```powershell
$env:RECALLX_DATA_DIR = ".\data"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 4. Run a search

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search/hybrid `
  -ContentType application/json `
  -Body '{"query":"How do I recover my account?","limit":5}'
```

---

## API Endpoints

### Search

| Endpoint | Methods | Description |
| --- | --- | --- |
| `/search` | `POST`, `GET` | Semantic vector search returning ranked chunks (`POST` returns `{results}`; `GET` adds `limit`, `offset`, `has_more`). |
| `/search/files` | `POST`, `GET` | Semantic search deduplicated and grouped by file with file relevance scores. |
| `/search/keyword` | `POST`, `GET` | Exact SQLite FTS5 keyword search (identifiers, function names, filenames, technical terms) without embeddings or ChromaDB. |
| `/search/keyword/files` | `POST`, `GET` | Exact keyword search grouped by file. |
| `/search/hybrid` | `POST`, `GET` | Combines semantic vector search and SQLite FTS5 keyword search via Reciprocal Rank Fusion (`rrf`) or `weighted_score`. |
| `/search/hybrid/files` | `POST`, `GET` | Hybrid search grouped and ranked by file. |

**Common request options** (`POST` JSON or `GET` query params):

- **Pagination & snippets**: `limit` (`1–100`, default `5`), `offset` (`0–100000`, default `0`), `snippet_length` (`40–1000`, default `320`).
- **Filters**: `project` (directory ID, project name, or root path), `directory` (relative subfolder or absolute path), `category` (`text` or `source`), `extension` (e.g. `.py` or `md`), `file_type` (combined kind/extension), `modified_after`, `modified_before` (ISO-8601 date/datetime or nanosecond timestamp). Omitting filters searches all indexed projects.
- **Ranking & fusion**: `group_by_file` (`bool`), `max_chunks_per_file` (`1–100`), `min_score` (`-1.0` to `1.0`), `ranking_strategy` (`max`, `boosted_max`, `average`), `fusion_strategy` (`rrf`, `weighted_score`), `rrf_k` (`1–1000`, default `60`), `semantic_weight`, `keyword_weight`.

Each match returns source metadata (`file_id`, `directory_id`, `project`, `path`, `relative_path`, `kind`, `extension`, `modified_ns`, `chunk_number`, `start_char`, `end_char`), contextual snippet fields (`snippet`, `highlighted_snippet` with `<mark>` tags, `highlights` character spans, `snippet_start_char`, `snippet_end_char`), and `score`.

### Projects & Indexing

| Endpoint | Method | Description |
| --- | --- | --- |
| `/projects` | `GET` | List indexed projects, statuses, and indexed file counts. |
| `/projects/{directory_id}` | `GET` | Get details for one indexed project. |
| `/projects/index` | `POST` | Index or refresh a directory (`{"path": "...", "project": "..."}`). |
| `/health` | `GET` | Service readiness and indexed chunk count. |

### History, Reusable Queries & Suggestions

| Endpoint | Method | Description |
| --- | --- | --- |
| `/history` | `GET`, `DELETE` | List recent searches (`limit`, `mode`) or clear all search history. |
| `/history/{history_id}/run` | `POST` | Re-run a recent search (with optional `limit`/`offset` overrides). |
| `/history/{history_id}` | `DELETE` | Remove one history entry. |
| `/queries` | `GET`, `POST` | List or save named reusable queries (`name`, `mode`, `grouped`, `request`). |
| `/queries/{query_id}` | `GET`, `DELETE` | Fetch or delete a saved query. |
| `/queries/{query_id}/run` | `POST` | Execute a saved reusable query. |
| `/suggestions` | `GET` | Prefix-based suggestions from history, saved queries, filenames, and FTS5 symbols (`q`, `limit`, optional `project`). |

### File Navigation

| Endpoint | Method | Description |
| --- | --- | --- |
| `/files/{file_id}` | `GET` | Validated metadata, `path`, and `file_uri` for an indexed file (never exposes arbitrary paths). |
| `/files/{file_id}/preview` | `GET` | Bounded content preview with 1-based line numbers and optional `chunk_number`, `start_char`/`end_char`, or `query` highlighting. |

---

## Architecture Overview

- **Scanner & Extractors** ([scanner.py](backend/app/scanner.py), [extractors.py](backend/app/extractors.py)): Safely traverses explicitly selected directories, skips hidden/excluded/private files and symlink redirects, and decodes text/source files.
- **Chunking & Embeddings** ([chunking.py](backend/app/chunking.py), [embeddings.py](backend/app/embeddings.py)): Splits text into overlapping character windows and embeds chunks/queries on CPU with pinned `all-MiniLM-L6-v2` weights.
- **Separated Storage** ([metadata.py](backend/app/metadata.py), [vector_store.py](backend/app/vector_store.py), [keyword_store.py](backend/app/keyword_store.py)):
  - **SQLite** owns project/file catalog state, SHA-256 hashes, FTS5 keyword search (`chunk_fts`), search history, and saved queries.
  - **ChromaDB** owns persistent 384-d cosine vector embeddings (`text_chunks`).

---

## Search Evaluation & Tests

Run the 40-query multi-project evaluation benchmark (requires cached MiniLM weights):

```powershell
python -m backend.evaluate
```

### Benchmark Results

| Category | Queries | Precision@5 | Recall@5 | MRR | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `semantic` | 10 | 0.200 | 1.000 | 0.950 | 0.963 |
| `keyword` (before -> after FTS5 sub-tokens) | 13 | 0.769 -> 1.000 | 0.769 -> 1.000 | 0.769 -> 1.000 | 0.769 -> 1.000 |
| `code` | 9 | 0.748 | 1.000 | 1.000 | 1.000 |
| `filtered` | 8 | 0.633 | 1.000 | 1.000 | 1.000 |
| **Overall** (before -> after fix) | **40** | **0.595 -> 0.670** | **0.925 -> 1.000** | **0.912 -> 0.988** | **0.916 -> 0.991** |

*Note: Single-target semantic queries returning 5 results have a maximum Precision@5 of `0.200` (`1/5`); `Recall@5`, `MRR`, and `NDCG@5` measure top-5 coverage and ranking quality.*

### Run Unit & Integration Tests

```powershell
# Fast offline tests (skips tests that load MiniLM weights)
python -m unittest discover -s backend/tests -v

# Full suite including live model & evaluation tests
$env:RECALLX_TEST_MODEL = "1"
python -m unittest discover -s backend/tests -v
```
