# RecallX
A local-first AI-powered search engine that helps you find information across your computer's files using natural language. Search inside documents, codebases, images, screenshots, and scanned PDFs using semantic search, OCR, and visual embeddings.

## Run the indexing pipeline

From the project root, use the backend virtual environment to index a selected directory.
This example uses PowerShell.

```powershell
.\.venv\Scripts\python.exe -m backend.index "C:\Projects\MyNotes" --project "MyNotes" --data-dir ".\data"
```

Pass multiple directories to index several projects in one run, or call `POST /projects/index`
with `{"path": "C:\\Projects\\MyNotes", "project": "MyNotes"}` via the API.
Add `--offline` to use the cached embedding model. Reuse the same data directory
for incremental indexing. Progress shows completed and total file operations,
the current relative path, and its outcome. The total includes removal of stale
files. A file error is recorded in SQLite and the run continues with the next file.
The command exits with code 0 for success, 1 for indexing errors, and 130 for interruption.

## Search an index

Start the API from the project root. Set `RECALLX_DATA_DIR` to the same directory
used with the indexer's `--data-dir`. Both default to `data`.

```powershell
$env:RECALLX_DATA_DIR = ".\data"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, send a natural-language query to `POST /search` or `GET /search`.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search -ContentType application/json -Body '{"query":"How do I recover my account?","limit":5,"offset":0}'
```

The `results` array contains one entry per matching chunk, ordered by descending
cosine similarity. Each entry includes the absolute and relative file paths, a
contextual `snippet` (default 320 chars, configurable via `snippet_length`),
`highlighted_snippet` with `<mark>` term highlights, `highlights` character spans,
snippet character offsets (`snippet_start_char`, `snippet_end_char`), the score,
file and directory IDs, file kind and extension, modification time in nanoseconds,
chunk number, and the full chunk's character offsets. Multiple chunks can match from one file. `limit` defaults to 5
(1–100) and `offset` defaults to 0 for pagination (`GET /search` also returns
`limit`, `offset`, and `has_more`). Optional filters restrict search by `project`
(directory ID, project name, or root path), `directory` (relative subfolder or
absolute path), `category` (`text` or `source`), `extension` (e.g., `.py` or
`md`), `file_type` (combined kind/extension), and `modified_after` /
`modified_before` (ISO-8601 date/datetime strings or nanosecond timestamps);
omitting filters searches across all indexed projects. Use `POST /search/files` or `GET /search/files` to deduplicate snippets,
group matching chunks per file, and rank files using configurable scoring
(`ranking_strategy`: `boosted_max`, `max`, or `average`; `min_score`; and
`max_chunks_per_file`). Use `POST /search/keyword`, `GET /search/keyword`,
`POST /search/keyword/files`, or `GET /search/keyword/files` for exact SQLite FTS5
keyword search across identifiers, function names, filenames, and technical terms
without invoking vector search or embeddings. Use `POST /search/hybrid`,
`GET /search/hybrid`, `POST /search/hybrid/files`, or `GET /search/hybrid/files`
to combine semantic and keyword retrieval using `fusion_strategy` (`rrf` or
`weighted_score`), `rrf_k`, `semantic_weight`, and `keyword_weight`. Completed
searches are stored locally in SQLite: use `GET /history`, `POST /history/{id}/run`,
`DELETE /history/{id}`, and `DELETE /history` to inspect, re-run, or clear recent
history; `POST /queries`, `GET /queries`, `POST /queries/{id}/run`, and
`DELETE /queries/{id}` to manage named reusable queries; and `GET /suggestions`
for prefix-based query, filename, and identifier suggestions. Use
`GET /files/{file_id}` and `GET /files/{file_id}/preview` to retrieve validated
original file metadata, `file_uri`, line numbers, and bounded content previews
for indexed files without exposing arbitrary filesystem access. `GET /projects` lists indexed projects and file counts, and `GET /health` reports
service readiness. An empty index returns an empty array.
Search uses the cached indexing model and checks file eligibility in SQLite.

## Text embeddings

Install the backend dependencies with `python -m pip install -r requirements.txt`.
Create one `TextEmbedder` for the backend and reuse it for indexing and search.
The first initialization downloads the pinned MiniLM weights. Once cached, use
`TextEmbedder(local_files_only=True)` to initialize offline. Inference runs on the CPU.

```python
from backend.app.embeddings import TextEmbedder

embedder = TextEmbedder(batch_size=32)
for item in embedder.embed_chunks(chunks):  # chunks is the iterator from chunk_text()
    print(item.chunk.file_id, item.chunk.chunk_number, len(item.vector))

query_vector = embedder.embed_query("Where is password recovery documented?")
```

Each vector has 384 dimensions and unit length. The model truncates individual
inputs beyond 256 word pieces, so a character-based chunk can exceed its input
window, especially for source code. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Persistent text chunks

Open the same index directory on each run to reuse the local ChromaDB collection
`text_chunks`. Supply the chunks and vectors from the embedding pipeline. Each
file needs a stable ID that is unique across projects in this index.

```python
from backend.app.vector_store import TextChunkStore

store = TextChunkStore("data/chroma")
store.upsert(embedder.embed_chunks(chunks))
hit_list = store.search(embedder.embed_query("Where is password recovery documented?"))
for hit in hit_list:
    print(hit.chunk.file.path, hit.chunk.text, hit.distance)
```

`get(file_id, chunk_number)` returns the stored chunk and vector, or `None`.
Writing the same file ID and chunk number updates that record. Use
`delete(file_id, chunk_number)` to remove one chunk or `delete_file(file_id)`
to remove all chunks for a file. Upsert accepts partial batches, so an indexing
caller must explicitly remove obsolete chunk numbers when a file shrinks.

## SQLite indexing catalog

`index_directory` refreshes one explicitly selected directory. Open the same catalog
and Chroma directory together on subsequent runs.

```python
from backend.app.embeddings import TextEmbedder
from backend.app.indexing import index_directory
from backend.app.metadata import MetadataStore
from backend.app.vector_store import TextChunkStore

catalog = MetadataStore("data/catalog.sqlite3")
vectors = TextChunkStore("data/chroma")
try:
    directory_id = index_directory(selected_absolute_path, catalog, TextEmbedder(), vectors)
    for file in catalog.files(directory_id):
        print(file["relative_path"], file["status"], file["error"])
finally:
    vectors.close()
```

SQLite owns file IDs, paths, byte sizes, nanosecond modification times, SHA-256
hashes, indexing status and errors. Chroma holds vectors and chunk snapshots.
Use `catalog.get_file(hit.chunk.file_id)` to check a hit's current file state.
The catalog assigns new IDs to files on first discovery. Existing vectors written
directly through the low-level store keep their original IDs and remain unmanaged.

Rescans hash the exact source bytes used for extraction. Unchanged indexed files
skip embedding. Changed files replace their chunks under the same ID. A complete
scan removes vectors for files no longer discovered and retains their catalog rows.
Failed and interrupted writes are retried on the next scan. A directory-level
discovery error is recorded and raised before any missing-file reconciliation.

## Search Evaluation

Run the 40-query multi-project evaluation suite (`semantic`, `keyword`, `code`, and
`filtered` queries across three indexed projects) with cached MiniLM weights:

```powershell
.\.venv\Scripts\python.exe -m backend.evaluate
```

### Measured Results

Adding sub-token extraction (`symbols` column in FTS5 with lower BM25 weight `0.5`
and CamelCase phrase matching in `build_fts_query`) resolved partial identifier and
filename-stem misses (`StripeSignature`, `Prorated`, `backup`) while preserving
exact `snake_case` identifier matching:

| Category | Queries | Precision@5 | Recall@5 | MRR | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `semantic` | 10 | 0.200 | 1.000 | 0.950 | 0.963 |
| `keyword` (before -> after fix) | 13 | 0.769 -> 1.000 | 0.769 -> 1.000 | 0.769 -> 1.000 | 0.769 -> 1.000 |
| `code` | 9 | 0.748 | 1.000 | 1.000 | 1.000 |
| `filtered` | 8 | 0.633 | 1.000 | 1.000 | 1.000 |
| **Overall** (before -> after fix) | **40** | **0.595 -> 0.670** | **0.925 -> 1.000** | **0.912 -> 0.988** | **0.916 -> 0.991** |

Note: For single-target semantic queries returning 5 results, maximum Precision@5 is
`0.200` (`1/5`), whereas `Recall@5`, `MRR`, and `NDCG@5` measure top-5 coverage and
ranking order.
