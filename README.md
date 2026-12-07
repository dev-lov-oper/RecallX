# RecallX
A local-first AI-powered search engine that helps you find information across your computer's files using natural language. Search inside documents, codebases, images, screenshots, and scanned PDFs using semantic search, OCR, and visual embeddings.

## Run the indexing pipeline

From the project root, use the backend virtual environment to index a selected directory.
This example uses PowerShell.

```powershell
.\.venv\Scripts\python.exe -m backend.index "C:\Projects\MyNotes" --data-dir ".\data"
```

Add `--offline` to use the cached embedding model. Reuse the same data directory
for incremental indexing. Progress shows completed and total file operations,
the current relative path, and its outcome. The total includes removal of stale
files. A file error is recorded in SQLite and the run continues with the next file.
The command exits with code 0 for success, 1 for indexing errors, and 130 for interruption.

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
