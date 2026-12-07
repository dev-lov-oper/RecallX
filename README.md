# RecallX
A local-first AI-powered search engine that helps you find information across your computer's files using natural language. Search inside documents, codebases, images, screenshots, and scanned PDFs using semantic search, OCR, and visual embeddings.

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
