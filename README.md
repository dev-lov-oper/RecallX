# RecallX

Find anything inside your computer's files by describing what you remember—no exact filenames or cloud uploads required.

RecallX runs locally on your machine and lets you search across your notes, documents, and codebases using:
- **Meaning** — *"How do I reset a forgotten password?"*
- **Exact names & code** — `verifyStripeSignature`, `backup_index.sh`, `utf-8`
- **Combined (Hybrid)** — the best match across both
- **Filters** — narrow by project, folder, file type, or modification date

---

## Getting Started

### 1. Install

```powershell
python -m pip install -r requirements.txt
```

### 2. Index your folders

Point RecallX at any folder you want to search:

```powershell
python -m backend.index "C:\Projects\MyNotes" --project "MyNotes"
```

- Index multiple folders at once by listing them one after another.
- Re-run anytime to update—only new or changed files are processed.
- Add `--offline` after the first run to use the locally cached AI model without internet access.

PDFs in selected folders are indexed by physical page. PDF results include a
one-based `page_number` and `pdf_metadata` with the page count and available
document properties such as title and author. Use `"extension": ".pdf"` to
limit a search to PDFs. Blank pages retain their place in the numbering.
Scanned PDF pages without extractable native text are automatically rendered and
processed with PaddleOCR, while pages with usable native text skip OCR.
Password-protected or unreadable PDFs produce a per-file error and indexing continues.

Word (`.docx`) files are indexed in body order. Each result carries the enclosing
heading path and the paragraph, heading or table row it came from. Table and row
numbers start at one. Results also include available Word core properties, such as
title, author and modification date. Use `"extension": ".docx"` to search Word files.

Images (`.png`, `.jpg`, `.jpeg`, `.webp`) are processed with local PaddleOCR (stored in the `image_ocr` ChromaDB collection) and CLIP visual embeddings (stored in the `image_visual` ChromaDB collection with dimensions, file paths, project IDs, and SHA-256 duplicate tracking). Text inside screenshots, diagrams, and photos works with semantic, keyword, and hybrid search. Image results include `ocr_confidence`, `ocr_metadata` (image dimensions, format, confidence stats, and path), and the validated original image path. Unreadable or corrupted images record a per-file error without interrupting indexing.

### 3. Start RecallX

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Once running, open **http://127.0.0.1:8000/docs** in your browser to try every feature interactively.

*(If you passed a custom `--data-dir` when indexing, set `$env:RECALLX_DATA_DIR = ".\your-data-dir"` before starting the server.)*

---

## Everyday Examples

### Search by meaning, keyword, or both

```powershell
# Smart search (combines meaning + exact keywords)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search/hybrid `
  -ContentType application/json `
  -Body '{"query": "How do I recover my account?", "limit": 5}'
```

- Use `/search` for natural-language search, `/search/keyword` for exact code/filenames, `/search/hybrid` for both, `/search/images` for visual image search, or `/search/multimodal` to search documents, code, OCR text, and visual images together in one ranked response.
- Add `/files` (for example `/search/hybrid/files`) to group results by file instead of showing individual snippets.

### Filter your results

Narrow any search with optional fields:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search/hybrid `
  -ContentType application/json `
  -Body '{"query": "token", "project": "MyNotes", "extension": ".py", "modified_after": "2026-01-01"}'
```

Available filters: `project`, `directory`, `category` (`text`, `source`, or `image`), `extension` (e.g. `.py`, `.md`, `.png`), `modified_after`, and `modified_before`.

---

## What Else You Can Do

- **Manage projects**: View indexed folders (`GET /projects`) or index a new folder via API (`POST /projects/index`).
- **Preview matching files**: View metadata (`GET /files/{file_id}`) or read the matching lines with highlights (`GET /files/{file_id}/preview`).
- **Recent history & saved searches**: View or clear past searches (`GET /history`, `DELETE /history`), re-run them (`POST /history/{id}/run`), or save favorite searches (`POST /queries`).
- **Autocomplete suggestions**: Get instant suggestions from past searches, filenames, and code symbols (`GET /suggestions?q=auth`).

---

## Privacy & Local Storage

- Everything runs locally on your CPU—your files and queries never leave your computer.
- Hidden folders (`.git`, `.venv`), build outputs (`node_modules`, `dist`, `build`), and sensitive files (`secrets`, `credentials`, `id_rsa`) are skipped automatically.
- Search and preview endpoints only access files from folders you explicitly indexed.

---

## For Developers: Tests & Search Benchmark

```powershell
# Run offline unit tests
python -m unittest discover -s backend/tests -v

# Run full test suite (uses cached MiniLM model)
$env:RECALLX_TEST_MODEL = "1"
python -m unittest discover -s backend/tests -v

# Run the 40-query search quality benchmark
python -m backend.evaluate
```

| Category | Queries | Recall@5 | MRR | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| Semantic | 10 | 1.000 | 0.950 | 0.963 |
| Exact keyword | 13 | 1.000 | 1.000 | 1.000 |
| Code search | 9 | 1.000 | 1.000 | 1.000 |
| Filtered search | 8 | 1.000 | 1.000 | 1.000 |
| **Overall** | **40** | **1.000** | **0.988** | **0.991** |
