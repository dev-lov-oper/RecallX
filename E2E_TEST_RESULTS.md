# RecallX End-to-End Test Results

## Summary

- **Frontend build (`npm run build` / `tsc --noEmit && vite build`)**: Passed
- **Electron + FastAPI E2E Suite (`e2e_verify.cjs`)**: **13 / 13 passed** (`EXIT_CODE=0`)
- **Backend Unit Tests (`.venv\Scripts\python.exe -m unittest discover -s backend/tests -v`)**: **73 passed, 14 skipped** (requiring uncached weights at test time), **1 pre-existing error** (detailed below)

---

## Electron + FastAPI E2E Checks (13 / 13 Passed)

| Check | Result | Details |
| --- | --- | --- |
| Sample fixtures created | Pass | Markdown (`auth_notes.md`), Python (`stripe_webhook.py`), and PNG (`invoice_banner.png`) |
| Electron window & security defaults | Pass | `contextIsolation: true`, `nodeIntegration: false`, `window.require === undefined`, `window.process === undefined`, `window.recallx.isElectron === true` |
| DirectoryStore persistence & authorization | Pass | Persists authorized folder to disk, reloads cleanly, rejects unauthorized outside paths |
| FastAPI auto-start via `BackendManager` | Pass | Spawned `.venv\Scripts\python.exe` `uvicorn`, reached `state=online` |
| Directory indexing (`POST /projects/index`) | Pass | `HTTP 200`, `indexed_files=3`, `errors=0` (Markdown, Python, and PNG image) |
| Semantic search (`POST /search`) | Pass | Returned 3 results including `auth_notes.md` |
| Hybrid search & filters (`POST /search/hybrid`) | Pass | Filtered by `project`, `directory`, `category`, and `extension` (`results=1`, `.py`) |
| File preview (`GET /files/{id}/preview`) | Pass | Returned contextual snippet and line range (`lines=1-3`) |
| Multimodal / OCR search (`POST /search/multimodal`) | Pass | Returned 3 results |
| CLIP visual image search (`POST /search/images`) | Pass | Returned 1 visual match (`invoice_banner.png`) |
| Backend error handling | Pass | Empty query returned `HTTP 422`; missing file preview returned `HTTP 404` |
| FastAPI graceful shutdown | Pass | `backendManager.stop()` terminated backend; `/health` unreachable afterward |
| Startup failure handling | Pass | Missing `RECALLX_PYTHON` transitioned immediately to `state=error` |

---

## Integration Issues Found & Fixed

1. **Python 3.12 compatibility in `backend/app/scanner.py`**
   - `paddlepaddle==3.3.1` in `requirements.txt` has no Python 3.14 wheel, requiring a Python 3.12 `.venv`.
   - `backend/app/scanner.py` called `os.path.isreserved(part)` (added in Python 3.13), which raised `AttributeError` on Python 3.12.
   - **Fix**: Added `_is_reserved_windows_name(part)` fallback in `backend/app/scanner.py` so both Python 3.12 and 3.13+ behave identically.

2. **Explicit `RECALLX_PYTHON` & Windows shutdown handling in `electron/backendManager.cjs`**
   - `resolvePythonExecutable` previously fell back silently if `RECALLX_PYTHON` did not exist; updated to honor explicit `RECALLX_PYTHON` so misconfigured paths surface a clear `ENOENT` startup error.
   - Updated `_stopInternal()` to await `taskkill /PID <pid> /T /F` completion on Windows before resolving `stop()`.
   - Increased `STARTUP_TIMEOUT_MS` from `30000` to `60000` to accommodate cold-start imports of PyTorch, PaddleOCR, and ChromaDB on Windows.

---

## Unresolved / Pre-existing Issues

1. **ChromaDB empty `image_ocr` HNSW query in `test_phase3_validation.py`**
   - Running `test_phase3_suite_covers_all_modalities_and_separate_lanes` in `backend/tests/test_phase3_validation.py` raised:
     `chromadb.errors.InternalError: Error executing plan: Internal error: Error creating hnsw segment reader: Nothing found on disk`
     when querying an empty `image_ocr` ChromaDB collection in `backend/app/vector_store.py`.
   - Left untouched in `backend/app/vector_store.py` to avoid altering existing Phase 1–3 backend retrieval logic outside the desktop integration scope.

2. **Interactive OS file-dialog & `shell.openPath` manual smoke check**
   - Automated E2E verified `DirectoryStore` persistence, `validateAllowedFilePath` containment, and `FilePreviewModal` / API integration; interactive OS folder-picker clicks and launching the user's external default application via `shell.openPath` require manual UI interaction.

---

## Windows Packaging & Clean-Environment Installer Test (`RecallX Setup 0.1.0.exe`)

Built `release\RecallX Setup 0.1.0.exe` (`605.1 MB`) using `electron-builder` NSIS (`useZip: true`, `differentialPackage: false`, `compression: "normal"`) with bundled `python-runtime` (Python 3.12 + all 141 dependencies) and `backend/`.

Tested in an isolated Windows environment (fresh `InstallDir`, isolated `APPDATA`/`LOCALAPPDATA`/`USERPROFILE`, system Python stripped from `PATH`):

| Stage | Result | Details |
| --- | --- | --- |
| Silent NSIS installation (`/S /D=...`) | Pass | Installed `RecallX.exe`, `Uninstall RecallX.exe`, `resources\python-runtime\python.exe`, and `resources\backend\app\main.py` |
| First launch (no system Python on `PATH`) | Pass | Auto-started bundled FastAPI backend; `/health` returned `{"status":"ok","indexed_chunks":0}` |
| Indexing (`POST /projects/index`) | Pass | Indexed 2 sample files (`errors=0`) |
| Search (`POST /search/hybrid`) | Pass | Returned 2 results including `webhook.py` |
| External data persistence | Pass | Verified `chroma/` and `catalog.sqlite3` persisted under `%APPDATA%\recallx-desktop\data` outside `InstallDir` |
| Application restart | Pass | Relaunched `RecallX.exe`; `/health` reported `indexed_chunks=2` and search results persisted |
| Silent uninstallation (`/currentuser /S`) | Pass | Removed `RecallX.exe` while preserving `%APPDATA%\recallx-desktop\data` |

> **Note**: First-run cold startup of the bundled ML stack (`torch`, `transformers`, `paddlepaddle`, `paddleocr`, `chromadb`) took ~109s on Windows, so `STARTUP_TIMEOUT_MS` in `electron/backendManager.cjs` was raised to `180000` (180s) and `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` was configured.

