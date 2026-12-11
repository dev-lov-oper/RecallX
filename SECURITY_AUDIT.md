# RecallX Privacy & Security Audit

## 1. Local-Only Processing & Model Downloads
- **Loopback-only backend**: `electron/backendManager.cjs` binds Uvicorn strictly to `127.0.0.1` (default port `8000`).
- **Offline model loading at runtime**: `backend/app/main.py` initializes `TextEmbedder(local_files_only=True)` and `ClipEmbedder(local_files_only=True)` so search and indexing never fetch weights over the network at runtime.
- **PaddleOCR telemetry/source check disabled**: `backend/app/ocr_extractor.py` sets `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` before importing `PaddleOCR`.

## 2. Authorized Directory Restriction & Sensitive File Exclusions
- **Explicit directory authorization**:
  - Electron `recallx:index-directory` (`electron/main.cjs`) requires the target directory to be registered in `DirectoryStore`.
  - Electron `validateAllowedFilePath()` resolves `realpath` and enforces `isPathInsideDirectory()` against authorized roots while blocking executable extensions (`BLOCKED_OPEN_EXTENSIONS`).
  - Backend `scanner.py` (`scan_directory`, `scan_file`) rejects non-absolute paths, `..` traversal, symlinks/reparse points (`_redirect`), hidden files/directories, and Windows reserved device names.
- **Sensitive file exclusions** (`backend/app/scanner.py` & `backend/app/watcher.py`):
  - Excludes dot-files/folders (`.env`, `.git`, `.ssh`, etc.), `node_modules`, `build`, `dist`, `__pycache__`, `venv`, `site-packages`, and `~$*.docx` temp lock files.
  - Excludes sensitive extensions (`.pem`, `.key`, `.p12`, `.pfx`, `.kdbx`, `.keystore`, `.jks`, `.ppk`, `.ovpn`, `.env`, `.crt`, `.der`, `.csr`, `.tfstate`, `.tfstate.backup`), SSH keys (`id_rsa*`, `id_dsa*`, `id_ecdsa*`, `id_ed25519*`), and credential/secret filename stems/suffixes (`secrets`, `credentials`, `api_key`, `private_key`, `*_secret`, etc.).

## 3. Electron IPC & Backend API Validation
- **Renderer isolation** (`electron/main.cjs`, `electron/preload.cjs`): `contextIsolation: true`, `nodeIntegration: false`, `sandbox: true`, `webSecurity: true`, `allowRunningInsecureContent: false`, and `setWindowOpenHandler` / `will-navigate` guards.
- **Sender & route allowlisting**: All `ipcMain.handle` routes call `assertTrustedSender(event)` (using strict URL `origin` equality for `DEV_SERVER_URL`), and `recallx:api-request` enforces `ALLOWED_API_METHODS`, `ALLOWED_API_PATH_PATTERNS`, and rejects control characters, `#`, and `%2e%2e` encoded traversal.
- **Backend validation** (`backend/app/main.py`, `backend/app/files.py`): Validates `file_id` (`validate_file_id`), `job_id` (`^[A-Za-z0-9_-]+$`), and directory paths (`is_absolute()`, no `..`, not a symlink).

## 4. Temporary Files, Logs, Database Storage & File Permissions
- **No plaintext extraction temp files**: PDF, DOCX, OCR, and CLIP processing operate in-memory on byte buffers (`BytesIO` / `fitz.open(stream=...)` / `PIL.Image`).
- **Logs**: `electron/backendManager.cjs` retains at most `MAX_LOG_LINES = 50` process log lines in memory and does not log document contents.
- **Database storage & permissions**: SQLite (`catalog.sqlite3`) and ChromaDB (`chroma/`) persist in `RECALLX_DATA_DIR` outside the install directory; on POSIX systems, `MetadataStore` applies `0o600` permissions to the SQLite database file.

## 5. Remaining Limitations
1. **Unencrypted local data at rest**: SQLite (`catalog.sqlite3`, `chunk_fts`, `search_history`) and ChromaDB vector/document stores are stored unencrypted in the user's data directory and rely on OS user-account file permissions.
2. **Unauthenticated loopback HTTP**: The local FastAPI server on `127.0.0.1` does not require a per-session bearer token, so other processes running under the same local OS user could access the loopback API while RecallX is running.
3. **Renderer CSP `'unsafe-inline'` for styles**: `electron/main.cjs` sets `style-src 'self' 'unsafe-inline'` in production CSP to support React/Vite inline styles (`script-src 'self'` remains strict).
4. **Initial model cache population**: If MiniLM, CLIP, or PaddleOCR weights are not pre-bundled or pre-cached on the machine, an initial online download step is required before offline `local_files_only=True` execution succeeds.
