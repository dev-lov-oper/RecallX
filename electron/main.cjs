const { app, BrowserWindow, dialog, ipcMain, net, session, shell } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { BackendManager } = require('./backendManager.cjs');
const { DirectoryStore } = require('./directoryStore.cjs');

const DEV_SERVER_URL = process.env.VITE_DEV_SERVER_URL;
const backendManager = new BackendManager();
const BACKEND_BASE_URL = backendManager.baseUrl;
const MAX_PATH_LENGTH = 4096;
const MAX_DIALOG_TITLE_LENGTH = 120;

const ALLOWED_WINDOW_ACTIONS = new Set([
  'minimize',
  'maximize',
  'unmaximize',
  'toggle-maximize',
  'close',
]);

const BLOCKED_OPEN_EXTENSIONS = new Set([
  '.exe',
  '.bat',
  '.cmd',
  '.com',
  '.msi',
  '.ps1',
  '.psm1',
  '.psd1',
  '.vbs',
  '.vbe',
  '.js',
  '.jse',
  '.wsf',
  '.wsh',
  '.scr',
  '.hta',
  '.lnk',
  '.reg',
  '.dll',
  '.sys',
  '.cpl',
  '.app',
  '.command',
  '.sh',
]);

let mainWindow = null;
let isQuitting = false;
let directoryStore = null;
const selectedFolders = new Set();

function isAllowedAppUrl(targetUrl) {
  if (typeof targetUrl !== 'string' || targetUrl.length === 0) {
    return false;
  }
  if (DEV_SERVER_URL) {
    try {
      const targetOrigin = new URL(targetUrl).origin;
      const devOrigin = new URL(DEV_SERVER_URL).origin;
      if (targetOrigin === devOrigin) {
        return true;
      }
    } catch {
      return false;
    }
  }
  return targetUrl.startsWith('file://');
}

function assertTrustedSender(event) {
  const senderUrl = event?.senderFrame?.url ?? '';
  if (!isAllowedAppUrl(senderUrl)) {
    throw new Error('Untrusted IPC sender');
  }
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function normalizeForComparison(targetPath) {
  return process.platform === 'win32' ? targetPath.toLowerCase() : targetPath;
}

function isPathInsideDirectory(candidateRealPath, directoryRealPath) {
  const rel = path.relative(
    normalizeForComparison(directoryRealPath),
    normalizeForComparison(candidateRealPath),
  );
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

async function getAllowedRootDirectories() {
  const roots = new Set(selectedFolders);
  if (directoryStore) {
    for (const entry of directoryStore.list()) {
      roots.add(entry.path);
    }
  }

  try {
    const response = await net.fetch(`${BACKEND_BASE_URL}/projects`);
    if (response.ok) {
      const payload = await response.json();
      if (Array.isArray(payload?.projects)) {
        for (const project of payload.projects) {
          if (typeof project?.path === 'string' && project.path.length > 0) {
            roots.add(project.path);
          }
        }
      }
    }
  } catch {
    // Backend may be offline; fall back to user-selected folders only.
  }

  const resolvedRoots = [];
  for (const root of roots) {
    try {
      const realRoot = await fs.promises.realpath(root);
      resolvedRoots.push(realRoot);
    } catch {
      // Skip directories that no longer exist on disk.
    }
  }
  return resolvedRoots;
}

async function validateAllowedFilePath(rawPath) {
  if (typeof rawPath !== 'string') {
    return { ok: false, error: 'File path must be a string' };
  }
  const trimmed = rawPath.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_PATH_LENGTH || trimmed.includes('\0')) {
    return { ok: false, error: 'Invalid file path' };
  }
  if (!path.isAbsolute(trimmed)) {
    return { ok: false, error: 'File path must be absolute' };
  }

  const normalized = path.resolve(trimmed);
  const ext = path.extname(normalized).toLowerCase();
  if (BLOCKED_OPEN_EXTENSIONS.has(ext)) {
    return { ok: false, error: `Opening ${ext} files is not permitted` };
  }

  let stats;
  let realFilePath;
  try {
    realFilePath = await fs.promises.realpath(normalized);
    stats = await fs.promises.stat(realFilePath);
  } catch {
    return { ok: false, error: 'File does not exist or is not accessible' };
  }

  if (!stats.isFile()) {
    return { ok: false, error: 'Target path is not a regular file' };
  }

  const allowedRoots = await getAllowedRootDirectories();
  const isAllowed = allowedRoots.some((rootDir) => isPathInsideDirectory(realFilePath, rootDir));
  if (!isAllowed) {
    return { ok: false, error: 'File path is outside indexed or selected RecallX folders' };
  }

  return { ok: true, resolvedPath: realFilePath };
}

const ALLOWED_API_METHODS = new Set(['GET', 'POST', 'DELETE']);
const ALLOWED_API_PATH_PATTERNS = [
  /^\/health$/,
  /^\/projects$/,
  /^\/projects\/\d+$/,
  /^\/search(?:\/(?:keyword|hybrid|images|multimodal))?(?:\/files)?$/,
  /^\/history(?:\/\d+\/run|\/\d+)?$/,
  /^\/queries(?:\/\d+\/run|\/\d+)?$/,
  /^\/suggestions(?:\?.*)?$/,
  /^\/files\/[^/]+(?:\/preview(?:\?.*)?)?$/,
];

const DEFAULT_API_TIMEOUT_MS = 10000;
const MAX_API_TIMEOUT_MS = 60000;

function isAllowedApiPath(rawPath) {
  if (typeof rawPath !== 'string' || rawPath.length === 0 || rawPath.length > 2048) {
    return false;
  }
  if (/[\x00-\x1f\x7f#]/.test(rawPath) || /%2e%2e/i.test(rawPath)) {
    return false;
  }
  if (!rawPath.startsWith('/') || rawPath.startsWith('//') || rawPath.includes('..')) {
    return false;
  }
  return ALLOWED_API_PATH_PATTERNS.some((pattern) => pattern.test(rawPath));
}

function isAllowedExternalUrl(rawUrl) {
  if (typeof rawUrl !== 'string' || rawUrl.length === 0 || rawUrl.length > MAX_PATH_LENGTH) {
    return false;
  }
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === 'https:') {
      return true;
    }
    return parsed.origin === BACKEND_BASE_URL;
  } catch {
    return false;
  }
}

const PREVIEW_IMAGE_MIME_TYPES = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
};
const MAX_IMAGE_PREVIEW_BYTES = 15 * 1024 * 1024;
const MAX_PDF_PREVIEW_BYTES = 30 * 1024 * 1024;

function configureSecurityHeaders() {
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    if (!DEV_SERVER_URL && details.url.startsWith('file://')) {
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          'Content-Security-Policy': [
            `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-src 'self' blob:; connect-src 'self' ${BACKEND_BASE_URL};`,
          ],
        },
      });
      return;
    }

    callback({ responseHeaders: details.responseHeaders });
  });
}

function createMainWindow() {
  const window = new BrowserWindow({
    width: 1200,
    height: 800,
    minWidth: 900,
    minHeight: 620,
    title: 'RecallX',
    icon: path.join(__dirname, '..', 'build', 'icon.png'),
    backgroundColor: '#0b0f17',
    show: false,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      allowRunningInsecureContent: false,
    },
  });

  window.once('ready-to-show', () => {
    window.show();
  });

  window.webContents.setWindowOpenHandler(({ url }) => {
    if (isAllowedExternalUrl(url)) {
      void shell.openExternal(url);
    }
    return { action: 'deny' };
  });

  window.webContents.on('will-navigate', (event, url) => {
    if (!isAllowedAppUrl(url)) {
      event.preventDefault();
    }
  });

  if (DEV_SERVER_URL) {
    void window.loadURL(DEV_SERVER_URL);
  } else {
    void window.loadFile(path.join(__dirname, '..', 'dist', 'index.html'));
  }

  window.on('closed', () => {
    if (mainWindow === window) {
      mainWindow = null;
    }
  });

  return window;
}

async function pickFolderViaDialog(event, options, defaultTitle) {
  let title = defaultTitle;
  if (options !== undefined) {
    if (!isPlainObject(options)) {
      return { canceled: true, folderPath: null, error: 'Invalid dialog options' };
    }
    if (options.title !== undefined) {
      if (typeof options.title !== 'string') {
        return { canceled: true, folderPath: null, error: 'Dialog title must be a string' };
      }
      const cleanedTitle = options.title.trim().slice(0, MAX_DIALOG_TITLE_LENGTH);
      if (cleanedTitle.length > 0) {
        title = cleanedTitle;
      }
    }
  }

  const parent = BrowserWindow.fromWebContents(event.sender) ?? mainWindow;
  const dialogOptions = {
    title,
    properties: ['openDirectory'],
  };
  const result = parent
    ? await dialog.showOpenDialog(parent, dialogOptions)
    : await dialog.showOpenDialog(dialogOptions);

  if (result.canceled || !Array.isArray(result.filePaths) || result.filePaths.length === 0) {
    return { canceled: true, folderPath: null };
  }

  const chosenPath = path.resolve(result.filePaths[0]);
  selectedFolders.add(chosenPath);
  return { canceled: false, folderPath: chosenPath };
}

function registerIpcHandlers() {
  ipcMain.handle('recallx:ping-backend', async (event) => {
    assertTrustedSender(event);
    return backendManager.ping();
  });

  ipcMain.handle('recallx:get-backend-status', (event) => {
    assertTrustedSender(event);
    return backendManager.getStatus();
  });

  ipcMain.handle('recallx:restart-backend', async (event) => {
    assertTrustedSender(event);
    return backendManager.restart();
  });

  ipcMain.handle('recallx:api-request', async (event, options) => {
    assertTrustedSender(event);
    if (!isPlainObject(options)) {
      return { ok: false, code: 'INVALID_REQUEST', error: 'API request options must be an object' };
    }

    const method = typeof options.method === 'string' ? options.method.toUpperCase() : 'GET';
    if (!ALLOWED_API_METHODS.has(method)) {
      return { ok: false, code: 'INVALID_REQUEST', error: `Unsupported HTTP method: ${method}` };
    }

    if (!isAllowedApiPath(options.path)) {
      return { ok: false, code: 'FORBIDDEN_ROUTE', error: 'API endpoint is not permitted via generic request' };
    }

    const rawTimeout = typeof options.timeoutMs === 'number' ? options.timeoutMs : DEFAULT_API_TIMEOUT_MS;
    const timeoutMs = Math.min(Math.max(500, rawTimeout), MAX_API_TIMEOUT_MS);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const fetchOptions = {
        method,
        signal: controller.signal,
        headers: {},
      };
      if (options.body !== undefined && method !== 'GET') {
        fetchOptions.headers['Content-Type'] = 'application/json';
        fetchOptions.body = JSON.stringify(options.body);
      }

      const response = await net.fetch(`${BACKEND_BASE_URL}${options.path}`, fetchOptions);
      const text = await response.text();
      let data = null;
      if (text.length > 0) {
        try {
          data = JSON.parse(text);
        } catch {
          data = text;
        }
      }

      if (!response.ok) {
        const detail =
          (data && typeof data === 'object' && typeof data.detail === 'string' && data.detail) ||
          `Backend returned HTTP ${response.status}`;
        return {
          ok: false,
          code: 'HTTP_ERROR',
          status: response.status,
          error: detail,
          data,
        };
      }

      return { ok: true, status: response.status, data };
    } catch (error) {
      if (error && error.name === 'AbortError') {
        return {
          ok: false,
          code: 'TIMEOUT',
          error: `Request timed out after ${timeoutMs}ms`,
        };
      }
      return {
        ok: false,
        code: 'UNAVAILABLE',
        error: error instanceof Error ? error.message : 'RecallX backend is unavailable',
      };
    } finally {
      clearTimeout(timer);
    }
  });

  ipcMain.handle('recallx:select-folder', async (event, options) => {
    assertTrustedSender(event);
    return pickFolderViaDialog(event, options, 'Select Folder to Index');
  });

  ipcMain.handle('recallx:list-directories', (event) => {
    assertTrustedSender(event);
    return { ok: true, directories: directoryStore ? directoryStore.list() : [] };
  });

  ipcMain.handle('recallx:add-directory', async (event, options) => {
    assertTrustedSender(event);
    const picked = await pickFolderViaDialog(event, options, 'Add Directory to RecallX');
    if (picked.canceled || !picked.folderPath) {
      return {
        canceled: true,
        directory: null,
        directories: directoryStore ? directoryStore.list() : [],
        error: picked.error,
      };
    }

    try {
      const directory = directoryStore.add(picked.folderPath);
      return {
        canceled: false,
        directory,
        directories: directoryStore.list(),
      };
    } catch (error) {
      return {
        canceled: true,
        directory: null,
        directories: directoryStore.list(),
        error: error instanceof Error ? error.message : 'Unable to add directory',
      };
    }
  });

  ipcMain.handle('recallx:remove-directory', (event, dirPath) => {
    assertTrustedSender(event);
    if (typeof dirPath !== 'string' || dirPath.trim().length === 0 || dirPath.length > MAX_PATH_LENGTH) {
      return { ok: false, error: 'Invalid directory path', directories: directoryStore.list() };
    }
    const normalized = path.resolve(dirPath.trim());
    const removed = directoryStore.remove(normalized);
    selectedFolders.delete(normalized);
    return { ok: removed, directories: directoryStore.list() };
  });

  ipcMain.handle('recallx:index-directory', async (event, payload) => {
    assertTrustedSender(event);
    if (!isPlainObject(payload) || typeof payload.path !== 'string') {
      return {
        ok: false,
        error: 'Invalid index request payload',
        directories: directoryStore.list(),
      };
    }

    const rawPath = payload.path.trim();
    if (rawPath.length === 0 || rawPath.length > MAX_PATH_LENGTH || rawPath.includes('\0') || !path.isAbsolute(rawPath)) {
      return {
        ok: false,
        error: 'Directory path must be a valid absolute path',
        directories: directoryStore.list(),
      };
    }

    const authorizedEntry = directoryStore.find(rawPath);
    if (!authorizedEntry) {
      return {
        ok: false,
        error: 'Scanning outside user-selected directories is not allowed',
        directories: directoryStore.list(),
      };
    }

    let project = authorizedEntry.name;
    if (payload.project !== undefined && payload.project !== null) {
      if (typeof payload.project !== 'string' || payload.project.trim().length === 0 || payload.project.length > 120) {
        return {
          ok: false,
          error: 'Project name must be a non-empty string up to 120 characters',
          directories: directoryStore.list(),
        };
      }
      project = payload.project.trim();
    }

    try {
      const stats = await fs.promises.stat(authorizedEntry.path);
      if (!stats.isDirectory()) {
        const msg = 'Selected directory no longer exists on disk';
        directoryStore.updateIndexResult(authorizedEntry.path, {
          lastStatus: 'error',
          lastError: msg,
        });
        return { ok: false, error: msg, directories: directoryStore.list() };
      }
    } catch {
      const msg = 'Selected directory is not accessible';
      directoryStore.updateIndexResult(authorizedEntry.path, {
        lastStatus: 'error',
        lastError: msg,
      });
      return { ok: false, error: msg, directories: directoryStore.list() };
    }

    try {
      const response = await net.fetch(`${BACKEND_BASE_URL}/projects/index`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: authorizedEntry.path, project }),
      });

      const data = await response.json().catch(() => null);
      if (!response.ok) {
        const detail =
          (data && typeof data.detail === 'string' && data.detail) ||
          `Backend indexing failed with HTTP ${response.status}`;
        directoryStore.updateIndexResult(authorizedEntry.path, {
          lastStatus: 'error',
          lastError: detail,
        });
        return { ok: false, error: detail, directories: directoryStore.list() };
      }

      directoryStore.updateIndexResult(authorizedEntry.path, {
        lastIndexedAt: new Date().toISOString(),
        lastStatus: typeof data?.status === 'string' ? data.status : 'indexed',
        indexedFiles: typeof data?.indexed_files === 'number' ? data.indexed_files : null,
        lastError: typeof data?.error === 'string' ? data.error : null,
      });

      return { ok: true, result: data, directories: directoryStore.list() };
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Unable to reach RecallX backend';
      directoryStore.updateIndexResult(authorizedEntry.path, {
        lastStatus: 'error',
        lastError: msg,
      });
      return { ok: false, error: msg, directories: directoryStore.list() };
    }
  });

  ipcMain.handle('recallx:open-file', async (event, filePath) => {
    assertTrustedSender(event);
    const validation = await validateAllowedFilePath(filePath);
    if (!validation.ok) {
      return { ok: false, error: validation.error };
    }

    const openError = await shell.openPath(validation.resolvedPath);
    if (openError) {
      return { ok: false, error: openError };
    }
    return { ok: true };
  });

  ipcMain.handle('recallx:reveal-file', async (event, filePath) => {
    assertTrustedSender(event);
    const validation = await validateAllowedFilePath(filePath);
    if (!validation.ok) {
      return { ok: false, error: validation.error };
    }

    shell.showItemInFolder(validation.resolvedPath);
    return { ok: true };
  });

  ipcMain.handle('recallx:read-file-preview-data', async (event, filePath) => {
    assertTrustedSender(event);
    const validation = await validateAllowedFilePath(filePath);
    if (!validation.ok) {
      return { ok: false, error: validation.error };
    }

    const ext = path.extname(validation.resolvedPath).toLowerCase();
    const isPdf = ext === '.pdf';
    const imageMime = PREVIEW_IMAGE_MIME_TYPES[ext];
    if (!isPdf && !imageMime) {
      return { ok: false, error: `Binary preview is not supported for ${ext || 'this'} files` };
    }

    const maxBytes = isPdf ? MAX_PDF_PREVIEW_BYTES : MAX_IMAGE_PREVIEW_BYTES;
    const stats = await fs.promises.stat(validation.resolvedPath);
    if (stats.size > maxBytes) {
      return {
        ok: false,
        error: `File exceeds ${Math.round(maxBytes / (1024 * 1024))} MB preview limit`,
      };
    }

    const bytes = await fs.promises.readFile(validation.resolvedPath);
    return {
      ok: true,
      kind: isPdf ? 'pdf' : 'image',
      mimeType: isPdf ? 'application/pdf' : imageMime,
      base64: bytes.toString('base64'),
    };
  });

  ipcMain.handle('recallx:get-app-info', (event) => {
    assertTrustedSender(event);
    return {
      name: app.getName(),
      version: app.getVersion(),
      isPackaged: app.isPackaged,
      platform: process.platform,
    };
  });

  ipcMain.handle('recallx:window-control', (event, action) => {
    assertTrustedSender(event);
    if (typeof action !== 'string' || !ALLOWED_WINDOW_ACTIONS.has(action)) {
      return { ok: false, error: 'Unsupported window action' };
    }

    const targetWindow = BrowserWindow.fromWebContents(event.sender) ?? mainWindow;
    if (!targetWindow || targetWindow.isDestroyed()) {
      return { ok: false, error: 'No active application window' };
    }

    switch (action) {
      case 'minimize':
        targetWindow.minimize();
        break;
      case 'maximize':
        targetWindow.maximize();
        break;
      case 'unmaximize':
        targetWindow.unmaximize();
        break;
      case 'toggle-maximize':
        if (targetWindow.isMaximized()) {
          targetWindow.unmaximize();
        } else {
          targetWindow.maximize();
        }
        break;
      case 'close':
        targetWindow.close();
        return { ok: true, isMaximized: false };
    }

    return { ok: true, isMaximized: targetWindow.isMaximized() };
  });

  ipcMain.handle('recallx:open-external-url', async (event, url) => {
    assertTrustedSender(event);
    if (!isAllowedExternalUrl(url)) {
      return { ok: false, error: 'Only https:// or local RecallX API URLs are permitted' };
    }
    await shell.openExternal(url);
    return { ok: true };
  });
}

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) {
        mainWindow.restore();
      }
      mainWindow.focus();
    }
  });

  app.whenReady().then(() => {
    directoryStore = new DirectoryStore(
      path.join(app.getPath('userData'), 'authorized-directories.json'),
    );
    configureSecurityHeaders();
    registerIpcHandlers();

    backendManager.on('status', (status) => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send('recallx:backend-status', status);
      }
    });

    mainWindow = createMainWindow();
    void backendManager.start();

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        mainWindow = createMainWindow();
      }
    });
  });

  app.on('before-quit', (event) => {
    if (isQuitting) {
      return;
    }
    event.preventDefault();
    isQuitting = true;
    void backendManager.stop().finally(() => {
      app.exit(0);
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });

  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => {
      app.quit();
    });
  }
}
