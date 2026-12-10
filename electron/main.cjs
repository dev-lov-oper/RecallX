const { app, BrowserWindow, dialog, ipcMain, net, session, shell } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const { BackendManager } = require('./backendManager.cjs');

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
const selectedFolders = new Set();

function isAllowedAppUrl(targetUrl) {
  if (typeof targetUrl !== 'string' || targetUrl.length === 0) {
    return false;
  }
  if (DEV_SERVER_URL && targetUrl.startsWith(DEV_SERVER_URL)) {
    return true;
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

function configureSecurityHeaders() {
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    if (!DEV_SERVER_URL && details.url.startsWith('file://')) {
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          'Content-Security-Policy': [
            `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' ${BACKEND_BASE_URL};`,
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

  ipcMain.handle('recallx:select-folder', async (event, options) => {
    assertTrustedSender(event);

    let title = 'Select Folder to Index';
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
