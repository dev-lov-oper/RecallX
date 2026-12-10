const { app, BrowserWindow, ipcMain, net, session, shell } = require('electron');
const path = require('node:path');

const DEV_SERVER_URL = process.env.VITE_DEV_SERVER_URL;
const BACKEND_BASE_URL = 'http://127.0.0.1:8000';

let mainWindow = null;

function isAllowedAppUrl(targetUrl) {
  if (DEV_SERVER_URL && targetUrl.startsWith(DEV_SERVER_URL)) {
    return true;
  }
  return targetUrl.startsWith('file://');
}

function configureSecurityHeaders() {
  session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
    if (!DEV_SERVER_URL && details.url.startsWith('file://')) {
      callback({
        responseHeaders: {
          ...details.responseHeaders,
          'Content-Security-Policy': [
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' http://127.0.0.1:8000;",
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
    if (url.startsWith('https://')) {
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
  ipcMain.handle('recallx:ping-backend', async () => {
    try {
      const response = await net.fetch(`${BACKEND_BASE_URL}/health`);
      if (!response.ok) {
        return {
          ok: false,
          status: response.status,
          error: `Backend returned HTTP ${response.status}`,
        };
      }
      const data = await response.json();
      return { ok: true, status: response.status, data };
    } catch (error) {
      return {
        ok: false,
        error: error instanceof Error ? error.message : 'Unable to reach RecallX backend',
      };
    }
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
    mainWindow = createMainWindow();

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        mainWindow = createMainWindow();
      }
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });
}
