const { contextBridge, ipcRenderer } = require('electron');

const ALLOWED_WINDOW_ACTIONS = new Set([
  'minimize',
  'maximize',
  'unmaximize',
  'toggle-maximize',
  'close',
]);

function assertNonEmptyString(value, name) {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

const recallxBridge = Object.freeze({
  isElectron: true,
  platform: process.platform,
  versions: Object.freeze({
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
  }),

  pingBackend: () => ipcRenderer.invoke('recallx:ping-backend'),

  getBackendStatus: () => ipcRenderer.invoke('recallx:get-backend-status'),

  restartBackend: () => ipcRenderer.invoke('recallx:restart-backend'),

  apiRequest: (options) => {
    if (!options || typeof options !== 'object' || Array.isArray(options)) {
      return Promise.reject(new TypeError('options must be a plain object'));
    }
    assertNonEmptyString(options.path, 'path');
    return ipcRenderer.invoke('recallx:api-request', {
      method: typeof options.method === 'string' ? options.method : 'GET',
      path: options.path,
      body: options.body,
      timeoutMs: typeof options.timeoutMs === 'number' ? options.timeoutMs : undefined,
    });
  },

  onBackendStatus: (callback) => {
    if (typeof callback !== 'function') {
      throw new TypeError('callback must be a function');
    }
    const listener = (_event, status) => callback(status);
    ipcRenderer.on('recallx:backend-status', listener);
    return () => {
      ipcRenderer.removeListener('recallx:backend-status', listener);
    };
  },

  selectFolder: (options) => {
    if (options !== undefined && (options === null || typeof options !== 'object' || Array.isArray(options))) {
      return Promise.reject(new TypeError('options must be a plain object'));
    }
    const sanitizedOptions =
      options && typeof options.title === 'string' ? { title: options.title } : undefined;
    return ipcRenderer.invoke('recallx:select-folder', sanitizedOptions);
  },

  listDirectories: () => ipcRenderer.invoke('recallx:list-directories'),

  addDirectory: (options) => {
    if (options !== undefined && (options === null || typeof options !== 'object' || Array.isArray(options))) {
      return Promise.reject(new TypeError('options must be a plain object'));
    }
    const sanitizedOptions =
      options && typeof options.title === 'string' ? { title: options.title } : undefined;
    return ipcRenderer.invoke('recallx:add-directory', sanitizedOptions);
  },

  removeDirectory: (dirPath) => {
    assertNonEmptyString(dirPath, 'dirPath');
    return ipcRenderer.invoke('recallx:remove-directory', dirPath);
  },

  indexDirectory: (dirPath, projectName) => {
    assertNonEmptyString(dirPath, 'dirPath');
    if (projectName !== undefined && typeof projectName !== 'string') {
      return Promise.reject(new TypeError('projectName must be a string'));
    }
    return ipcRenderer.invoke('recallx:index-directory', {
      path: dirPath,
      project: projectName,
    });
  },

  openFile: (filePath) => {
    assertNonEmptyString(filePath, 'filePath');
    return ipcRenderer.invoke('recallx:open-file', filePath);
  },

  revealFile: (filePath) => {
    assertNonEmptyString(filePath, 'filePath');
    return ipcRenderer.invoke('recallx:reveal-file', filePath);
  },

  readFilePreviewData: (filePath) => {
    assertNonEmptyString(filePath, 'filePath');
    return ipcRenderer.invoke('recallx:read-file-preview-data', filePath);
  },

  getAppInfo: () => ipcRenderer.invoke('recallx:get-app-info'),

  windowControl: (action) => {
    if (typeof action !== 'string' || !ALLOWED_WINDOW_ACTIONS.has(action)) {
      return Promise.reject(new TypeError('Unsupported window action'));
    }
    return ipcRenderer.invoke('recallx:window-control', action);
  },

  openExternalUrl: (url) => {
    assertNonEmptyString(url, 'url');
    return ipcRenderer.invoke('recallx:open-external-url', url);
  },
});

contextBridge.exposeInMainWorld('recallx', recallxBridge);
