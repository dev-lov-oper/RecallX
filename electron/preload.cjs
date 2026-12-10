const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('recallx', {
  isElectron: true,
  platform: process.platform,
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    node: process.versions.node,
  },
  pingBackend: () => ipcRenderer.invoke('recallx:ping-backend'),
});
