import { useCallback, useEffect, useState } from 'react';

type BackendStatus = 'checking' | 'online' | 'offline';

export default function App() {
  const desktopBridge = window.recallx;
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking');
  const [backendMessage, setBackendMessage] = useState<string>('Checking local API at 127.0.0.1:8000...');
  const [selectedFolder, setSelectedFolder] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    setBackendStatus('checking');
    try {
      if (desktopBridge) {
        const result = await desktopBridge.pingBackend();
        if (result.ok) {
          setBackendStatus('online');
          setBackendMessage('Connected to RecallX backend (127.0.0.1:8000)');
        } else {
          setBackendStatus('offline');
          setBackendMessage(result.error ?? 'RecallX backend is not running on 127.0.0.1:8000');
        }
        return;
      }

      const response = await fetch('/api/health');
      if (response.ok) {
        setBackendStatus('online');
        setBackendMessage('Connected to RecallX backend via Vite dev proxy');
      } else {
        setBackendStatus('offline');
        setBackendMessage(`Backend returned HTTP ${response.status}`);
      }
    } catch {
      setBackendStatus('offline');
      setBackendMessage('RecallX backend is not reachable at 127.0.0.1:8000');
    }
  }, [desktopBridge]);

  const handleSelectFolder = useCallback(async () => {
    if (!desktopBridge) {
      return;
    }
    const result = await desktopBridge.selectFolder({ title: 'Select Folder to Index in RecallX' });
    if (!result.canceled && result.folderPath) {
      setSelectedFolder(result.folderPath);
    }
  }, [desktopBridge]);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <div className="brand-mark">R</div>
          <div>
            <h1 className="brand-title">RecallX</h1>
            <p className="brand-subtitle">Local Semantic, Keyword &amp; Multimodal Search</p>
          </div>
        </div>

        <div className="status-pill">
          <span className={`status-dot ${backendStatus === 'online' ? 'online' : ''}`} />
          <span>{backendStatus === 'online' ? 'Backend Online' : 'Backend Offline'}</span>
        </div>
      </header>

      <main className="app-main">
        <section className="card">
          <h2>Desktop Runtime Ready</h2>
          <p>{backendMessage}</p>
          <div className="actions-row">
            <button type="button" className="btn" onClick={() => void checkHealth()}>
              Refresh Backend Status
            </button>
            {desktopBridge && (
              <button type="button" className="btn" onClick={() => void handleSelectFolder()}>
                Select Folder
              </button>
            )}
          </div>
          {selectedFolder && (
            <p style={{ marginTop: '12px' }}>
              Selected folder: <code>{selectedFolder}</code>
            </p>
          )}
        </section>

        <section className="card">
          <h2>Runtime Environment</h2>
          <p>
            Electron runs with <code>contextIsolation</code> enabled and <code>nodeIntegration</code> disabled,
            exposing only the typed <code>window.recallx</code> preload bridge.
          </p>
          <div className="meta-grid">
            <div className="meta-item">
              <div className="meta-label">Runtime</div>
              <div className="meta-value">{desktopBridge?.isElectron ? 'Electron Desktop' : 'Web Browser'}</div>
            </div>
            <div className="meta-item">
              <div className="meta-label">Platform</div>
              <div className="meta-value">{desktopBridge?.platform ?? navigator.platform}</div>
            </div>
            <div className="meta-item">
              <div className="meta-label">Electron</div>
              <div className="meta-value">{desktopBridge?.versions.electron ?? 'N/A'}</div>
            </div>
            <div className="meta-item">
              <div className="meta-label">Chromium</div>
              <div className="meta-value">{desktopBridge?.versions.chrome ?? 'N/A'}</div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
