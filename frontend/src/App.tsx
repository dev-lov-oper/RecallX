import { useCallback, useEffect, useState } from 'react';
import type { BackendLifecycleState } from '../vite-env.d.ts';

export default function App() {
  const desktopBridge = window.recallx;
  const [backendState, setBackendState] = useState<BackendLifecycleState>('starting');
  const [backendMessage, setBackendMessage] = useState<string>('Starting RecallX backend...');
  const [backendError, setBackendError] = useState<string | null>(null);
  const [indexedChunks, setIndexedChunks] = useState<number | null>(null);
  const [selectedFolder, setSelectedFolder] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    try {
      if (desktopBridge) {
        const status = await desktopBridge.getBackendStatus();
        setBackendState(status.state);
        setBackendMessage(status.message);
        setBackendError(status.error);
        setIndexedChunks(status.indexedChunks);
        return;
      }

      const response = await fetch('/api/health');
      if (response.ok) {
        const data = (await response.json()) as { indexed_chunks?: number };
        setBackendState('online');
        setBackendMessage('Connected to RecallX backend via Vite dev proxy');
        setBackendError(null);
        setIndexedChunks(typeof data.indexed_chunks === 'number' ? data.indexed_chunks : null);
      } else {
        setBackendState('error');
        setBackendMessage(`Backend returned HTTP ${response.status}`);
        setBackendError(null);
      }
    } catch {
      setBackendState('error');
      setBackendMessage('RecallX backend is not reachable at 127.0.0.1:8000');
      setBackendError(null);
    }
  }, [desktopBridge]);

  const handleRestartBackend = useCallback(async () => {
    if (!desktopBridge) {
      return;
    }
    setBackendState('starting');
    setBackendMessage('Restarting RecallX backend...');
    setBackendError(null);
    const status = await desktopBridge.restartBackend();
    setBackendState(status.state);
    setBackendMessage(status.message);
    setBackendError(status.error);
    setIndexedChunks(status.indexedChunks);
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
    if (!desktopBridge) {
      return;
    }
    return desktopBridge.onBackendStatus((status) => {
      setBackendState(status.state);
      setBackendMessage(status.message);
      setBackendError(status.error);
      setIndexedChunks(status.indexedChunks);
    });
  }, [desktopBridge, checkHealth]);

  const statusLabel =
    backendState === 'online'
      ? 'Backend Online'
      : backendState === 'starting'
        ? 'Backend Starting'
        : backendState === 'error'
          ? 'Backend Error'
          : 'Backend Stopped';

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
          <span className={`status-dot ${backendState === 'online' ? 'online' : ''}`} />
          <span>{statusLabel}</span>
        </div>
      </header>

      <main className="app-main">
        <section className="card">
          <h2>Desktop Runtime Ready</h2>
          <p>{backendMessage}</p>
          {backendError && (
            <p style={{ marginTop: '8px', color: '#fca5a5' }}>
              Details: <code>{backendError}</code>
            </p>
          )}
          {indexedChunks !== null && (
            <p style={{ marginTop: '8px' }}>
              Indexed chunks: <strong>{indexedChunks}</strong>
            </p>
          )}
          <div className="actions-row">
            <button type="button" className="btn" onClick={() => void checkHealth()}>
              Refresh Backend Status
            </button>
            {desktopBridge && (
              <>
                <button type="button" className="btn" onClick={() => void handleRestartBackend()}>
                  Restart Backend
                </button>
                <button type="button" className="btn" onClick={() => void handleSelectFolder()}>
                  Select Folder
                </button>
              </>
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
