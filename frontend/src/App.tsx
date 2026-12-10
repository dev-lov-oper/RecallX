import { useCallback, useEffect, useState } from 'react';
import type { AuthorizedDirectory, BackendLifecycleState } from '../vite-env.d.ts';

export default function App() {
  const desktopBridge = window.recallx;
  const [backendState, setBackendState] = useState<BackendLifecycleState>('starting');
  const [backendMessage, setBackendMessage] = useState<string>('Starting RecallX backend...');
  const [backendError, setBackendError] = useState<string | null>(null);
  const [indexedChunks, setIndexedChunks] = useState<number | null>(null);
  const [directories, setDirectories] = useState<AuthorizedDirectory[]>([]);
  const [indexingPath, setIndexingPath] = useState<string | null>(null);
  const [directoryActionError, setDirectoryActionError] = useState<string | null>(null);

  const loadDirectories = useCallback(async () => {
    if (!desktopBridge) {
      return;
    }
    const response = await desktopBridge.listDirectories();
    if (response.ok) {
      setDirectories(response.directories);
    }
  }, [desktopBridge]);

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

  const handleAddDirectory = useCallback(async () => {
    if (!desktopBridge) {
      return;
    }
    setDirectoryActionError(null);
    const response = await desktopBridge.addDirectory({
      title: 'Select Directory to Index in RecallX',
    });
    if (response.error) {
      setDirectoryActionError(response.error);
    }
    setDirectories(response.directories);
  }, [desktopBridge]);

  const handleRemoveDirectory = useCallback(
    async (dirPath: string) => {
      if (!desktopBridge) {
        return;
      }
      setDirectoryActionError(null);
      const response = await desktopBridge.removeDirectory(dirPath);
      if (!response.ok && response.error) {
        setDirectoryActionError(response.error);
      }
      setDirectories(response.directories);
    },
    [desktopBridge],
  );

  const handleIndexDirectory = useCallback(
    async (dir: AuthorizedDirectory) => {
      if (!desktopBridge) {
        return;
      }
      setDirectoryActionError(null);
      setIndexingPath(dir.path);
      try {
        const response = await desktopBridge.indexDirectory(dir.path, dir.name);
        setDirectories(response.directories);
        if (!response.ok && response.error) {
          setDirectoryActionError(response.error);
        } else {
          await checkHealth();
        }
      } finally {
        setIndexingPath(null);
      }
    },
    [desktopBridge, checkHealth],
  );

  useEffect(() => {
    void checkHealth();
    void loadDirectories();
    if (!desktopBridge) {
      return;
    }
    return desktopBridge.onBackendStatus((status) => {
      setBackendState(status.state);
      setBackendMessage(status.message);
      setBackendError(status.error);
      setIndexedChunks(status.indexedChunks);
    });
  }, [desktopBridge, checkHealth, loadDirectories]);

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
              <button type="button" className="btn" onClick={() => void handleRestartBackend()}>
                Restart Backend
              </button>
            )}
          </div>
        </section>

        <section className="card">
          <h2>Authorized Directories</h2>
          <p>
            Select folders using the native OS dialog. Only directories in this persisted list can
            be sent to the RecallX backend for indexing.
          </p>
          <div className="actions-row">
            <button
              type="button"
              className="btn"
              disabled={!desktopBridge}
              onClick={() => void handleAddDirectory()}
            >
              Add Directory
            </button>
          </div>

          {!desktopBridge && (
            <p style={{ marginTop: '12px' }}>
              Native directory selection is available when running inside the Electron desktop app.
            </p>
          )}

          {directoryActionError && (
            <p className="dir-error" style={{ marginTop: '12px' }}>
              {directoryActionError}
            </p>
          )}

          {desktopBridge && directories.length === 0 && (
            <p style={{ marginTop: '14px' }}>No directories selected yet.</p>
          )}

          {directories.length > 0 && (
            <div className="dir-list">
              {directories.map((dir) => {
                const isIndexing = indexingPath === dir.path;
                return (
                  <div key={dir.path} className="dir-item">
                    <div className="dir-info">
                      <div className="dir-name">{dir.name}</div>
                      <div className="dir-path">
                        <code>{dir.path}</code>
                      </div>
                      <div className="dir-meta">
                        Status: <strong>{isIndexing ? 'indexing...' : dir.lastStatus}</strong>
                        {dir.indexedFiles !== null && ` · ${dir.indexedFiles} files`}
                      </div>
                      {dir.lastError && <div className="dir-error">{dir.lastError}</div>}
                    </div>
                    <div className="dir-actions">
                      <button
                        type="button"
                        className="btn"
                        disabled={isIndexing || backendState !== 'online'}
                        onClick={() => void handleIndexDirectory(dir)}
                      >
                        {isIndexing ? 'Indexing...' : 'Index'}
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger"
                        disabled={isIndexing}
                        onClick={() => void handleRemoveDirectory(dir.path)}
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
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
