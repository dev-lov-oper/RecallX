import { useCallback, useEffect, useState } from 'react';
import { IndexingDashboard } from './components/IndexingDashboard.tsx';
import { SearchPanel } from './components/SearchPanel.tsx';
import { ApiError, recallxApi } from './services/api.ts';
import type { ProjectInfo } from './types/api.ts';
import type { AuthorizedDirectory, BackendLifecycleState } from '../vite-env.d.ts';

export default function App() {
  const desktopBridge = window.recallx;
  const [backendState, setBackendState] = useState<BackendLifecycleState>('starting');
  const [backendMessage, setBackendMessage] = useState<string>('Starting RecallX backend...');
  const [backendError, setBackendError] = useState<string | null>(null);
  const [indexedChunks, setIndexedChunks] = useState<number | null>(null);

  const [directories, setDirectories] = useState<AuthorizedDirectory[]>([]);
  const [projects, setProjects] = useState<ProjectInfo[]>([]);
  const [indexingPath, setIndexingPath] = useState<string | null>(null);
  const [syncProgressText, setSyncProgressText] = useState<string | null>(null);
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

  const loadProjects = useCallback(async () => {
    try {
      const response = await recallxApi.getProjects();
      setProjects(response.projects);
    } catch {
      // Backend may still be starting or unavailable; dashboard surfaces status.
    }
  }, []);

  const checkHealth = useCallback(async () => {
    try {
      if (desktopBridge) {
        const status = await desktopBridge.getBackendStatus();
        setBackendState(status.state);
        setBackendMessage(status.message);
        setBackendError(status.error);
        setIndexedChunks(status.indexedChunks);
        if (status.state === 'online') {
          void loadProjects();
        }
        return;
      }

      const health = await recallxApi.getHealth();
      setBackendState('online');
      setBackendMessage('Connected to RecallX backend via Vite dev proxy');
      setBackendError(null);
      setIndexedChunks(health.indexed_chunks);
      void loadProjects();
    } catch (error) {
      const message =
        error instanceof ApiError
          ? error.message
          : 'RecallX backend is not reachable at 127.0.0.1:8000';
      setBackendState('error');
      setBackendMessage(message);
      setBackendError(null);
      setIndexedChunks(null);
    }
  }, [desktopBridge, loadProjects]);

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
    if (status.state === 'online') {
      void loadProjects();
    }
  }, [desktopBridge, loadProjects]);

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
      setDirectoryActionError(null);
      setIndexingPath(dir.path);
      try {
        const { directories: updated } = await recallxApi.indexAuthorizedDirectory(dir.path, dir.name);
        setDirectories(updated);
        await checkHealth();
      } catch (error) {
        setDirectoryActionError(
          error instanceof Error ? error.message : 'Unable to index selected directory',
        );
        await loadDirectories();
      } finally {
        setIndexingPath(null);
      }
    },
    [checkHealth, loadDirectories],
  );

  const handleSyncAll = useCallback(async () => {
    if (directories.length === 0) {
      return;
    }
    setDirectoryActionError(null);
    for (let i = 0; i < directories.length; i += 1) {
      const dir = directories[i];
      setIndexingPath(dir.path);
      setSyncProgressText(`Indexing ${dir.name} (${i + 1} of ${directories.length})...`);
      try {
        const { directories: updated } = await recallxApi.indexAuthorizedDirectory(dir.path, dir.name);
        setDirectories(updated);
      } catch (error) {
        setDirectoryActionError(
          error instanceof Error ? error.message : `Failed while indexing ${dir.name}`,
        );
        await loadDirectories();
        break;
      }
    }
    setIndexingPath(null);
    setSyncProgressText(null);
    await checkHealth();
  }, [directories, checkHealth, loadDirectories]);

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
      if (status.state === 'online') {
        void loadProjects();
      }
    });
  }, [desktopBridge, checkHealth, loadDirectories, loadProjects]);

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
        <SearchPanel backendState={backendState} projects={projects} />

        <IndexingDashboard
          backendState={backendState}
          backendMessage={backendMessage}
          backendError={backendError}
          indexedChunks={indexedChunks}
          directories={directories}
          projects={projects}
          indexingPath={indexingPath}
          syncProgressText={syncProgressText}
          directoryActionError={directoryActionError}
          canManageDirectories={Boolean(desktopBridge)}
          onRefreshStatus={() => void checkHealth()}
          onRestartBackend={() => void handleRestartBackend()}
          onAddDirectory={() => void handleAddDirectory()}
          onIndexDirectory={(dir) => void handleIndexDirectory(dir)}
          onSyncAll={() => void handleSyncAll()}
          onRemoveDirectory={(dirPath) => void handleRemoveDirectory(dirPath)}
        />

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
