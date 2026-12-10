import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { ApiError, recallxApi } from './services/api.ts';
import type {
  MultimodalSearchResult,
  ProjectInfo,
  SearchMode,
  SearchResult,
} from './types/api.ts';
import type { AuthorizedDirectory, BackendLifecycleState } from '../vite-env.d.ts';

type UnifiedResultItem = {
  key: string;
  path: string;
  relativePath: string;
  project: string;
  snippet: string;
  score: number;
  pageNumber?: number | null;
};

export default function App() {
  const desktopBridge = window.recallx;
  const [backendState, setBackendState] = useState<BackendLifecycleState>('starting');
  const [backendMessage, setBackendMessage] = useState<string>('Starting RecallX backend...');
  const [backendError, setBackendError] = useState<string | null>(null);
  const [indexedChunks, setIndexedChunks] = useState<number | null>(null);

  const [directories, setDirectories] = useState<AuthorizedDirectory[]>([]);
  const [projects, setProjects] = useState<ProjectInfo[]>([]);
  const [indexingPath, setIndexingPath] = useState<string | null>(null);
  const [directoryActionError, setDirectoryActionError] = useState<string | null>(null);

  const [query, setQuery] = useState('');
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [results, setResults] = useState<UnifiedResultItem[]>([]);
  const [hasSearched, setHasSearched] = useState(false);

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
      // Backend may still be starting or unavailable; status card surfaces availability.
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

  const handleSearch = useCallback(
    async (event: FormEvent) => {
      event.preventDefault();
      const trimmed = query.trim();
      if (!trimmed) {
        return;
      }

      setIsSearching(true);
      setSearchError(null);
      setHasSearched(true);

      try {
        if (searchMode === 'multimodal') {
          const response = await recallxApi.searchMultimodal({ query: trimmed, limit: 10 });
          setResults(
            response.results.map((item: MultimodalSearchResult, idx: number) => ({
              key: `${item.file_id}-${item.chunk_number ?? idx}`,
              path: item.path,
              relativePath: item.relative_path,
              project: item.project,
              snippet: item.snippet || `[${item.result_type}] ${item.file_name}`,
              score: item.score,
              pageNumber: item.page_number,
            })),
          );
        } else {
          const response = await recallxApi.search(searchMode, { query: trimmed, limit: 10 });
          setResults(
            response.results.map((item: SearchResult) => ({
              key: `${item.file_id}-${item.chunk_number}`,
              path: item.path,
              relativePath: item.relative_path,
              project: item.project,
              snippet: item.snippet,
              score: item.score,
              pageNumber: item.page_number,
            })),
          );
        }
      } catch (error) {
        setResults([]);
        if (error instanceof ApiError) {
          if (error.code === 'TIMEOUT') {
            setSearchError('Search timed out. Please try again or narrow your query.');
          } else if (error.code === 'UNAVAILABLE') {
            setSearchError('RecallX backend is currently unavailable.');
          } else {
            setSearchError(error.message);
          }
        } else {
          setSearchError('Search failed due to an unexpected error.');
        }
      } finally {
        setIsSearching(false);
      }
    },
    [query, searchMode],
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
        <section className="card">
          <h2>Search RecallX</h2>
          <p>Query your indexed notes, documents, code, and images locally.</p>
          <form className="search-form" onSubmit={(e) => void handleSearch(e)}>
            <input
              type="text"
              className="input"
              placeholder="Search by meaning, exact symbol, or filename..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <select
              className="select"
              value={searchMode}
              onChange={(e) => setSearchMode(e.target.value as SearchMode)}
            >
              <option value="hybrid">Hybrid</option>
              <option value="semantic">Semantic</option>
              <option value="keyword">Keyword</option>
              <option value="multimodal">Multimodal</option>
            </select>
            <button
              type="submit"
              className="btn"
              disabled={isSearching || backendState !== 'online' || !query.trim()}
            >
              {isSearching ? 'Searching...' : 'Search'}
            </button>
          </form>

          {searchError && (
            <p className="dir-error" style={{ marginTop: '12px' }}>
              {searchError}
            </p>
          )}

          {hasSearched && !isSearching && !searchError && results.length === 0 && (
            <p style={{ marginTop: '14px' }}>No matching results found.</p>
          )}

          {results.length > 0 && (
            <div className="results-list">
              {results.map((item) => (
                <div key={item.key} className="result-item">
                  <div className="result-header">
                    <div className="result-path">
                      {item.project} / {item.relativePath}
                      {item.pageNumber ? ` (p. ${item.pageNumber})` : ''}
                    </div>
                    {desktopBridge && (
                      <div className="dir-actions">
                        <button
                          type="button"
                          className="btn"
                          onClick={() => void desktopBridge.openFile(item.path)}
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          className="btn"
                          onClick={() => void desktopBridge.revealFile(item.path)}
                        >
                          Reveal
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="result-snippet">{item.snippet}</div>
                </div>
              ))}
            </div>
          )}
        </section>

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
              Indexed chunks: <strong>{indexedChunks}</strong> · Indexed projects:{' '}
              <strong>{projects.length}</strong>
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
