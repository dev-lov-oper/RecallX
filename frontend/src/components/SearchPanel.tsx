import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { ApiError, recallxApi } from '../services/api.ts';
import type {
  MultimodalSearchResult,
  ProjectInfo,
  SearchMode,
  SearchRequestPayload,
  SearchResult,
} from '../types/api.ts';
import type { BackendLifecycleState } from '../../vite-env.d.ts';

type UnifiedResultItem = {
  key: string;
  path: string;
  relativePath: string;
  project: string;
  kind: string;
  extension: string;
  snippet: string;
  score: number;
  pageNumber?: number | null;
  ocrConfidence?: number | null;
};

interface SearchPanelProps {
  backendState: BackendLifecycleState;
  projects: ProjectInfo[];
}

export function SearchPanel({ backendState, projects }: SearchPanelProps) {
  const desktopBridge = window.recallx;
  const abortControllerRef = useRef<AbortController | null>(null);

  const [query, setQuery] = useState('');
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [projectFilter, setProjectFilter] = useState('');
  const [directoryFilter, setDirectoryFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [extensionFilter, setExtensionFilter] = useState('');

  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [results, setResults] = useState<UnifiedResultItem[]>([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [fileActionError, setFileActionError] = useState<string | null>(null);

  const hasActiveFilters = Boolean(
    projectFilter || directoryFilter.trim() || categoryFilter || extensionFilter.trim(),
  );

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const clearFilters = useCallback(() => {
    setProjectFilter('');
    setDirectoryFilter('');
    setCategoryFilter('');
    setExtensionFilter('');
  }, []);

  const buildPayload = useCallback(
    (trimmedQuery: string): SearchRequestPayload => {
      const payload: SearchRequestPayload = {
        query: trimmedQuery,
        limit: 15,
      };
      if (projectFilter) {
        payload.project = projectFilter;
      }
      if (directoryFilter.trim()) {
        payload.directory = directoryFilter.trim();
      }
      if (categoryFilter) {
        payload.category = categoryFilter;
      }
      if (extensionFilter.trim()) {
        const ext = extensionFilter.trim();
        payload.extension = ext.startsWith('.') ? ext : `.${ext}`;
      }
      return payload;
    },
    [projectFilter, directoryFilter, categoryFilter, extensionFilter],
  );

  const handleSearch = useCallback(
    async (event: FormEvent) => {
      event.preventDefault();
      const trimmed = query.trim();
      if (!trimmed) {
        setSearchError('Enter a natural-language query, keyword, or filename to search.');
        return;
      }

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setIsSearching(true);
      setSearchError(null);
      setFileActionError(null);
      setHasSearched(true);

      const payload = buildPayload(trimmed);

      try {
        if (searchMode === 'multimodal') {
          const response = await recallxApi.searchMultimodal(payload, {
            signal: controller.signal,
          });
          setResults(
            response.results.map((item: MultimodalSearchResult, idx: number) => ({
              key: `${item.file_id}-${item.chunk_number ?? idx}`,
              path: item.path,
              relativePath: item.relative_path,
              project: item.project,
              kind: item.result_type || item.kind,
              extension: item.extension,
              snippet: item.snippet || `[${item.result_type}] ${item.file_name}`,
              score: item.score,
              pageNumber: item.page_number,
              ocrConfidence: item.ocr_confidence,
            })),
          );
        } else {
          const response = await recallxApi.search(searchMode, payload, {
            signal: controller.signal,
          });
          setResults(
            response.results.map((item: SearchResult) => ({
              key: `${item.file_id}-${item.chunk_number}`,
              path: item.path,
              relativePath: item.relative_path,
              project: item.project,
              kind: item.kind,
              extension: item.extension,
              snippet: item.snippet,
              score: item.score,
              pageNumber: item.page_number,
              ocrConfidence: item.ocr_confidence,
            })),
          );
        }
      } catch (error) {
        if (error instanceof ApiError && error.code === 'ABORTED') {
          return;
        }
        setResults([]);
        if (error instanceof ApiError) {
          if (error.code === 'TIMEOUT') {
            setSearchError('Search timed out. Try narrowing your filters or query.');
          } else if (error.code === 'UNAVAILABLE') {
            setSearchError('RecallX backend is currently unavailable.');
          } else {
            setSearchError(error.message);
          }
        } else {
          setSearchError('Search failed due to an unexpected error.');
        }
      } finally {
        if (abortControllerRef.current === controller) {
          setIsSearching(false);
        }
      }
    },
    [query, searchMode, buildPayload],
  );

  const handleOpenFile = useCallback(
    async (filePath: string) => {
      if (!desktopBridge) {
        return;
      }
      setFileActionError(null);
      const res = await desktopBridge.openFile(filePath);
      if (!res.ok && res.error) {
        setFileActionError(res.error);
      }
    },
    [desktopBridge],
  );

  const handleRevealFile = useCallback(
    async (filePath: string) => {
      if (!desktopBridge) {
        return;
      }
      setFileActionError(null);
      const res = await desktopBridge.revealFile(filePath);
      if (!res.ok && res.error) {
        setFileActionError(res.error);
      }
    },
    [desktopBridge],
  );

  return (
    <section className="card">
      <h2>Search RecallX</h2>
      <p>
        Search across your indexed notes, PDFs, Word docs, source code, and images using
        natural-language meaning or exact keywords.
      </p>

      <form className="search-form" onSubmit={(e) => void handleSearch(e)}>
        <input
          type="text"
          className="input"
          aria-label="Search query"
          placeholder='e.g. "How do I reset a forgotten password?" or verifyStripeSignature'
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          className="select"
          aria-label="Search mode"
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
          disabled={isSearching || backendState !== 'online'}
        >
          {isSearching ? 'Searching...' : 'Search'}
        </button>
      </form>

      <div className="filters-row">
        <select
          className="select"
          aria-label="Filter by project"
          value={projectFilter}
          onChange={(e) => setProjectFilter(e.target.value)}
        >
          <option value="">All projects</option>
          {projects.map((p) => (
            <option key={p.directory_id} value={p.name}>
              {p.name}
            </option>
          ))}
        </select>

        <input
          type="text"
          className="input filter-input"
          aria-label="Filter by directory"
          placeholder="Folder (e.g. src/app)"
          value={directoryFilter}
          onChange={(e) => setDirectoryFilter(e.target.value)}
        />

        <select
          className="select"
          aria-label="Filter by file category"
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
        >
          <option value="">All file types</option>
          <option value="text">Documents &amp; Text</option>
          <option value="source">Source Code</option>
          <option value="image">Images</option>
        </select>

        <input
          type="text"
          className="input filter-input-sm"
          aria-label="Filter by extension"
          placeholder="Ext (e.g. .py, .pdf)"
          value={extensionFilter}
          onChange={(e) => setExtensionFilter(e.target.value)}
        />

        {hasActiveFilters && (
          <button type="button" className="btn" onClick={clearFilters}>
            Clear Filters
          </button>
        )}
      </div>

      {backendState !== 'online' && (
        <div className="status-banner">
          Search will be enabled once the RecallX backend is online.
        </div>
      )}

      {isSearching && (
        <div className="loading-banner" role="status">
          <span className="spinner" aria-hidden="true" />
          <span>Searching indexed files...</span>
        </div>
      )}

      {searchError && (
        <p className="dir-error" style={{ marginTop: '12px' }} role="alert">
          {searchError}
        </p>
      )}

      {fileActionError && (
        <p className="dir-error" style={{ marginTop: '12px' }} role="alert">
          {fileActionError}
        </p>
      )}

      {!hasSearched && !isSearching && !searchError && (
        <div className="empty-state">
          Enter a query above and press <strong>Search</strong> to explore your indexed files.
        </div>
      )}

      {hasSearched && !isSearching && !searchError && results.length === 0 && (
        <div className="empty-state">
          No matching results found
          {hasActiveFilters ? ' with the current filters. Try clearing or broadening filters.' : '.'}
        </div>
      )}

      {results.length > 0 && (
        <div className="results-list">
          {results.map((item) => (
            <div key={item.key} className="result-item">
              <div className="result-header">
                <div className="result-path">
                  <span className="badge">{item.project}</span> {item.relativePath}
                  {item.pageNumber ? ` · p. ${item.pageNumber}` : ''}
                  {typeof item.ocrConfidence === 'number'
                    ? ` · OCR ${(item.ocrConfidence * 100).toFixed(0)}%`
                    : ''}
                  <span className="score-tag">Score {item.score.toFixed(3)}</span>
                </div>
                {desktopBridge && (
                  <div className="dir-actions">
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void handleOpenFile(item.path)}
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void handleRevealFile(item.path)}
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
  );
}
