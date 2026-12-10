import type { ProjectInfo } from '../types/api.ts';
import type { AuthorizedDirectory, BackendLifecycleState } from '../../vite-env.d.ts';

const SUPPORTED_FILE_GROUPS = [
  {
    label: 'Documents & Text',
    extensions: '.pdf, .docx, .txt, .md, .markdown, .rst',
  },
  {
    label: 'Source Code',
    extensions:
      '.py, .pyi, .js, .jsx, .ts, .tsx, .java, .kt, .c, .cpp, .cs, .go, .rs, .rb, .php, .swift, .sql, .html, .css, .sh, .ps1',
  },
  {
    label: 'Images (OCR & Visual)',
    extensions: '.png, .jpg, .jpeg, .webp',
  },
];

function normalizePathKey(targetPath: string): string {
  return targetPath.replace(/\\/g, '/').toLowerCase();
}

function formatSyncTime(isoString: string | null): string {
  if (!isoString) {
    return 'Never';
  }
  const date = new Date(isoString);
  return Number.isNaN(date.getTime()) ? 'Never' : date.toLocaleString();
}

interface IndexingDashboardProps {
  backendState: BackendLifecycleState;
  backendMessage: string;
  backendError: string | null;
  indexedChunks: number | null;
  directories: AuthorizedDirectory[];
  projects: ProjectInfo[];
  indexingPath: string | null;
  syncProgressText: string | null;
  directoryActionError: string | null;
  canManageDirectories: boolean;
  onRefreshStatus: () => void;
  onRestartBackend: () => void;
  onAddDirectory: () => void;
  onIndexDirectory: (dir: AuthorizedDirectory) => void;
  onSyncAll: () => void;
  onRemoveDirectory: (dirPath: string) => void;
}

export function IndexingDashboard({
  backendState,
  backendMessage,
  backendError,
  indexedChunks,
  directories,
  projects,
  indexingPath,
  syncProgressText,
  directoryActionError,
  canManageDirectories,
  onRefreshStatus,
  onRestartBackend,
  onAddDirectory,
  onIndexDirectory,
  onSyncAll,
  onRemoveDirectory,
}: IndexingDashboardProps) {
  const projectByPath = new Map<string, ProjectInfo>();
  for (const project of projects) {
    projectByPath.set(normalizePathKey(project.path), project);
  }

  const totalIndexedFiles =
    backendState === 'online'
      ? projects.reduce((sum, item) => sum + item.indexed_files, 0)
      : null;

  const latestSyncIso = directories.reduce<string | null>((latest, dir) => {
    if (!dir.lastIndexedAt) {
      return latest;
    }
    if (!latest || dir.lastIndexedAt > latest) {
      return dir.lastIndexedAt;
    }
    return latest;
  }, null);

  const errorCount = directories.filter((dir) => {
    const backendProject = projectByPath.get(normalizePathKey(dir.path));
    return Boolean(dir.lastError || backendProject?.error || backendProject?.status === 'error');
  }).length;

  const isBusy = indexingPath !== null || syncProgressText !== null;

  return (
    <section className="card">
      <div className="dashboard-header">
        <div>
          <h2>Indexing Dashboard</h2>
          <p>{backendMessage}</p>
        </div>
        <div className="dir-actions">
          <button type="button" className="btn" onClick={onRefreshStatus}>
            Refresh Status
          </button>
          {canManageDirectories && (
            <button type="button" className="btn" onClick={onRestartBackend}>
              Restart Backend
            </button>
          )}
        </div>
      </div>

      {backendError && (
        <p className="dir-error" style={{ marginTop: '8px' }}>
          Backend error: <code>{backendError}</code>
        </p>
      )}

      <div className="meta-grid">
        <div className="meta-item">
          <div className="meta-label">Indexed Files</div>
          <div className="meta-value">
            {totalIndexedFiles !== null ? totalIndexedFiles.toLocaleString() : 'Unavailable'}
          </div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Indexed Chunks</div>
          <div className="meta-value">
            {indexedChunks !== null ? indexedChunks.toLocaleString() : 'Unavailable'}
          </div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Selected Directories</div>
          <div className="meta-value">{directories.length}</div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Directory Errors</div>
          <div className="meta-value">{errorCount}</div>
        </div>
        <div className="meta-item">
          <div className="meta-label">Last Synchronization</div>
          <div className="meta-value meta-value-sm">{formatSyncTime(latestSyncIso)}</div>
        </div>
      </div>

      <div className="supported-types-box">
        <div className="meta-label">Supported File Types</div>
        <div className="supported-types-grid">
          {SUPPORTED_FILE_GROUPS.map((group) => (
            <div key={group.label} className="supported-type-item">
              <strong>{group.label}:</strong> <span>{group.extensions}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="actions-row">
        <button
          type="button"
          className="btn"
          disabled={!canManageDirectories || isBusy}
          onClick={onAddDirectory}
        >
          Add Directory
        </button>
        {canManageDirectories && directories.length > 0 && (
          <button
            type="button"
            className="btn"
            disabled={isBusy || backendState !== 'online'}
            onClick={onSyncAll}
          >
            {syncProgressText ? 'Indexing...' : 'Start Indexing All'}
          </button>
        )}
      </div>

      {(syncProgressText || indexingPath) && (
        <div className="loading-banner" role="status">
          <span className="spinner" aria-hidden="true" />
          <span>{syncProgressText ?? `Indexing ${indexingPath}...`}</span>
        </div>
      )}

      {!canManageDirectories && (
        <p style={{ marginTop: '12px' }}>
          Native directory selection is available when running inside the Electron desktop app.
        </p>
      )}

      {directoryActionError && (
        <p className="dir-error" style={{ marginTop: '12px' }} role="alert">
          {directoryActionError}
        </p>
      )}

      {canManageDirectories && directories.length === 0 && (
        <div className="empty-state">
          No directories selected yet. Click <strong>Add Directory</strong> to authorize a folder
          for indexing.
        </div>
      )}

      {directories.length > 0 && (
        <div className="dir-list">
          {directories.map((dir) => {
            const backendProject = projectByPath.get(normalizePathKey(dir.path));
            const isIndexingThis = indexingPath === dir.path;
            const statusText = isIndexingThis
              ? 'indexing...'
              : backendProject?.status ?? dir.lastStatus;
            const fileCount =
              typeof backendProject?.indexed_files === 'number'
                ? backendProject.indexed_files
                : dir.indexedFiles;
            const errorText = backendProject?.error ?? dir.lastError;

            return (
              <div key={dir.path} className="dir-item">
                <div className="dir-info">
                  <div className="dir-name">{dir.name}</div>
                  <div className="dir-path">
                    <code>{dir.path}</code>
                  </div>
                  <div className="dir-meta">
                    Status: <strong>{statusText}</strong>
                    {fileCount !== null && ` · ${fileCount.toLocaleString()} files`}
                    {` · Last sync: ${formatSyncTime(dir.lastIndexedAt)}`}
                  </div>
                  {errorText && <div className="dir-error">{errorText}</div>}
                </div>
                <div className="dir-actions">
                  <button
                    type="button"
                    className="btn"
                    disabled={isBusy || backendState !== 'online'}
                    onClick={() => onIndexDirectory(dir)}
                  >
                    {isIndexingThis ? 'Indexing...' : 'Start Indexing'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger"
                    disabled={isBusy}
                    onClick={() => onRemoveDirectory(dir.path)}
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
  );
}
