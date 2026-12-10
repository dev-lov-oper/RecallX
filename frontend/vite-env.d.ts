/// <reference types="vite/client" />

export type RecallXWindowAction =
  | 'minimize'
  | 'maximize'
  | 'unmaximize'
  | 'toggle-maximize'
  | 'close';

export type BackendLifecycleState = 'stopped' | 'starting' | 'online' | 'error';

export interface BackendLifecycleStatus {
  readonly state: BackendLifecycleState;
  readonly message: string;
  readonly error: string | null;
  readonly managed: boolean;
  readonly baseUrl: string;
  readonly pid: number | null;
  readonly indexedChunks: number | null;
}

export interface AuthorizedDirectory {
  readonly path: string;
  readonly name: string;
  readonly addedAt: string;
  readonly lastIndexedAt: string | null;
  readonly lastStatus: string;
  readonly indexedFiles: number | null;
  readonly lastError: string | null;
}

export interface ApiBridgeResponse<T = unknown> {
  readonly ok: boolean;
  readonly status?: number;
  readonly code?: 'TIMEOUT' | 'UNAVAILABLE' | 'HTTP_ERROR' | 'INVALID_REQUEST' | 'FORBIDDEN_ROUTE';
  readonly error?: string;
  readonly data?: T;
}

export interface RecallXDesktopBridge {
  readonly isElectron: boolean;
  readonly platform: string;
  readonly versions: {
    readonly electron: string;
    readonly chrome: string;
    readonly node: string;
  };
  pingBackend: () => Promise<{ ok: boolean; status?: number; data?: unknown; error?: string }>;
  getBackendStatus: () => Promise<BackendLifecycleStatus>;
  restartBackend: () => Promise<BackendLifecycleStatus>;
  apiRequest: <T = unknown>(options: {
    method?: 'GET' | 'POST' | 'DELETE';
    path: string;
    body?: unknown;
    timeoutMs?: number;
  }) => Promise<ApiBridgeResponse<T>>;
  onBackendStatus: (callback: (status: BackendLifecycleStatus) => void) => () => void;
  selectFolder: (options?: { title?: string }) => Promise<{
    canceled: boolean;
    folderPath: string | null;
    error?: string;
  }>;
  listDirectories: () => Promise<{ ok: boolean; directories: AuthorizedDirectory[] }>;
  addDirectory: (options?: { title?: string }) => Promise<{
    canceled: boolean;
    directory: AuthorizedDirectory | null;
    directories: AuthorizedDirectory[];
    error?: string;
  }>;
  removeDirectory: (dirPath: string) => Promise<{
    ok: boolean;
    directories: AuthorizedDirectory[];
    error?: string;
  }>;
  indexDirectory: (
    dirPath: string,
    projectName?: string,
  ) => Promise<{
    ok: boolean;
    result?: unknown;
    error?: string;
    directories: AuthorizedDirectory[];
  }>;
  openFile: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
  revealFile: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
  readFilePreviewData: (filePath: string) => Promise<{
    ok: boolean;
    kind?: 'pdf' | 'image';
    mimeType?: string;
    base64?: string;
    error?: string;
  }>;
  getAppInfo: () => Promise<{
    name: string;
    version: string;
    isPackaged: boolean;
    platform: string;
  }>;
  windowControl: (action: RecallXWindowAction) => Promise<{
    ok: boolean;
    isMaximized?: boolean;
    error?: string;
  }>;
  openExternalUrl: (url: string) => Promise<{ ok: boolean; error?: string }>;
}

declare global {
  interface Window {
    recallx?: RecallXDesktopBridge;
  }
}
