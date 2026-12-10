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
  onBackendStatus: (callback: (status: BackendLifecycleStatus) => void) => () => void;
  selectFolder: (options?: { title?: string }) => Promise<{
    canceled: boolean;
    folderPath: string | null;
    error?: string;
  }>;
  openFile: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
  revealFile: (filePath: string) => Promise<{ ok: boolean; error?: string }>;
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
