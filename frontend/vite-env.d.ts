/// <reference types="vite/client" />

export interface RecallXDesktopBridge {
  readonly isElectron: boolean;
  readonly platform: string;
  readonly versions: {
    readonly electron: string;
    readonly chrome: string;
    readonly node: string;
  };
  pingBackend: () => Promise<{ ok: boolean; status?: number; data?: unknown; error?: string }>;
}

declare global {
  interface Window {
    recallx?: RecallXDesktopBridge;
  }
}
