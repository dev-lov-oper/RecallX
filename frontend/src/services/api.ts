import type {
  FilePreviewResponse,
  HealthResponse,
  IndexProjectResponse,
  MultimodalSearchResponse,
  PaginatedSearchResponse,
  ProjectInfo,
  ProjectsResponse,
  SearchMode,
  SearchRequestPayload,
  VisualSearchResponse,
} from '../types/api.ts';
import type { AuthorizedDirectory } from '../../vite-env.d.ts';

export type ApiErrorCode =
  | 'TIMEOUT'
  | 'UNAVAILABLE'
  | 'HTTP_ERROR'
  | 'ABORTED'
  | 'INVALID_RESPONSE';

export class ApiError extends Error {
  readonly code: ApiErrorCode;
  readonly status?: number;
  readonly details?: unknown;

  constructor(code: ApiErrorCode, message: string, status?: number, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'DELETE';
  body?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
}

const DEFAULT_TIMEOUT_MS = 10000;

const SEARCH_ENDPOINTS: Record<SearchMode, string> = {
  semantic: '/search',
  keyword: '/search/keyword',
  hybrid: '/search/hybrid',
  multimodal: '/search/multimodal',
  images: '/search/images',
};

async function request<T>(endpoint: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, timeoutMs = DEFAULT_TIMEOUT_MS, signal } = options;

  if (signal?.aborted) {
    throw new ApiError('ABORTED', 'Request was cancelled');
  }

  const desktopBridge = window.recallx;
  if (desktopBridge) {
    const response = await desktopBridge.apiRequest<T>({
      method,
      path: endpoint,
      body,
      timeoutMs,
    });

    if (signal?.aborted) {
      throw new ApiError('ABORTED', 'Request was cancelled');
    }

    if (!response.ok) {
      if (response.code === 'TIMEOUT') {
        throw new ApiError('TIMEOUT', response.error ?? 'Request timed out');
      }
      if (response.code === 'UNAVAILABLE') {
        throw new ApiError('UNAVAILABLE', response.error ?? 'RecallX backend is unavailable');
      }
      throw new ApiError(
        'HTTP_ERROR',
        response.error ?? `Backend request failed (HTTP ${response.status ?? 'unknown'})`,
        response.status,
        response.data,
      );
    }

    return response.data as T;
  }

  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  signal?.addEventListener('abort', onExternalAbort, { once: true });

  const timeoutHandle = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const fetchOptions: RequestInit = {
      method,
      signal: controller.signal,
      headers: body !== undefined && method !== 'GET' ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined && method !== 'GET' ? JSON.stringify(body) : undefined,
    };

    const response = await fetch(`/api${endpoint}`, fetchOptions);
    const text = await response.text();
    let parsed: unknown = null;
    if (text.length > 0) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = text;
      }
    }

    if (!response.ok) {
      const detail =
        parsed &&
        typeof parsed === 'object' &&
        'detail' in parsed &&
        typeof (parsed as { detail?: unknown }).detail === 'string'
          ? (parsed as { detail: string }).detail
          : `Backend returned HTTP ${response.status}`;
      throw new ApiError('HTTP_ERROR', detail, response.status, parsed);
    }

    return parsed as T;
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      if (timedOut) {
        throw new ApiError('TIMEOUT', `Request timed out after ${timeoutMs}ms`);
      }
      throw new ApiError('ABORTED', 'Request was cancelled');
    }
    throw new ApiError(
      'UNAVAILABLE',
      error instanceof Error ? error.message : 'RecallX backend is unavailable',
    );
  } finally {
    window.clearTimeout(timeoutHandle);
    signal?.removeEventListener('abort', onExternalAbort);
  }
}

export const recallxApi = {
  getHealth(options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>): Promise<HealthResponse> {
    return request<HealthResponse>('/health', { ...options, method: 'GET' });
  },

  getProjects(options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>): Promise<ProjectsResponse> {
    return request<ProjectsResponse>('/projects', { ...options, method: 'GET' });
  },

  getProject(
    directoryId: number,
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<ProjectInfo> {
    return request<ProjectInfo>(`/projects/${directoryId}`, { ...options, method: 'GET' });
  },

  async indexAuthorizedDirectory(
    dirPath: string,
    projectName?: string,
  ): Promise<{ result: IndexProjectResponse; directories: AuthorizedDirectory[] }> {
    const desktopBridge = window.recallx;
    if (!desktopBridge) {
      throw new ApiError(
        'UNAVAILABLE',
        'Directory indexing is restricted to authorized folders in the Electron desktop app',
      );
    }
    const response = await desktopBridge.indexDirectory(dirPath, projectName);
    if (!response.ok || !response.result) {
      throw new ApiError('HTTP_ERROR', response.error ?? 'Failed to index directory');
    }
    return {
      result: response.result as IndexProjectResponse,
      directories: response.directories,
    };
  },

  search(
    mode: 'hybrid' | 'semantic' | 'keyword',
    payload: SearchRequestPayload,
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<PaginatedSearchResponse> {
    return request<PaginatedSearchResponse>(SEARCH_ENDPOINTS[mode], {
      ...options,
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 20000,
    });
  },

  searchMultimodal(
    payload: SearchRequestPayload,
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<MultimodalSearchResponse> {
    return request<MultimodalSearchResponse>(SEARCH_ENDPOINTS.multimodal, {
      ...options,
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 25000,
    });
  },

  searchImages(
    payload: SearchRequestPayload,
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<VisualSearchResponse> {
    return request<VisualSearchResponse>('/search/images', {
      ...options,
      method: 'POST',
      body: payload,
      timeoutMs: options?.timeoutMs ?? 20000,
    });
  },

  getSuggestions(
    query: string,
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<unknown> {
    const encoded = encodeURIComponent(query);
    return request<unknown>(`/suggestions?q=${encoded}`, { ...options, method: 'GET' });
  },

  getFilePreview(
    fileId: string,
    params: {
      chunk_number?: number | null;
      start_char?: number | null;
      end_char?: number | null;
      query?: string;
      max_chars?: number;
      context_chars?: number;
    } = {},
    options?: Pick<RequestOptions, 'timeoutMs' | 'signal'>,
  ): Promise<FilePreviewResponse> {
    const search = new URLSearchParams();
    if (typeof params.chunk_number === 'number') {
      search.set('chunk_number', String(params.chunk_number));
    }
    if (typeof params.start_char === 'number') {
      search.set('start_char', String(params.start_char));
    }
    if (typeof params.end_char === 'number') {
      search.set('end_char', String(params.end_char));
    }
    if (params.query && params.query.trim()) {
      search.set('query', params.query.trim());
    }
    if (typeof params.max_chars === 'number') {
      search.set('max_chars', String(params.max_chars));
    }
    if (typeof params.context_chars === 'number') {
      search.set('context_chars', String(params.context_chars));
    }
    const qs = search.toString();
    const encodedId = encodeURIComponent(fileId);
    return request<FilePreviewResponse>(
      `/files/${encodedId}/preview${qs ? `?${qs}` : ''}`,
      { ...options, method: 'GET' },
    );
  },
};
