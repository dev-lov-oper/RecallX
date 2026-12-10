export type SearchMode = 'hybrid' | 'semantic' | 'keyword' | 'multimodal' | 'images';

export interface DocxBlock {
  kind: 'paragraph' | 'heading' | 'table_row';
  start: number;
  end: number;
  heading_path: string[];
  heading_level?: number | null;
  table_number?: number | null;
  row_number?: number | null;
}

export interface HealthResponse {
  status: string;
  indexed_chunks: number;
}

export interface ProjectInfo {
  directory_id: number;
  name: string;
  path: string;
  status: string;
  error: string | null;
  indexed_files: number;
}

export interface ProjectsResponse {
  projects: ProjectInfo[];
}

export interface IndexProjectResponse extends ProjectInfo {
  errors: number;
}

export interface HighlightSpan {
  start: number;
  end: number;
  text: string;
}

export interface SearchRequestPayload {
  query: string;
  limit?: number;
  offset?: number;
  project?: string | number | Array<string | number> | null;
  extension?: string | string[] | null;
  file_type?: string | string[] | null;
  category?: string | string[] | null;
  directory?: string | string[] | null;
  modified_after?: string | number | null;
  modified_before?: string | number | null;
  group_by_file?: boolean;
  snippet_length?: number;
}

export interface SearchResult {
  file_id: string;
  directory_id: number;
  project: string;
  path: string;
  relative_path: string;
  kind: string;
  extension: string;
  modified_ns: number;
  chunk_number: number;
  start_char: number;
  end_char: number;
  snippet: string;
  highlighted_snippet: string;
  highlights: HighlightSpan[];
  snippet_start_char: number;
  snippet_end_char: number;
  score: number;
  page_number?: number | null;
  pdf_metadata?: Record<string, string | number> | null;
  docx_metadata?: Record<string, string | number> | null;
  docx_block?: DocxBlock | null;
  ocr_confidence?: number | null;
  ocr_metadata?: Record<string, string | number> | null;
}

export interface PaginatedSearchResponse {
  results: SearchResult[];
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface MultimodalSearchResult {
  file_id: string;
  directory_id: number;
  project_id: number;
  project: string;
  path: string;
  file_uri: string;
  relative_path: string;
  file_name: string;
  kind: string;
  result_type: string;
  extension: string;
  modified_ns: number;
  source_collection: string;
  matched_sources: string[];
  source_scores: Record<string, number>;
  score: number;
  chunk_number?: number | null;
  start_char?: number | null;
  end_char?: number | null;
  snippet: string;
  highlighted_snippet: string;
  highlights: HighlightSpan[];
  snippet_start_char?: number | null;
  snippet_end_char?: number | null;
  page_number?: number | null;
  pdf_metadata?: Record<string, string | number> | null;
  docx_metadata?: Record<string, string | number> | null;
  docx_block?: DocxBlock | null;
  ocr_confidence?: number | null;
  ocr_metadata?: Record<string, string | number> | null;
  image_format?: string | null;
  width?: number | null;
  height?: number | null;
  dimensions?: string | null;
  size_bytes?: number | null;
  sha256?: string | null;
  duplicate_of?: string | null;
}

export interface MultimodalSearchResponse {
  results: MultimodalSearchResult[];
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface VisualSearchResult {
  file_id: string;
  directory_id: number;
  project_id: number;
  project: string;
  path: string;
  file_uri: string;
  relative_path: string;
  file_name: string;
  kind: string;
  extension: string;
  format: string;
  width: number;
  height: number;
  dimensions: string;
  score: number;
}

export interface VisualSearchResponse {
  results: VisualSearchResult[];
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface FilePreviewResponse {
  file_id: string;
  directory_id: number;
  project: string;
  path: string;
  relative_path: string;
  file_name: string;
  kind: string;
  extension: string;
  modified_ns: number;
  chunk_number: number | null;
  start_char: number;
  end_char: number;
  start_line: number;
  end_line: number;
  target_line: number;
  total_chars: number;
  total_lines: number;
  truncated_before: boolean;
  truncated_after: boolean;
  stale: boolean;
  content: string;
  highlighted_content: string;
  highlights: HighlightSpan[];
}
