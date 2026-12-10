import type { ReactNode } from 'react';
import type {
  DocxBlock,
  HighlightSpan,
  MultimodalSearchResult,
  SearchResult,
  VisualSearchResult,
} from '../types/api.ts';

export interface NormalizedSearchResult {
  key: string;
  fileId: string;
  directoryId: number;
  project: string;
  path: string;
  relativePath: string;
  fileName: string;
  directoryPath: string;
  kind: string;
  resultType: 'text' | 'source' | 'ocr' | 'visual';
  extension: string;
  score: number;
  snippet: string;
  highlights: HighlightSpan[];
  chunkNumber?: number | null;
  startChar?: number | null;
  endChar?: number | null;
  pageNumber?: number | null;
  docxBlock?: DocxBlock | null;
  ocrConfidence?: number | null;
  matchedSources?: string[];
  sourceScores?: Record<string, number>;
  dimensions?: string | null;
  imageFormat?: string | null;
  sizeBytes?: number | null;
  modifiedNs?: number | null;
  pdfMetadata?: Record<string, string | number> | null;
  docxMetadata?: Record<string, string | number> | null;
  ocrMetadata?: Record<string, string | number> | null;
  sha256?: string | null;
  duplicateOf?: string | null;
}

function splitRelativePath(relativePath: string, explicitFileName?: string): {
  fileName: string;
  directoryPath: string;
} {
  const normalized = relativePath.replace(/\\/g, '/');
  const lastSlash = normalized.lastIndexOf('/');
  const derivedName = lastSlash >= 0 ? normalized.slice(lastSlash + 1) : normalized;
  const dirPart = lastSlash > 0 ? normalized.slice(0, lastSlash) : '.';
  return {
    fileName: explicitFileName?.trim() || derivedName || relativePath,
    directoryPath: dirPart,
  };
}

function inferResultType(kind: string, explicitType?: string): NormalizedSearchResult['resultType'] {
  if (explicitType === 'ocr' || explicitType === 'visual') {
    return explicitType;
  }
  if (kind === 'source') {
    return 'source';
  }
  if (kind === 'image') {
    return 'ocr';
  }
  return 'text';
}

export function fromSearchResult(item: SearchResult): NormalizedSearchResult {
  const { fileName, directoryPath } = splitRelativePath(item.relative_path);
  return {
    key: `${item.file_id}-${item.chunk_number}`,
    fileId: item.file_id,
    directoryId: item.directory_id,
    project: item.project,
    path: item.path,
    relativePath: item.relative_path,
    fileName,
    directoryPath,
    kind: item.kind,
    resultType: inferResultType(item.kind),
    extension: item.extension,
    score: item.score,
    snippet: item.snippet,
    highlights: item.highlights ?? [],
    chunkNumber: item.chunk_number,
    startChar: item.start_char,
    endChar: item.end_char,
    pageNumber: item.page_number,
    docxBlock: item.docx_block,
    ocrConfidence: item.ocr_confidence,
    modifiedNs: item.modified_ns,
    pdfMetadata: item.pdf_metadata,
    docxMetadata: item.docx_metadata,
    ocrMetadata: item.ocr_metadata,
  };
}

export function fromMultimodalResult(
  item: MultimodalSearchResult,
  index: number,
): NormalizedSearchResult {
  const { fileName, directoryPath } = splitRelativePath(item.relative_path, item.file_name);
  return {
    key: `${item.file_id}-${item.source_collection}-${item.chunk_number ?? index}`,
    fileId: item.file_id,
    directoryId: item.directory_id,
    project: item.project,
    path: item.path,
    relativePath: item.relative_path,
    fileName,
    directoryPath,
    kind: item.kind,
    resultType: inferResultType(item.kind, item.result_type),
    extension: item.extension,
    score: item.score,
    snippet: item.snippet,
    highlights: item.highlights ?? [],
    chunkNumber: item.chunk_number,
    startChar: item.start_char,
    endChar: item.end_char,
    pageNumber: item.page_number,
    docxBlock: item.docx_block,
    ocrConfidence: item.ocr_confidence,
    matchedSources: item.matched_sources,
    sourceScores: item.source_scores,
    dimensions: item.dimensions,
    imageFormat: item.image_format,
    sizeBytes: item.size_bytes,
    modifiedNs: item.modified_ns,
    pdfMetadata: item.pdf_metadata,
    docxMetadata: item.docx_metadata,
    ocrMetadata: item.ocr_metadata,
    sha256: item.sha256,
    duplicateOf: item.duplicate_of,
  };
}

export function fromVisualResult(item: VisualSearchResult): NormalizedSearchResult {
  const { fileName, directoryPath } = splitRelativePath(item.relative_path, item.file_name);
  return {
    key: `${item.file_id}-visual`,
    fileId: item.file_id,
    directoryId: item.directory_id,
    project: item.project,
    path: item.path,
    relativePath: item.relative_path,
    fileName,
    directoryPath,
    kind: item.kind,
    resultType: 'visual',
    extension: item.extension,
    score: item.score,
    snippet: '',
    highlights: [],
    dimensions: item.dimensions,
    imageFormat: item.format,
  };
}

function formatFileTypeLabel(item: NormalizedSearchResult): string {
  const ext = item.extension ? item.extension.toUpperCase() : '';
  switch (item.resultType) {
    case 'source':
      return ext ? `Code (${ext})` : 'Source Code';
    case 'ocr':
      return ext ? `OCR (${ext})` : 'Image OCR';
    case 'visual':
      return ext ? `Visual (${ext})` : 'Visual Image';
    default:
      return ext ? `Document (${ext})` : 'Document';
  }
}

function formatLocation(item: NormalizedSearchResult): string | null {
  const parts: string[] = [];

  if (typeof item.pageNumber === 'number') {
    parts.push(`Page ${item.pageNumber}`);
  }

  if (item.docxBlock) {
    if (item.docxBlock.kind === 'table_row' && item.docxBlock.table_number) {
      parts.push(`Table ${item.docxBlock.table_number}, Row ${item.docxBlock.row_number ?? 1}`);
    } else if (item.docxBlock.heading_path && item.docxBlock.heading_path.length > 0) {
      parts.push(item.docxBlock.heading_path.join(' > '));
    }
  }

  if (typeof item.chunkNumber === 'number') {
    const span =
      typeof item.startChar === 'number' && typeof item.endChar === 'number'
        ? ` (chars ${item.startChar}-${item.endChar})`
        : '';
    parts.push(`Chunk ${item.chunkNumber}${span}`);
  }

  if (item.dimensions) {
    const fmt = item.imageFormat ? ` ${item.imageFormat.toUpperCase()}` : '';
    parts.push(`${item.dimensions}${fmt}`);
  }

  return parts.length > 0 ? parts.join(' · ') : null;
}

function renderHighlightedSnippet(snippet: string, highlights: HighlightSpan[]): ReactNode {
  if (!snippet) {
    return null;
  }
  if (!Array.isArray(highlights) || highlights.length === 0) {
    return snippet;
  }

  const valid = highlights
    .filter(
      (span) =>
        typeof span.start === 'number' &&
        typeof span.end === 'number' &&
        span.start >= 0 &&
        span.end > span.start &&
        span.end <= snippet.length,
    )
    .sort((a, b) => a.start - b.start);

  if (valid.length === 0) {
    return snippet;
  }

  const nodes: ReactNode[] = [];
  let cursor = 0;

  for (let i = 0; i < valid.length; i += 1) {
    const span = valid[i];
    if (span.start < cursor) {
      continue;
    }
    if (span.start > cursor) {
      nodes.push(snippet.slice(cursor, span.start));
    }
    nodes.push(
      <mark key={`${span.start}-${span.end}-${i}`} className="snippet-mark">
        {snippet.slice(span.start, span.end)}
      </mark>,
    );
    cursor = span.end;
  }

  if (cursor < snippet.length) {
    nodes.push(snippet.slice(cursor));
  }

  return nodes;
}

function collectMetadataEntries(item: NormalizedSearchResult): Array<[string, string]> {
  const entries: Array<[string, string]> = [];
  entries.push(['File ID', item.fileId]);
  entries.push(['Full Path', item.path]);

  if (typeof item.modifiedNs === 'number' && item.modifiedNs > 0) {
    const date = new Date(item.modifiedNs / 1_000_000);
    if (!Number.isNaN(date.getTime())) {
      entries.push(['Modified', date.toLocaleString()]);
    }
  }
  if (typeof item.sizeBytes === 'number') {
    entries.push(['Size', `${item.sizeBytes.toLocaleString()} bytes`]);
  }
  if (item.sha256) {
    entries.push(['SHA-256', item.sha256.slice(0, 16) + '...']);
  }
  if (item.duplicateOf) {
    entries.push(['Duplicate Of', item.duplicateOf]);
  }

  const appendRecord = (prefix: string, record?: Record<string, string | number> | null) => {
    if (!record) {
      return;
    }
    for (const [k, v] of Object.entries(record)) {
      if (v !== null && v !== undefined && String(v).trim() !== '') {
        entries.push([`${prefix}.${k}`, String(v)]);
      }
    }
  };

  appendRecord('pdf', item.pdfMetadata);
  appendRecord('docx', item.docxMetadata);
  appendRecord('ocr', item.ocrMetadata);
  return entries;
}

interface SearchResultCardProps {
  item: NormalizedSearchResult;
  canOpenFiles: boolean;
  onPreviewFile: (item: NormalizedSearchResult) => void;
  onOpenFile: (path: string) => void;
  onRevealFile: (path: string) => void;
}

export function SearchResultCard({
  item,
  canOpenFiles,
  onPreviewFile,
  onOpenFile,
  onRevealFile,
}: SearchResultCardProps) {
  const location = formatLocation(item);
  const metadataEntries = collectMetadataEntries(item);
  const sourceScoreSummary =
    item.sourceScores && Object.keys(item.sourceScores).length > 0
      ? Object.entries(item.sourceScores)
          .map(([src, val]) => `${src}: ${val.toFixed(3)}`)
          .join(' · ')
      : null;

  return (
    <article className="result-item">
      <div className="result-header">
        <div className="result-title-group">
          <div className="result-filename-row">
            <span className="badge">{item.project}</span>
            <span className="badge badge-type">{formatFileTypeLabel(item)}</span>
            <strong className="result-filename">{item.fileName}</strong>
          </div>
          <div className="result-dir-path">
            <code>{item.directoryPath === '.' ? item.project : `${item.project}/${item.directoryPath}`}</code>
            {location && <span className="result-location"> · {location}</span>}
          </div>
        </div>

        <div className="result-right">
          <div className="relevance-group">
            <span className="score-tag">Score {item.score.toFixed(3)}</span>
            {typeof item.ocrConfidence === 'number' && (
              <span className="score-tag">OCR {(item.ocrConfidence * 100).toFixed(0)}%</span>
            )}
          </div>
          <div className="dir-actions">
            <button type="button" className="btn" onClick={() => onPreviewFile(item)}>
              Preview
            </button>
            {canOpenFiles && (
              <>
                <button type="button" className="btn" onClick={() => onOpenFile(item.path)}>
                  Open Original
                </button>
                <button type="button" className="btn" onClick={() => onRevealFile(item.path)}>
                  Reveal
                </button>
              </>
            )}
          </div>
        </div>
      </div>

      {item.snippet ? (
        <div className="result-snippet">{renderHighlightedSnippet(item.snippet, item.highlights)}</div>
      ) : (
        <div className="result-snippet result-snippet-muted">
          Visual image match{item.dimensions ? ` (${item.dimensions})` : ''}.
        </div>
      )}

      {(sourceScoreSummary || metadataEntries.length > 0) && (
        <details className="result-metadata-details">
          <summary>
            Source metadata
            {sourceScoreSummary ? ` (${sourceScoreSummary})` : ''}
          </summary>
          <div className="result-metadata-grid">
            {metadataEntries.map(([label, value]) => (
              <div key={label} className="result-metadata-row">
                <span className="result-metadata-key">{label}</span>
                <code className="result-metadata-val">{value}</code>
              </div>
            ))}
          </div>
        </details>
      )}
    </article>
  );
}
