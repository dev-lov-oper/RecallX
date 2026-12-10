import { useEffect, useState } from 'react';
import { ApiError, recallxApi } from '../services/api.ts';
import type { FilePreviewResponse } from '../types/api.ts';
import type { NormalizedSearchResult } from './SearchResultCard.tsx';

const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp']);

function base64ToBlobUrl(base64: string, mimeType: string): string {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: mimeType });
  return URL.createObjectURL(blob);
}

interface FilePreviewModalProps {
  item: NormalizedSearchResult;
  query: string;
  canOpenFiles: boolean;
  onClose: () => void;
  onOpenFile: (path: string) => void;
  onRevealFile: (path: string) => void;
}

export function FilePreviewModal({
  item,
  query,
  canOpenFiles,
  onClose,
  onOpenFile,
  onRevealFile,
}: FilePreviewModalProps) {
  const desktopBridge = window.recallx;
  const ext = item.extension.toLowerCase();
  const isImage = IMAGE_EXTENSIONS.has(ext) || item.resultType === 'visual';
  const isPdf = ext === '.pdf';

  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [textPreview, setTextPreview] = useState<FilePreviewResponse | null>(null);
  const [binaryUrl, setBinaryUrl] = useState<string | null>(null);
  const [pdfPage, setPdfPage] = useState<number>(
    typeof item.pageNumber === 'number' && item.pageNumber >= 1 ? item.pageNumber : 1,
  );

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  useEffect(() => {
    let active = true;
    let createdBlobUrl: string | null = null;
    const controller = new AbortController();

    async function loadPreview() {
      setIsLoading(true);
      setError(null);
      setTextPreview(null);
      setBinaryUrl(null);

      try {
        if ((isImage || isPdf) && desktopBridge) {
          const binary = await desktopBridge.readFilePreviewData(item.path);
          if (!active) {
            return;
          }
          if (binary.ok && binary.base64 && binary.mimeType) {
            createdBlobUrl = base64ToBlobUrl(binary.base64, binary.mimeType);
            setBinaryUrl(createdBlobUrl);
            setIsLoading(false);
            return;
          }
          if (isImage) {
            setError(binary.error ?? 'Unable to load image preview');
            setIsLoading(false);
            return;
          }
          // For PDFs that exceed binary limit, fall through to text preview.
        }

        if (isImage && !desktopBridge) {
          setError('Image preview is available in the Electron desktop app.');
          setIsLoading(false);
          return;
        }

        const preview = await recallxApi.getFilePreview(
          item.fileId,
          {
            chunk_number: item.chunkNumber,
            start_char: item.startChar,
            end_char: item.endChar,
            query,
            max_chars: 4500,
            context_chars: 1200,
          },
          { signal: controller.signal },
        );
        if (!active) {
          return;
        }
        setTextPreview(preview);
      } catch (err) {
        if (!active) {
          return;
        }
        if (err instanceof ApiError && err.code === 'ABORTED') {
          return;
        }
        setError(err instanceof Error ? err.message : 'Unable to load file preview');
      } finally {
        if (active) {
          setIsLoading(false);
        }
      }
    }

    void loadPreview();

    return () => {
      active = false;
      controller.abort();
      if (createdBlobUrl) {
        URL.revokeObjectURL(createdBlobUrl);
      }
    };
  }, [desktopBridge, isImage, isPdf, item, query]);

  const lines = textPreview ? textPreview.content.split(/\r?\n/) : [];

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Preview ${item.fileName}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="modal-card">
        <header className="modal-header">
          <div className="modal-title-group">
            <h3 className="modal-title">{item.fileName}</h3>
            <div className="modal-subtitle">
              <code>{item.path}</code>
              {isPdf && typeof item.pageNumber === 'number' && (
                <span> · Matched Page {item.pageNumber}</span>
              )}
            </div>
          </div>
          <div className="dir-actions">
            {canOpenFiles && (
              <>
                <button type="button" className="btn" onClick={() => onOpenFile(item.path)}>
                  Open Original File
                </button>
                <button type="button" className="btn" onClick={() => onRevealFile(item.path)}>
                  Reveal
                </button>
              </>
            )}
            <button type="button" className="btn" onClick={onClose}>
              Close
            </button>
          </div>
        </header>

        <div className="modal-body">
          {isLoading && (
            <div className="loading-banner">
              <span className="spinner" aria-hidden="true" />
              <span>Loading preview...</span>
            </div>
          )}

          {error && (
            <p className="dir-error" role="alert">
              {error}
            </p>
          )}

          {!isLoading && !error && binaryUrl && isImage && (
            <div className="preview-image-wrap">
              <img src={binaryUrl} alt={item.fileName} className="preview-image" />
              {item.snippet && (
                <div className="preview-ocr-box">
                  <strong>OCR Text:</strong> {item.snippet}
                </div>
              )}
            </div>
          )}

          {!isLoading && !error && binaryUrl && isPdf && (
            <div className="preview-pdf-wrap">
              <div className="preview-pdf-bar">
                <span>
                  Viewing page{' '}
                  <input
                    type="number"
                    min={1}
                    value={pdfPage}
                    onChange={(e) => {
                      const next = Number.parseInt(e.target.value, 10);
                      if (Number.isFinite(next) && next >= 1) {
                        setPdfPage(next);
                      }
                    }}
                    className="input pdf-page-input"
                    aria-label="PDF page number"
                  />
                </span>
                <span className="preview-meta-note">
                  Use Open Original File to launch in your default PDF reader.
                </span>
              </div>
              <iframe
                key={pdfPage}
                title={`PDF preview of ${item.fileName}`}
                src={`${binaryUrl}#page=${pdfPage}`}
                className="preview-pdf-frame"
              />
            </div>
          )}

          {!isLoading && !error && textPreview && (
            <div className="preview-code-wrap">
              <div className="preview-code-meta">
                <span>
                  Lines {textPreview.start_line}–{textPreview.end_line} of {textPreview.total_lines}
                </span>
                {textPreview.stale && (
                  <span className="dir-error">File changed on disk since last index</span>
                )}
              </div>
              <pre className="preview-code-pre">
                {lines.map((line, idx) => {
                  const lineNo = textPreview.start_line + idx;
                  const isTarget = lineNo === textPreview.target_line;
                  return (
                    <div
                      key={lineNo}
                      className={`preview-code-line ${isTarget ? 'target-line' : ''}`}
                    >
                      <span className="preview-line-num">{lineNo}</span>
                      <span className="preview-line-text">{line || ' '}</span>
                    </div>
                  );
                })}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
