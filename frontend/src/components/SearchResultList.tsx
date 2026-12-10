import { SearchResultCard, type NormalizedSearchResult } from './SearchResultCard.tsx';

interface SearchResultListProps {
  results: NormalizedSearchResult[];
  canOpenFiles: boolean;
  onPreviewFile: (item: NormalizedSearchResult) => void;
  onOpenFile: (path: string) => void;
  onRevealFile: (path: string) => void;
}

export function SearchResultList({
  results,
  canOpenFiles,
  onPreviewFile,
  onOpenFile,
  onRevealFile,
}: SearchResultListProps) {
  return (
    <div className="results-list">
      {results.map((item) => (
        <SearchResultCard
          key={item.key}
          item={item}
          canOpenFiles={canOpenFiles}
          onPreviewFile={onPreviewFile}
          onOpenFile={onOpenFile}
          onRevealFile={onRevealFile}
        />
      ))}
    </div>
  );
}
