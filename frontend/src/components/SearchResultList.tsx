import { SearchResultCard, type NormalizedSearchResult } from './SearchResultCard.tsx';

interface SearchResultListProps {
  results: NormalizedSearchResult[];
  canOpenFiles: boolean;
  onOpenFile: (path: string) => void;
  onRevealFile: (path: string) => void;
}

export function SearchResultList({
  results,
  canOpenFiles,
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
          onOpenFile={onOpenFile}
          onRevealFile={onRevealFile}
        />
      ))}
    </div>
  );
}
