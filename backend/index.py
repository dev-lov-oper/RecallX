"""Command-line entry point for indexing one selected directory."""

import argparse
import sys
from contextlib import closing
from pathlib import Path

from .app.embeddings import TextEmbedder
from .app.indexing import IndexProgress, index_directory
from .app.metadata import MetadataStore
from .app.vector_store import TextChunkStore


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory to index recursively")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="local SQLite and Chroma storage directory")
    parser.add_argument("--offline", action="store_true", help="use cached model weights only")
    args = parser.parse_args(argv)
    last = None

    def display(event: IndexProgress):
        nonlocal last
        last = event
        detail = " ".join(str(value) for value in (event.path, event.outcome, event.error) if value)
        print(f"[{event.completed}/{event.total}] {event.stage} {detail}".rstrip(), flush=True)

    try:
        catalog = MetadataStore(args.data_dir / "catalog.sqlite3")
        embedder = TextEmbedder(local_files_only=args.offline)
        with closing(TextChunkStore(args.data_dir / "chroma")) as vectors:
            index_directory(args.directory.absolute(), catalog, embedder, vectors, on_progress=display)
    except KeyboardInterrupt:
        print("Indexing interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1
    return int(last.errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
