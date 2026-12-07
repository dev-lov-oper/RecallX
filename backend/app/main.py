import os
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException

from .embeddings import TextEmbedder
from .metadata import MetadataStore
from .search import SearchRequest, SearchResponse, search
from .vector_store import TextChunkStore


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = Path(data_dir or os.environ.get("RECALLX_DATA_DIR", "data"))
        catalog = MetadataStore(directory / "catalog.sqlite3")
        embedder = None
        lock = Lock()

        def get_encoder():
            nonlocal embedder
            with lock:
                if embedder is None:
                    try:
                        embedder = TextEmbedder(local_files_only=True)
                    except OSError as exc:
                        raise HTTPException(503, "The cached RecallX embedding model is unavailable.") from exc
                return embedder

        with closing(TextChunkStore(directory / "chroma")) as vectors:
            app.state.search_resources = (get_encoder, catalog, vectors)
            yield

    app = FastAPI(title="RecallX API", lifespan=lifespan)

    @app.post("/search")
    def search_chunks(request: SearchRequest) -> SearchResponse:
        return search(request, *app.state.search_resources)

    return app

app = create_app()
