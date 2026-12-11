"""Local CPU CLIP image and text embeddings in a shared visual-semantic space."""

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import batched
from math import isfinite
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sentence_transformers import SentenceTransformer

from .filesystem import read_regular_file
from .scanner import ScannedFile

CLIP_MODEL_ID = "sentence-transformers/clip-ViT-B-32"
CLIP_MODEL_REVISION = "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"
CLIP_EMBEDDING_DIM = 512

_CLIP_LOCK = Lock()
_CLIP_CACHE: dict[tuple[str, str, bool], SentenceTransformer] = {}


def _get_clip_model(local_files_only: bool) -> SentenceTransformer:
    if not isinstance(SentenceTransformer, type):
        return SentenceTransformer(
            CLIP_MODEL_ID,
            revision=CLIP_MODEL_REVISION,
            device="cpu",
            local_files_only=local_files_only,
        )
    key = (CLIP_MODEL_ID, CLIP_MODEL_REVISION, local_files_only)
    with _CLIP_LOCK:
        model = _CLIP_CACHE.get(key)
        if model is None:
            model = SentenceTransformer(
                CLIP_MODEL_ID,
                revision=CLIP_MODEL_REVISION,
                device="cpu",
                local_files_only=local_files_only,
            )
            _CLIP_CACHE[key] = model
        return model


@dataclass(frozen=True)
class EmbeddedImage:
    file: ScannedFile
    vector: list[float]


@dataclass(frozen=True)
class VisualMatch:
    file: ScannedFile
    score: float


def validate_clip_vector(vector: Sequence[float], *, expected_dim: int = CLIP_EMBEDDING_DIM) -> list[float]:
    """Validate that an embedding has the expected CLIP dimension, finite values, and nonzero norm."""
    values = [float(x) for x in vector]
    if len(values) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dimensional CLIP embedding, got {len(values)}")
    if not all(isfinite(x) for x in values) or not any(values):
        raise ValueError(f"CLIP requires a nonzero vector of {expected_dim} finite values")
    return values


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute normalized cosine similarity between two CLIP embeddings."""
    a = np.asarray(validate_clip_vector(left), dtype=np.float64)
    b = np.asarray(validate_clip_vector(right), dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        raise ValueError("CLIP requires nonzero vectors for cosine similarity")
    return float(np.dot(a, b) / denom)


def _open_image_from_bytes(data: bytes) -> tuple[str, Image.Image]:
    if not data:
        raise ValueError("Cannot encode empty image data")
    try:
        with Image.open(BytesIO(data)) as img:
            img_format = img.format or "UNKNOWN"
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            return img_format, rgb
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Unreadable or corrupt image data: {exc}") from exc


def inspect_image_bytes(data: bytes) -> tuple[str, int, int]:
    """Decode encoded image bytes and return normalized (format, width, height)."""
    img_format, rgb = _open_image_from_bytes(data)
    try:
        width, height = rgb.size
        return img_format, width, height
    finally:
        rgb.close()


def _decode_rgb_image(source: Path | str | bytes | Image.Image) -> Image.Image:
    if isinstance(source, Image.Image):
        oriented = ImageOps.exif_transpose(source)
        return oriented.convert("RGB")
    if isinstance(source, (Path, str)):
        data = read_regular_file(Path(source))
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        raise TypeError(f"Unsupported image input type: {type(source).__name__}")
    _, rgb = _open_image_from_bytes(data)
    return rgb


class ClipEmbedder:
    """Shared local CLIP encoder mapping images and text queries into a 512-d cosine space."""

    model_id = CLIP_MODEL_ID
    model_revision = CLIP_MODEL_REVISION
    embedding_dimension = CLIP_EMBEDDING_DIM

    def __init__(self, batch_size: int = 16, *, local_files_only: bool = False, query_cache_size: int = 256):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._batch_size = batch_size
        self._model = _get_clip_model(local_files_only)
        self._query_cache_size = max(0, int(query_cache_size))
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_lock = Lock()

    def _encode_batch(self, inputs: list) -> list[list[float]]:
        vectors = self._model.encode(
            inputs,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [validate_clip_vector(vec) for vec in np.asarray(vectors).tolist()]

    def encode_images(self, images: Iterable[Path | str | bytes | Image.Image]) -> Iterator[list[float]]:
        """Encode PIL images, file paths, or encoded image bytes in batch order."""
        for batch in batched(images, self._batch_size):
            decoded: list[Image.Image] = []
            try:
                for item in batch:
                    decoded.append(_decode_rgb_image(item))
                yield from self._encode_batch(decoded)
            finally:
                for img in decoded:
                    img.close()

    def encode_image(self, image: Path | str | bytes | Image.Image) -> list[float]:
        """Encode one image into a normalized 512-dimensional CLIP vector."""
        return next(self.encode_images([image]))

    def embed_images(self, files: Iterable[ScannedFile]) -> Iterator[EmbeddedImage]:
        """Safely read and encode scanned image files while preserving file metadata."""
        for batch in batched(files, self._batch_size):
            decoded: list[Image.Image] = []
            try:
                for file in batch:
                    data = read_regular_file(file.path, expected_stat=(file.size_bytes, file.modified_ns))
                    decoded.append(_decode_rgb_image(data))
                vectors = self._encode_batch(decoded)
            finally:
                for img in decoded:
                    img.close()
            for file, vector in zip(batch, vectors, strict=True):
                yield EmbeddedImage(file=file, vector=vector)

    def embed_query(self, query: str) -> list[float]:
        """Encode a natural-language text query into the shared 512-d CLIP space."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must contain text")
        normalized = query.strip()
        if self._query_cache_size > 0:
            with self._query_lock:
                cached = self._query_cache.get(normalized)
                if cached is not None:
                    self._query_cache.move_to_end(normalized)
                    return list(cached)
        vector = self._encode_batch([normalized])[0]
        if self._query_cache_size > 0:
            with self._query_lock:
                self._query_cache[normalized] = list(vector)
                if len(self._query_cache) > self._query_cache_size:
                    self._query_cache.popitem(last=False)
        return vector


def rank_visual_matches(
    query: str,
    images: Sequence[EmbeddedImage],
    embedder: ClipEmbedder,
    *,
    limit: int | None = None,
) -> list[VisualMatch]:
    """Validate vectors and rank precomputed image embeddings against a CLIP text query."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if not images:
        return []
    query_vector = validate_clip_vector(embedder.embed_query(query))
    scored = [
        VisualMatch(file=item.file, score=cosine_similarity(query_vector, item.vector))
        for item in images
    ]
    scored.sort(key=lambda match: (-match.score, str(match.file.path)))
    return scored if limit is None else scored[:limit]
