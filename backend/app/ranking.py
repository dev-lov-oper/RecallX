"""Modular similarity filtering, deduplication, and file-level ranking for RecallX."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

RankingStrategy = Literal["max", "boosted_max", "average"]
RANKING_STRATEGIES: tuple[RankingStrategy, ...] = ("max", "boosted_max", "average")
FusionStrategy = Literal["rrf", "weighted_score"]
FUSION_STRATEGIES: tuple[FusionStrategy, ...] = ("rrf", "weighted_score")


@dataclass(frozen=True)
class RankingConfig:
    """Configurable controls for chunk deduplication and file relevance scoring."""

    strategy: RankingStrategy = "boosted_max"
    min_score: float | None = None
    max_chunks_per_file: int | None = None
    deduplicate_chunks: bool = True
    secondary_weight: float = 0.15
    secondary_decay: float = 0.5
    max_secondary_chunks: int = 3

    def __post_init__(self) -> None:
        if self.strategy not in RANKING_STRATEGIES:
            raise ValueError(f"strategy must be one of {RANKING_STRATEGIES}")
        if self.min_score is not None:
            if isinstance(self.min_score, bool) or not isinstance(self.min_score, (int, float)) or not isfinite(self.min_score):
                raise ValueError("min_score must be a finite number")
            if not -1.0 <= self.min_score <= 1.0:
                raise ValueError("min_score must be between -1.0 and 1.0")
        if self.max_chunks_per_file is not None:
            if type(self.max_chunks_per_file) is not int or self.max_chunks_per_file < 1:
                raise ValueError("max_chunks_per_file must be a positive integer")
        if isinstance(self.secondary_weight, bool) or not isfinite(self.secondary_weight) or self.secondary_weight < 0.0:
            raise ValueError("secondary_weight must be a non-negative finite number")
        if isinstance(self.secondary_decay, bool) or not isfinite(self.secondary_decay) or not 0.0 <= self.secondary_decay <= 1.0:
            raise ValueError("secondary_decay must be between 0.0 and 1.0")
        if type(self.max_secondary_chunks) is not int or self.max_secondary_chunks < 0:
            raise ValueError("max_secondary_chunks must be a non-negative integer")


@dataclass(frozen=True)
class RankedFileGroup:
    """Matching chunks for one file, ordered by descending chunk similarity."""

    file_id: str
    score: float
    chunks: tuple


@dataclass(frozen=True)
class HybridConfig:
    """Configurable parameters for merging semantic and keyword candidates."""

    strategy: FusionStrategy = "rrf"
    rrf_k: int = 60
    semantic_weight: float = 1.0
    keyword_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.strategy not in FUSION_STRATEGIES:
            raise ValueError(f"strategy must be one of {FUSION_STRATEGIES}")
        if type(self.rrf_k) is not int or self.rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        for name, weight in (("semantic_weight", self.semantic_weight), ("keyword_weight", self.keyword_weight)):
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight) or weight < 0.0:
                raise ValueError(f"{name} must be a non-negative finite number")
        if self.semantic_weight + self.keyword_weight <= 0.0:
            raise ValueError("semantic_weight + keyword_weight must be positive")


def score_file(chunk_scores: Sequence[float], config: RankingConfig) -> float:
    """Compute a file-level relevance score from descending chunk similarity scores."""
    if not chunk_scores:
        raise ValueError("chunk_scores must not be empty")
    top = chunk_scores[0]
    if config.strategy == "max":
        return top
    if config.strategy == "average":
        return sum(chunk_scores) / len(chunk_scores)
    # Scale multi-chunk support within the remaining headroom up to 1.0.
    headroom = max(0.0, 1.0 - top)
    if headroom == 0.0 or len(chunk_scores) == 1 or config.max_secondary_chunks == 0:
        return top
    support = sum(
        max(0.0, score) * config.secondary_weight * (config.secondary_decay ** index)
        for index, score in enumerate(chunk_scores[1 : 1 + config.max_secondary_chunks])
    )
    return top + headroom * min(1.0, support)


def deduplicate_results(items: Sequence, config: RankingConfig) -> list:
    """Filter weak hits, remove duplicate chunk/snippet entries, and sort by descending similarity."""
    ordered = sorted(items, key=lambda item: (-item.score, item.file_id, item.chunk_number))
    seen_chunks: set[tuple[str, int]] = set()
    seen_snippets: dict[str, set[str]] = {}
    per_file_counts: dict[str, int] = {}
    filtered: list = []

    for item in ordered:
        if config.min_score is not None and item.score < config.min_score:
            continue
        chunk_key = (item.file_id, item.chunk_number)
        if chunk_key in seen_chunks:
            continue
        if config.deduplicate_chunks:
            normalized_snippet = " ".join(item.snippet.split())
            file_snippets = seen_snippets.setdefault(item.file_id, set())
            if normalized_snippet in file_snippets:
                continue
            file_snippets.add(normalized_snippet)
        seen_chunks.add(chunk_key)
        if config.max_chunks_per_file is not None:
            count = per_file_counts.get(item.file_id, 0)
            if count >= config.max_chunks_per_file:
                continue
            per_file_counts[item.file_id] = count + 1
        filtered.append(item)
    return filtered


def group_by_file(items: Sequence, config: RankingConfig) -> list[RankedFileGroup]:
    """Deduplicate chunks, group them by file, and rank files by relevance score."""
    deduped = deduplicate_results(items, config)
    grouped: dict[str, list] = {}
    for item in deduped:
        grouped.setdefault(item.file_id, []).append(item)
    ranked = [
        RankedFileGroup(
            file_id=file_id,
            score=score_file([chunk.score for chunk in chunks], config),
            chunks=tuple(chunks),
        )
        for file_id, chunks in grouped.items()
    ]
    ranked.sort(key=lambda group: (-group.score, -group.chunks[0].score, group.file_id))
    return ranked


def rank_chunks(items: Sequence, config: RankingConfig, *, group_files: bool = False) -> list:
    """Return deduplicated chunks, optionally grouped and ordered by file relevance."""
    if not group_files:
        return deduplicate_results(items, config)
    return [chunk for group in group_by_file(items, config) for chunk in group.chunks]


def _with_score(item, score: float, sources: list[str] | None = None):
    if hasattr(item, "model_copy"):
        update: dict = {"score": score}
        if sources is not None and hasattr(item, "retrieval_sources"):
            update["retrieval_sources"] = sources
        return item.model_copy(update=update)
    return replace(item, score=score)


def _dedupe_by_chunk(items: Sequence) -> list:
    ordered = sorted(items, key=lambda item: (-item.score, item.file_id, item.chunk_number))
    seen: set[tuple[str, int]] = set()
    unique: list = []
    for item in ordered:
        key = (item.file_id, item.chunk_number)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def fuse_results(semantic_items: Sequence, keyword_items: Sequence, config: HybridConfig) -> list:
    """Merge semantic and keyword candidates without duplicates using RRF or weighted scores."""
    sem_list = _dedupe_by_chunk(semantic_items)
    kw_list = _dedupe_by_chunk(keyword_items)
    if not sem_list and not kw_list:
        return []

    sem_by_key = {(item.file_id, item.chunk_number): (rank, item) for rank, item in enumerate(sem_list, 1)}
    kw_by_key = {(item.file_id, item.chunk_number): (rank, item) for rank, item in enumerate(kw_list, 1)}
    all_keys = list(dict.fromkeys([*sem_by_key.keys(), *kw_by_key.keys()]))
    max_rrf = (config.semantic_weight + config.keyword_weight) / (config.rrf_k + 1)
    total_weight = config.semantic_weight + config.keyword_weight

    fused: list = []
    for key in all_keys:
        sem_entry = sem_by_key.get(key)
        kw_entry = kw_by_key.get(key)
        if config.strategy == "rrf":
            raw_score = 0.0
            if sem_entry is not None:
                raw_score += config.semantic_weight / (config.rrf_k + sem_entry[0])
            if kw_entry is not None:
                raw_score += config.keyword_weight / (config.rrf_k + kw_entry[0])
            score = raw_score / max_rrf
        else:
            sem_score = max(0.0, sem_entry[1].score) if sem_entry is not None else 0.0
            kw_score = max(0.0, kw_entry[1].score) if kw_entry is not None else 0.0
            score = (config.semantic_weight * sem_score + config.keyword_weight * kw_score) / total_weight
        representative = sem_entry[1] if sem_entry is not None else kw_entry[1]
        sources = [
            name
            for name, entry in (("semantic", sem_entry), ("keyword", kw_entry))
            if entry is not None
        ]
        fused.append(_with_score(representative, score, sources))

    fused.sort(key=lambda item: (-item.score, item.file_id, item.chunk_number))
    return fused
