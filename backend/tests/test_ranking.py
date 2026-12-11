from dataclasses import dataclass
from unittest import TestCase

from backend.app.ranking import (
    HybridConfig,
    RankingConfig,
    apply_ranking_signals,
    compute_metadata_boost,
    deduplicate_results,
    fuse_results,
    group_by_file,
    rank_chunks,
    score_file,
)


@dataclass(frozen=True)
class _Item:
    file_id: str
    chunk_number: int
    snippet: str
    score: float
    relative_path: str = ""
    modified_ns: int | None = None


class RankingTest(TestCase):
    def test_config_validation(self):
        for kwargs in (
            {"strategy": "unknown"},
            {"min_score": True},
            {"min_score": float("nan")},
            {"min_score": 1.5},
            {"max_chunks_per_file": 0},
            {"max_chunks_per_file": True},
            {"secondary_weight": -0.1},
            {"secondary_decay": 1.2},
            {"max_secondary_chunks": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RankingConfig(**kwargs)

    def test_deduplication_min_score_and_per_file_cap(self):
        items = [
            _Item("a", 1, "alpha   beta", 0.90),
            _Item("a", 1, "alpha   beta", 0.85),  # duplicate chunk key
            _Item("a", 2, "alpha beta", 0.82),    # duplicate normalized snippet in same file
            _Item("a", 3, "gamma delta", 0.78),
            _Item("b", 1, "alpha beta", 0.75),    # same text in different file is preserved
            _Item("c", 1, "weak hit", 0.30),
        ]
        config = RankingConfig(min_score=0.5, max_chunks_per_file=1)
        result = deduplicate_results(items, config)
        self.assertEqual([(r.file_id, r.chunk_number) for r in result], [("a", 1), ("b", 1)])

        uncapped = deduplicate_results(items, RankingConfig(min_score=0.5))
        self.assertEqual([(r.file_id, r.chunk_number) for r in uncapped], [("a", 1), ("a", 3), ("b", 1)])

    def test_file_scoring_and_grouping_prioritizes_multi_chunk_relevance(self):
        items = [
            _Item("single_hit", 1, "isolated match", 0.82),
            _Item("rich_file", 1, "first match", 0.80),
            _Item("rich_file", 2, "second match", 0.79),
            _Item("rich_file", 3, "third match", 0.78),
        ]
        boosted = group_by_file(items, RankingConfig(strategy="boosted_max"))
        self.assertEqual([g.file_id for g in boosted], ["rich_file", "single_hit"])
        self.assertGreater(boosted[0].score, boosted[1].score)
        self.assertLessEqual(boosted[0].score, 1.0)
        self.assertEqual([c.chunk_number for c in boosted[0].chunks], [1, 2, 3])

        max_only = group_by_file(items, RankingConfig(strategy="max"))
        self.assertEqual([g.file_id for g in max_only], ["single_hit", "rich_file"])
        self.assertEqual(max_only[0].score, 0.82)

        avg = group_by_file(items, RankingConfig(strategy="average"))
        self.assertAlmostEqual(avg[1].score, (0.80 + 0.79 + 0.78) / 3)

        flattened = rank_chunks(items, RankingConfig(strategy="boosted_max"), group_files=True)
        self.assertEqual(
            [(c.file_id, c.chunk_number) for c in flattened],
            [("rich_file", 1), ("rich_file", 2), ("rich_file", 3), ("single_hit", 1)],
        )
        self.assertEqual(score_file([0.99, 0.98], RankingConfig(strategy="boosted_max")) > 0.99, True)

    def test_hybrid_config_and_rrf_weighted_fusion(self):
        for kwargs in (
            {"strategy": "unknown"},
            {"rrf_k": 0},
            {"rrf_k": True},
            {"semantic_weight": -0.1},
            {"keyword_weight": True},
            {"semantic_weight": 0.0, "keyword_weight": 0.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HybridConfig(**kwargs)

        sem = [
            _Item("sem_only", 1, "semantic top", 0.92),
            _Item("overlap", 1, "dual match", 0.85),
        ]
        kw = [
            _Item("overlap", 1, "dual match", 0.80),
            _Item("kw_only", 1, "keyword second", 0.70),
        ]
        rrf = fuse_results(sem, kw, HybridConfig(strategy="rrf", rrf_k=60))
        self.assertEqual([(r.file_id, r.chunk_number) for r in rrf], [("overlap", 1), ("sem_only", 1), ("kw_only", 1)])
        self.assertGreater(rrf[0].score, rrf[1].score)
        self.assertLessEqual(rrf[0].score, 1.0)

        weighted = fuse_results(
            sem, kw, HybridConfig(strategy="weighted_score", semantic_weight=0.25, keyword_weight=0.75)
        )
        self.assertEqual(weighted[0].file_id, "overlap")
        self.assertAlmostEqual(weighted[0].score, 0.25 * 0.85 + 0.75 * 0.80)

    def test_metadata_boost_diversity_penalty_and_duplicate_suppression(self):
        for kwargs in (
            {"metadata_weight": -0.1},
            {"metadata_weight": 1.2},
            {"recency_weight": True},
            {"diversity_penalty": 1.5},
            {"suppress_duplicates": "yes"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RankingConfig(**kwargs)

        now_ns = 1_700_000_000_000_000_000
        old_ns = now_ns - 365 * 86_400_000_000_000
        items = [
            _Item("noisy", 1, "stripe webhook release notes", 0.75, "docs/changelog.md", old_ns),
            _Item("target", 1, "handle stripe event", 0.72, "src/stripe_webhook.py", now_ns),
        ]
        boosted = apply_ranking_signals(
            items,
            "stripe webhook",
            RankingConfig(metadata_weight=0.35, recency_weight=0.2),
            now_ns=now_ns,
        )
        ranked = rank_chunks(boosted, RankingConfig(metadata_weight=0.35))
        self.assertEqual([r.file_id for r in ranked], ["target", "noisy"])
        self.assertGreater(compute_metadata_boost(items[1], "stripe webhook"), 0.8)

        # Cross-file duplicate suppression & diversity penalty
        dup_and_multi = [
            _Item("orig", 1, "shared architecture overview", 0.90, "architecture.md"),
            _Item("copy1", 1, "shared architecture   overview", 0.89, "backups/copy1.md"),
            _Item("orig", 2, "second chunk from orig", 0.85, "architecture.md"),
            _Item("other", 1, "service boundaries guide", 0.78, "boundaries.md"),
        ]
        diverse = deduplicate_results(
            dup_and_multi,
            RankingConfig(suppress_duplicates=True, diversity_penalty=0.3, min_score=0.5),
        )
        self.assertEqual(
            [(r.file_id, r.chunk_number) for r in diverse],
            [("orig", 1), ("other", 1), ("orig", 2)],
        )
