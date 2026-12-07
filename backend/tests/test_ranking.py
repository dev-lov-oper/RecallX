from dataclasses import dataclass
from unittest import TestCase

from backend.app.ranking import (
    RankingConfig,
    deduplicate_results,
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
