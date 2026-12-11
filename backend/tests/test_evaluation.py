import os
from unittest import TestCase, skipUnless

from backend.evaluate import (
    EVALUATION_QUERIES,
    RANKING_QUERIES,
    _compute_metrics,
    compare_ranking_before_after,
    compare_semantic_vs_hybrid,
    format_comparison_report,
    format_ranking_comparison,
    format_report,
    run_evaluation,
)


class EvaluationSuiteTest(TestCase):
    def test_query_suite_coverage_and_metric_calculations(self):
        self.assertGreaterEqual(len(EVALUATION_QUERIES), 30)
        categories = {q.category for q in EVALUATION_QUERIES}
        self.assertEqual(categories, {"semantic", "keyword", "code", "filtered"})
        p5, r5, rr, ndcg5 = _compute_metrics(("a", "b", "c"), ("b",), k=5)
        self.assertAlmostEqual(p5, 1 / 3)
        self.assertEqual(r5, 1.0)
        self.assertEqual(rr, 0.5)
        self.assertGreater(ndcg5, 0.6)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_search_evaluation_meets_quality_thresholds(self):
        report = run_evaluation(local_files_only=True)
        rendered = format_report(report)
        self.assertIn("RecallX Search Evaluation (40 queries)", rendered)
        self.assertEqual(report.overall.recall_at_5, 1.0)
        self.assertGreaterEqual(report.overall.mrr, 0.95)
        self.assertGreaterEqual(report.overall.ndcg_at_5, 0.95)
        self.assertEqual(report.by_category["keyword"].mrr, 1.0)
        self.assertEqual(report.by_category["code"].mrr, 1.0)
        self.assertEqual(report.by_category["filtered"].mrr, 1.0)

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_hybrid_outperforms_semantic_only_across_benchmark(self):
        reports = compare_semantic_vs_hybrid(local_files_only=True)
        rendered = format_comparison_report(reports)
        print("\n" + rendered)
        sem = reports["semantic_only"]
        hyb_rrf = reports["hybrid_rrf"]
        hyb_w = reports["hybrid_weighted"]

        self.assertEqual(hyb_rrf.overall.recall_at_5, 1.0)
        self.assertGreater(hyb_rrf.overall.mrr, sem.overall.mrr)
        self.assertGreater(hyb_rrf.overall.ndcg_at_5, sem.overall.ndcg_at_5)
        self.assertEqual(hyb_rrf.by_category["keyword"].mrr, 1.0)
        self.assertGreater(hyb_rrf.by_category["keyword"].mrr, sem.by_category["keyword"].mrr)
        self.assertGreaterEqual(hyb_w.overall.mrr, sem.overall.mrr)

    def test_ranking_dataset_covers_diversity_metadata_and_thresholds(self):
        self.assertGreaterEqual(len(RANKING_QUERIES), 8)
        self.assertEqual({q.category for q in RANKING_QUERIES}, {"diversity", "metadata", "threshold"})

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_ranking_improvements_outperform_baseline_on_manual_dataset(self):
        reports = compare_ranking_before_after(local_files_only=True)
        print("\n" + format_ranking_comparison(reports))
        before = reports["before_baseline"]
        after = reports["after_improved"]

        self.assertGreater(after.overall.precision_at_5, before.overall.precision_at_5)
        self.assertGreaterEqual(after.overall.recall_at_5, before.overall.recall_at_5)
        self.assertGreater(after.overall.mrr, before.overall.mrr)
        self.assertGreater(after.overall.ndcg_at_5, before.overall.ndcg_at_5)
        self.assertGreater(after.by_category["metadata"].mrr, before.by_category["metadata"].mrr)
        self.assertGreater(after.by_category["diversity"].precision_at_5, before.by_category["diversity"].precision_at_5)
