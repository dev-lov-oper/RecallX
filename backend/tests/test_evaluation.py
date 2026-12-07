import os
from unittest import TestCase, skipUnless

from backend.evaluate import EVALUATION_QUERIES, _compute_metrics, format_report, run_evaluation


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
