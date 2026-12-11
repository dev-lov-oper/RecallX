import os
from unittest import TestCase, skipUnless

from backend.benchmark_suite import (
    BENCHMARK_QUERIES,
    format_comprehensive_report,
    run_comprehensive_benchmark,
)


class ComprehensiveBenchmarkTest(TestCase):
    def test_benchmark_query_suite_covers_all_modalities(self):
        self.assertGreaterEqual(len(BENCHMARK_QUERIES), 10)
        self.assertEqual({q.category for q in BENCHMARK_QUERIES}, {"code", "docs", "pdf", "ocr"})

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM, CLIP, and PaddleOCR weights")
    def test_comprehensive_multimodal_benchmark_and_incremental_correctness(self):
        report = run_comprehensive_benchmark(local_files_only=True)
        print("\n" + format_comprehensive_report(report))

        self.assertTrue(report.incremental_correct)
        self.assertEqual(report.hybrid_metrics.recall_at_5, 1.0)
        self.assertGreaterEqual(report.hybrid_metrics.mrr, report.semantic_metrics.mrr)
        self.assertGreaterEqual(report.hybrid_metrics.ndcg_at_5, report.semantic_metrics.ndcg_at_5)
        self.assertEqual(report.visual_recall_at_5, 1.0)
