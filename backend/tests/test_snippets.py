from unittest import TestCase

from backend.app.snippets import SnippetConfig, extract_query_terms, generate_snippet


class SnippetTest(TestCase):
    def test_config_validation_and_query_terms(self):
        for kwargs in (
            {"max_length": 0},
            {"max_length": True},
            {"context_padding": -1},
            {"highlight_prefix": 123},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SnippetConfig(**kwargs)
        self.assertEqual(extract_query_terms("How do I reset my password?"), ("do", "reset", "password"))
        self.assertEqual(extract_query_terms("to be or"), ("to", "be", "or"))
        self.assertEqual(extract_query_terms("!!!"), ())

    def test_centers_surrounding_context_around_deep_match_and_highlights(self):
        prefix = "preamble word " * 35  # 490 chars
        target = "Configure OAuth2 token refresh using client_secret here."
        suffix = " trailing details" * 20
        text = prefix + target + suffix

        result = generate_snippet(
            text,
            "oauth2 refresh",
            base_char=200,
            config=SnippetConfig(max_length=120, context_padding=25),
        )
        self.assertIn("OAuth2", result.text)
        self.assertIn("refresh", result.text)
        self.assertLessEqual(len(result.text), 120)
        self.assertGreater(result.start_char, 200)
        self.assertEqual(result.end_char - result.start_char, len(result.text))
        self.assertEqual(
            text[result.start_char - 200:result.end_char - 200],
            result.text,
        )
        self.assertEqual([(h.text, result.text[h.start:h.end]) for h in result.highlights], [
            ("OAuth2", "OAuth2"),
            ("refresh", "refresh"),
        ])
        self.assertTrue(result.highlighted_text.startswith("..."))
        self.assertTrue(result.highlighted_text.endswith("..."))
        self.assertIn("<mark>OAuth2</mark>", result.highlighted_text)
        self.assertIn("<mark>refresh</mark>", result.highlighted_text)

    def test_prefers_cluster_with_most_distinct_terms_and_falls_back_cleanly(self):
        text = (
            "First isolated token mention. "
            + ("filler text " * 30)
            + "Both token and refresh appear together here for authentication."
        )
        result = generate_snippet(text, "token refresh", config=SnippetConfig(max_length=100, context_padding=20))
        self.assertIn("token", result.text)
        self.assertIn("refresh", result.text)

        plain = generate_snippet("a" * 400, "unmatched", base_char=100)
        self.assertEqual((plain.text, plain.highlights, plain.start_char, plain.end_char),
                         ("a" * 320, (), 100, 420))
        self.assertEqual(plain.highlighted_text, ("a" * 320) + "...")

    def test_short_terms_require_boundaries_and_multiline_snapping_works(self):
        short_match = generate_snippet("email validation failed for user_id=42", "id")
        self.assertEqual([h.text for h in short_match.highlights], ["id"])

        multiline = ("line_one\nline_two\n" * 15) + "target_value here\n" + ("trailing_word\n" * 10)
        snapped = generate_snippet(
            multiline,
            "target_value",
            config=SnippetConfig(max_length=50, context_padding=200),
        )
        self.assertIn("target_value", snapped.text)
        self.assertFalse(snapped.text.startswith(" "))
        self.assertFalse(snapped.text.endswith("trail"))
