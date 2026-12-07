import unittest

from holokv.niah_eval import extract_code_tokens, score_needle_answer


class NiahAnswerScoringTests(unittest.TestCase):
    def test_single_needle_exact_code_only_answer(self):
        result = score_needle_answer("  EMBER4821\n", ["EMBER4821"])

        self.assertEqual(result["expected_answer"], "EMBER4821")
        self.assertEqual(result["predicted_codes"], ["EMBER4821"])
        self.assertTrue(result["all_codes_found"])
        self.assertTrue(result["ordered_match"])
        self.assertTrue(result["exact_match"])

    def test_double_needle_retrieval_ignores_order_but_tracks_order_separately(self):
        expected = ["EMBER4821", "COBALT7316"]
        correct = score_needle_answer("EMBER4821 COBALT7316", expected)
        reversed_answer = score_needle_answer("COBALT7316 EMBER4821", expected)
        extra_prose = score_needle_answer("Codes: EMBER4821 COBALT7316", expected)

        self.assertTrue(correct["exact_match"])
        self.assertTrue(correct["retrieval_match"])
        self.assertTrue(correct["ordered_match"])
        self.assertTrue(reversed_answer["all_codes_found"])
        self.assertTrue(reversed_answer["retrieval_match"])
        self.assertFalse(reversed_answer["ordered_match"])
        self.assertFalse(reversed_answer["exact_match"])
        self.assertTrue(extra_prose["code_sequence_match"])
        self.assertTrue(extra_prose["retrieval_match"])
        self.assertFalse(extra_prose["strict_format_match"])
        self.assertFalse(extra_prose["exact_match"])

    def test_partial_code_and_embedded_substring_do_not_match(self):
        self.assertEqual(extract_code_tokens("EMBER48210"), ["EMBER48210"])
        result = score_needle_answer("EMBER48210", ["EMBER4821"])

        self.assertFalse(result["all_codes_found"])
        self.assertFalse(result["retrieval_match"])
        self.assertFalse(result["exact_match"])

    def test_answer_with_unexpected_code_does_not_exact_match(self):
        result = score_needle_answer(
            "EMBER4821 OTHER9999",
            ["EMBER4821"],
        )

        self.assertTrue(result["all_codes_found"])
        self.assertFalse(result["retrieval_match"])
        self.assertFalse(result["code_sequence_match"])
        self.assertFalse(result["exact_match"])


if __name__ == "__main__":
    unittest.main()
