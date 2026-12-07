import unittest

from holokv.selective_fold_toy import anchor_calibrated_fold, attention_output


class SelectiveFoldToyTests(unittest.TestCase):
    def test_anchor_summary_preserves_attention_output(self):
        query = [1.0]
        keys = [[2.0], [0.1], [0.0], [-0.2]]
        values = [[0.0], [0.0], [0.0], [10.0]]

        compressed = anchor_calibrated_fold(query, keys, values, keep_count=1)

        self.assertEqual(len(compressed[0]), 2)
        self.assertAlmostEqual(
            attention_output(query, keys, values)[0],
            attention_output(query, *compressed[:2], logit_biases=compressed[2])[0],
            places=12,
        )

    def test_anchor_summary_drift_is_measured_for_a_changed_query(self):
        anchor_query = [1.0]
        later_query = [-1.0]
        keys = [[2.0], [0.1], [0.0], [-0.2]]
        values = [[0.0], [0.0], [0.0], [10.0]]
        compressed = anchor_calibrated_fold(anchor_query, keys, values, keep_count=1)

        full_output = attention_output(later_query, keys, values)[0]
        compressed_output = attention_output(
            later_query, *compressed[:2], logit_biases=compressed[2]
        )[0]

        self.assertGreater(abs(full_output - compressed_output), 1.0)

    def test_high_salience_needle_key_remains_an_exact_entry(self):
        query = [1.0]
        keys = [[1.0], [-1.0]]
        values = [[1.0], [-1.0]]

        compressed = anchor_calibrated_fold(query, keys, values, keep_count=1)

        self.assertEqual(compressed[0][0], keys[0])
        self.assertEqual(compressed[1][0], values[0])
        self.assertAlmostEqual(
            attention_output(query, keys, values)[0],
            attention_output(query, *compressed[:2], logit_biases=compressed[2])[0],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
