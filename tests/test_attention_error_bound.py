import unittest

import numpy as np

from holokv.attention_error_bound import (
    attention_output_error_certificate,
    group_mean_approximation,
    symmetric_quantize,
)


class AttentionErrorCertificateTests(unittest.TestCase):
    def test_certificate_covers_random_joint_key_value_errors(self):
        for seed in range(100):
            rng = np.random.default_rng(seed)
            query = rng.normal(size=16)
            keys = rng.normal(size=(32, 16))
            values = rng.normal(size=(32, 8))
            approximate_keys = keys + rng.normal(scale=0.1, size=keys.shape)
            approximate_values = values + rng.normal(scale=0.1, size=values.shape)

            result = attention_output_error_certificate(
                query, keys, values, approximate_keys, approximate_values
            )

            self.assertLessEqual(
                result["observed_output_error"],
                result["certified_output_error_bound"] + 1e-12,
            )

    def test_certificate_covers_group_fold_and_low_bit_quantization(self):
        rng = np.random.default_rng(2026)
        query = rng.normal(size=32)
        keys = rng.normal(size=(64, 32))
        values = rng.normal(size=(64, 16))
        groups = [np.arange(start, start + 8) for start in range(0, 64, 8)]
        folded_keys, folded_values = group_mean_approximation(keys, values, groups)
        approximate_keys = symmetric_quantize(folded_keys, bits=4)
        approximate_values = symmetric_quantize(folded_values, bits=4)

        result = attention_output_error_certificate(
            query, keys, values, approximate_keys, approximate_values
        )

        self.assertLessEqual(
            result["observed_output_error"],
            result["certified_output_error_bound"] + 1e-12,
        )

    def test_scalar_cancellation_case_is_not_hidden_by_the_bound(self):
        query = np.array([1.0])
        keys = np.array([[1.0], [-1.0]])
        values = np.array([[1.0], [-1.0]])
        approximate_keys, approximate_values = group_mean_approximation(
            keys, values, [np.array([0, 1])]
        )

        result = attention_output_error_certificate(
            query, keys, values, approximate_keys, approximate_values
        )

        self.assertGreater(result["observed_output_error"], 0.7)
        self.assertGreaterEqual(
            result["certified_output_error_bound"],
            result["observed_output_error"],
        )


if __name__ == "__main__":
    unittest.main()
