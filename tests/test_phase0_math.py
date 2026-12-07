import math
import importlib.util
import unittest

from holokv.phase0_math import attention_output, dot, fwht, max_abs, mean_merge

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch
    from types import SimpleNamespace

    from holokv.cache_compression import compress_dynamic_cache
    from holokv.cache_compat import clone_dynamic_cache, dynamic_cache_bytes, dynamic_cache_length
    from holokv.holographic_ops import fwht as torch_fwht


class FwhtTests(unittest.TestCase):
    def test_transform_preserves_norm_and_inner_product(self):
        left = [0.25, -1.0, 2.0, 0.5]
        right = [1.5, 0.25, -0.75, 2.0]

        transformed_left = fwht(left)
        transformed_right = fwht(right)

        self.assertAlmostEqual(dot(left, left), dot(transformed_left, transformed_left), places=12)
        self.assertAlmostEqual(dot(left, right), dot(transformed_left, transformed_right), places=12)

    def test_transform_rejects_non_power_of_two_length(self):
        with self.assertRaises(ValueError):
            fwht([1.0, 2.0, 3.0])

    def test_hadamard_spreading_does_not_reduce_every_maximum(self):
        coordinate_spike = [1.0, 0.0, 0.0, 0.0]
        constant_vector = [1.0, 1.0, 1.0, 1.0]

        self.assertLess(max_abs(fwht(coordinate_spike)), max_abs(coordinate_spike))
        self.assertGreater(max_abs(fwht(constant_vector)), max_abs(constant_vector))


class MergedAttentionCounterexampleTests(unittest.TestCase):
    def test_mean_merged_slot_loses_query_dependent_attention(self):
        query = [1.0]
        keys = [[1.0], [-1.0]]
        values = [[1.0], [-1.0]]

        full_weights, full_output = attention_output(query, keys, values)
        merged_key = mean_merge(keys)
        merged_value = mean_merge(values)
        merged_weights, merged_output = attention_output(query, [merged_key], [merged_value])

        self.assertAlmostEqual(full_weights[0], 1.0 / (1.0 + math.exp(-2.0)), places=12)
        self.assertAlmostEqual(full_output[0], math.tanh(1.0), places=12)
        self.assertEqual(merged_weights, [1.0])
        self.assertAlmostEqual(merged_output[0], 0.0, places=12)
        self.assertGreater(abs(full_output[0] - merged_output[0]), 0.7)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this environment")
class TorchFwhtTests(unittest.TestCase):
    def test_torch_transform_preserves_inner_products(self):
        left = torch.tensor([[0.25, -1.0, 2.0, 0.5]], dtype=torch.float32)
        right = torch.tensor([[1.5, 0.25, -0.75, 2.0]], dtype=torch.float32)

        transformed_left = torch_fwht(left)
        transformed_right = torch_fwht(right)

        torch.testing.assert_close((left * right).sum(-1), (transformed_left * transformed_right).sum(-1))

    def test_mutable_cache_clone_has_separate_tensor_storage(self):
        cache = self.make_cache()
        cloned = clone_dynamic_cache(cache)

        self.assertEqual(dynamic_cache_length(cloned), 32)
        self.assertNotEqual(cache.layers[0].keys.data_ptr(), cloned.layers[0].keys.data_ptr())
        self.assertNotEqual(cache.layers[0].values.data_ptr(), cloned.layers[0].values.data_ptr())

    def test_cache_compression_variants_keep_valid_tensor_shapes(self):
        for method in ("streaming", "h2o", "avg", "A", "B", "C", "D", "selective"):
            with self.subTest(method=method):
                cache = clone_dynamic_cache(self.make_cache())
                scores = [torch.linspace(0.1, 1.0, 32) for _ in cache.layers]
                summary = compress_dynamic_cache(
                    cache,
                    method=method,
                    budget_fraction=0.5,
                    importance_by_layer=scores,
                    sink_tokens=4,
                    active_window=4,
                )

                self.assertEqual(cache.layers[0].keys.shape, (1, 2, dynamic_cache_length(cache), 8))
                self.assertEqual(cache.layers[0].values.shape, cache.layers[0].keys.shape)
                self.assertEqual(summary["actual_cache_bytes_after"], dynamic_cache_bytes(cache))
                self.assertLessEqual(dynamic_cache_length(cache), 32)

    @staticmethod
    def make_cache():
        layers = []
        for _ in range(2):
            keys = torch.randn(1, 2, 32, 8, dtype=torch.bfloat16)
            values = torch.randn(1, 2, 32, 8, dtype=torch.bfloat16)
            layers.append(SimpleNamespace(keys=keys, values=values))
        return SimpleNamespace(layers=layers)


if __name__ == "__main__":
    unittest.main()
