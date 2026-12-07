"""Small NumPy reference for joint KV quantization/folding error certificates."""

from __future__ import annotations

import math

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def attention_output(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    logits = keys @ query / math.sqrt(query.shape[-1])
    return _softmax(logits) @ values


def attention_output_error_certificate(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    approximate_keys: np.ndarray,
    approximate_values: np.ndarray,
) -> dict[str, float]:
    """Bound output error from arbitrary joint key/value perturbations.

    This diagnostic computes the value-error term under the reference
    distribution and bounds the probability shift using the logit-error range.
    A GPU-ready implementation must estimate these quantities from stored
    metadata without reading/dequantizing every cache entry.
    """
    scale = math.sqrt(query.shape[-1])
    reference_logits = keys @ query / scale
    approximate_logits = approximate_keys @ query / scale
    logit_error = approximate_logits - reference_logits
    probabilities = _softmax(reference_logits)
    approximate_probabilities = _softmax(approximate_logits)

    reference_output = probabilities @ values
    approximate_output = approximate_probabilities @ approximate_values
    observed_error = float(np.linalg.norm(reference_output - approximate_output))

    weighted_value_error = float(
        np.sum(probabilities * np.linalg.norm(values - approximate_values, axis=-1))
    )
    logit_error_range = float(np.max(logit_error) - np.min(logit_error))
    probability_l1_bound = min(2.0, logit_error_range / 2.0)
    approximate_value_norm = float(np.max(np.linalg.norm(approximate_values, axis=-1)))
    certified_error = weighted_value_error + approximate_value_norm * probability_l1_bound

    return {
        "observed_output_error": observed_error,
        "weighted_value_error": weighted_value_error,
        "logit_error_range": logit_error_range,
        "probability_l1_bound": probability_l1_bound,
        "approximate_value_norm_max": approximate_value_norm,
        "certified_output_error_bound": certified_error,
    }


def group_mean_approximation(
    keys: np.ndarray,
    values: np.ndarray,
    groups: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Replace each group by its mean KV, repeated for equivalent attention."""
    approximate_keys = keys.copy()
    approximate_values = values.copy()
    for indices in groups:
        approximate_keys[indices] = keys[indices].mean(axis=0)
        approximate_values[indices] = values[indices].mean(axis=0)
    return approximate_keys, approximate_values


def symmetric_quantize(values: np.ndarray, bits: int) -> np.ndarray:
    """Per-vector symmetric fake quantizer for the local theorem probe."""
    if bits < 2 or bits > 8:
        raise ValueError("bits must be in [2, 8]")
    qmax = 2 ** (bits - 1) - 1
    scale = np.maximum(np.max(np.abs(values), axis=-1, keepdims=True) / qmax, 1e-12)
    quantized = np.clip(np.rint(values / scale), -qmax, qmax)
    return quantized * scale
