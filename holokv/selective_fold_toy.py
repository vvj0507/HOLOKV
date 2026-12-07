"""Dependency-free toy model for testing query-anchored KV folding ideas.

This module is for mathematical probes only. It is not used by the model runner.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


Vector = Sequence[float]


def _dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _softmax(logits: Sequence[float]) -> list[float]:
    maximum = max(logits)
    weights = [math.exp(value - maximum) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def attention_output(
    query: Vector,
    keys: Sequence[Vector],
    values: Sequence[Vector],
    logit_biases: Sequence[float] | None = None,
) -> list[float]:
    biases = logit_biases or [0.0] * len(keys)
    probabilities = _softmax(
        [_dot(query, key) + bias for key, bias in zip(keys, biases, strict=True)]
    )
    value_width = len(values[0])
    return [
        sum(probability * value[column] for probability, value in zip(probabilities, values, strict=True))
        for column in range(value_width)
    ]


def anchor_calibrated_fold(
    anchor_query: Vector,
    keys: Sequence[Vector],
    values: Sequence[Vector],
    keep_count: int,
) -> tuple[list[Vector], list[Vector], list[float]]:
    """Keep top-salience entries and summarize the remainder for one anchor query.

    The summary slot uses the anchor-query log-sum-exp as its logit bias and
    the anchor-query weighted Value mean. This exactly preserves the attention
    output at the anchor query. The summary is intentionally not claimed to
    preserve outputs for later queries.
    """
    if len(keys) != len(values) or not keys:
        raise ValueError("keys and values must have the same non-zero length")
    if keep_count < 1 or keep_count >= len(keys):
        raise ValueError("keep_count must leave at least one token to fold")

    anchor_logits = [_dot(anchor_query, key) for key in keys]
    kept_indices = sorted(
        sorted(range(len(keys)), key=anchor_logits.__getitem__, reverse=True)[:keep_count]
    )
    folded_indices = [index for index in range(len(keys)) if index not in kept_indices]
    folded_logits = [anchor_logits[index] for index in folded_indices]
    folded_probabilities = _softmax(folded_logits)

    representative_index = max(folded_indices, key=anchor_logits.__getitem__)
    representative_key = keys[representative_index]
    group_max = max(folded_logits)
    group_logit = group_max + math.log(
        sum(math.exp(value - group_max) for value in folded_logits)
    )
    folded_bias = group_logit - _dot(anchor_query, representative_key)
    value_width = len(values[0])
    folded_value = [
        sum(
            probability * values[index][column]
            for probability, index in zip(folded_probabilities, folded_indices, strict=True)
        )
        for column in range(value_width)
    ]

    compressed_keys = [keys[index] for index in kept_indices] + [representative_key]
    compressed_values = [values[index] for index in kept_indices] + [folded_value]
    logit_biases = [0.0] * len(kept_indices) + [folded_bias]
    return compressed_keys, compressed_values, logit_biases
