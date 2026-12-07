"""Dependency-free mathematical helpers for the HoloKV Phase 0 preflight."""

from __future__ import annotations

import math
from collections.abc import Sequence


def fwht(values: Sequence[float]) -> list[float]:
    """Return the normalized Walsh-Hadamard transform of a power-of-two vector."""
    length = len(values)
    if length == 0 or length & (length - 1):
        raise ValueError("FWHT requires a non-empty power-of-two vector")

    transformed = [float(value) for value in values]
    block_size = 1
    while block_size < length:
        for block_start in range(0, length, block_size * 2):
            for offset in range(block_size):
                left_index = block_start + offset
                right_index = left_index + block_size
                left = transformed[left_index]
                right = transformed[right_index]
                transformed[left_index] = left + right
                transformed[right_index] = left - right
        block_size *= 2

    normalization = math.sqrt(length)
    return [value / normalization for value in transformed]


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same length")
    return sum(a * b for a, b in zip(left, right))


def softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("Softmax requires at least one logit")
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def attention_output(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> tuple[list[float], list[float]]:
    """Compute single-query scaled dot-product attention and return weights/output."""
    if not keys or len(keys) != len(values):
        raise ValueError("Keys and values must be non-empty and have equal lengths")
    logits = [dot(query, key) / math.sqrt(len(query)) for key in keys]
    weights = softmax(logits)
    output_width = len(values[0])
    if any(len(value) != output_width for value in values):
        raise ValueError("All values must have the same length")
    output = [
        sum(weight * value[dimension] for weight, value in zip(weights, values))
        for dimension in range(output_width)
    ]
    return weights, output


def mean_merge(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        raise ValueError("At least one vector is required")
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise ValueError("All vectors must have the same length")
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(width)]


def max_abs(values: Sequence[float]) -> float:
    return max(abs(value) for value in values)
