"""Run the dependency-free HoloKV algebraic preflight and save its JSON log."""

from __future__ import annotations

import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from holokv.phase0_math import attention_output, dot, fwht, max_abs, mean_merge


def relative_error(reference: float, estimate: float) -> float:
    denominator = max(abs(reference), 1.0)
    return abs(reference - estimate) / denominator


def main() -> None:
    left = [0.25, -1.0, 2.0, 0.5]
    right = [1.5, 0.25, -0.75, 2.0]
    transformed_left = fwht(left)
    transformed_right = fwht(right)

    query = [1.0]
    keys = [[1.0], [-1.0]]
    values = [[1.0], [-1.0]]
    full_weights, full_output = attention_output(query, keys, values)
    merged_key = mean_merge(keys)
    merged_value = mean_merge(values)
    _, merged_output = attention_output(query, [merged_key], [merged_value])

    coordinate_spike = [1.0, 0.0, 0.0, 0.0]
    constant_vector = [1.0, 1.0, 1.0, 1.0]
    coordinate_spread = fwht(coordinate_spike)
    constant_transform = fwht(constant_vector)

    result = {
        "stage": "cpu_algebraic_preflight",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu_evaluated": False,
        "model_evaluated": False,
        "tests": {
            "fwht_norm_error": relative_error(
                dot(left, left), dot(transformed_left, transformed_left)
            ),
            "fwht_inner_product_error": relative_error(
                dot(left, right), dot(transformed_left, transformed_right)
            ),
            "full_attention_weights": full_weights,
            "full_attention_output": full_output,
            "mean_merged_key": merged_key,
            "mean_merged_value": merged_value,
            "mean_merged_output": merged_output,
            "coordinate_spike_max_before": max_abs(coordinate_spike),
            "coordinate_spike_max_after_fwht": max_abs(coordinate_spread),
            "constant_vector_max_before": max_abs(constant_vector),
            "constant_vector_max_after_fwht": max_abs(constant_transform),
            "scalar_attention_reference": math.tanh(1.0),
        },
        "interpretation": [
            "Normalized FWHT preserves individual-vector norms and inner products up to floating-point arithmetic.",
            "Mean-merging the scalar counterexample changes the attention output from tanh(1) to zero.",
            "FWHT spreading can lower the maximum of a coordinate spike and raise the maximum of a constant vector.",
            "This CPU algebraic preflight contains no model, PPL, NIAH, GPU, VRAM, or throughput results.",
        ],
    }

    output_path = Path(__file__).resolve().parents[1] / "results" / "cpu_preflight.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
