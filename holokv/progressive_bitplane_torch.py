"""BF16-backed simulation of FWHT progressive bit-plane KV quantization.

This module quantizes and reconstructs cache tensors for model-quality tests.
It does not store packed bit planes or reduce the DynamicCache allocation.
"""

from __future__ import annotations

import math

import torch

from holokv.cache_compat import dynamic_cache_bytes, dynamic_cache_length
from holokv.holographic_ops import fwht


def _quantized_spectrum(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    minimum = values.amin(dim=-1, keepdim=True)
    maximum = values.amax(dim=-1, keepdim=True)
    scale = (maximum - minimum) / 15.0
    safe_scale = scale.clamp_min(1e-12)
    q4 = ((values - minimum) / safe_scale).round().clamp_(0, 15).to(torch.uint8)
    constant = scale <= 1e-12
    q4 = torch.where(constant, torch.zeros_like(q4), q4)
    return q4 >> 2, q4 & 3, torch.cat((minimum, scale), dim=-1)


def _decode_spectrum(
    base: torch.Tensor,
    residual: torch.Tensor,
    metadata: torch.Tensor,
    refined: torch.Tensor | None,
) -> torch.Tensor:
    minimum = metadata[..., :1]
    scale = metadata[..., 1:]
    safe_scale = scale.clamp_min(1e-12)
    base_values = (base.float() * 4.0 + 1.5) * safe_scale + minimum
    full_values = ((base.to(torch.int16) << 2) | residual.to(torch.int16)).float()
    full_values = full_values * safe_scale + minimum
    if refined is None:
        return base_values
    return torch.where(refined, full_values, base_values)


def _select_blocks(
    importance: torch.Tensor | None,
    sequence_length: int,
    block_size: int,
    refine_ratio: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, int]:
    block_count = math.ceil(sequence_length / block_size)
    if importance is None:
        raise ValueError("Progressive refinement requires query-specific block scores")
    scores = importance[:sequence_length].to(device=device, dtype=torch.float32)
    if scores.numel() != sequence_length:
        raise ValueError("Importance scores must cover every cached token")

    block_scores = torch.full((block_count,), -torch.inf, device=device)
    for block_index in range(block_count):
        start = block_index * block_size
        end = min(sequence_length, start + block_size)
        block_scores[block_index] = scores[start:end].amax()
    selected_count = min(block_count, max(1, math.ceil(block_count * refine_ratio)))
    selected_blocks = torch.topk(block_scores, selected_count).indices
    token_indices = torch.arange(sequence_length, device=device)
    selected = torch.zeros(sequence_length, dtype=torch.bool, device=device)
    for block_index in selected_blocks.tolist():
        start = block_index * block_size
        selected[start : min(sequence_length, start + block_size)] = True
    return selected, float(selected.float().mean().item()), selected_count


def _reconstruct(
    tensor: torch.Tensor,
    mode: str,
    selected_tokens: torch.Tensor | None,
) -> torch.Tensor:
    transformed = fwht(tensor.float(), dim=-1)
    base, residual, metadata = _quantized_spectrum(transformed)
    if mode == "fwht2":
        reconstructed_spectrum = _decode_spectrum(base, residual, metadata, None)
    elif mode == "fwht4":
        reconstructed_spectrum = _decode_spectrum(
            base, residual, metadata, torch.ones_like(base, dtype=torch.bool)
        )
    elif mode == "progressive15":
        if selected_tokens is None:
            raise ValueError("progressive15 requires selected block indices")
        refined = selected_tokens.view(1, 1, -1, 1)
        reconstructed_spectrum = _decode_spectrum(base, residual, metadata, refined)
    else:
        raise ValueError(f"Unsupported bit-plane mode {mode!r}")
    return fwht(reconstructed_spectrum, dim=-1).to(dtype=tensor.dtype).contiguous()


def simulate_cache_bitplanes(
    cache: object,
    mode: str,
    importance_by_layer: list[torch.Tensor] | None = None,
    block_size: int = 64,
    refine_ratio: float = 0.15,
) -> dict[str, int | float | str]:
    """Mutate a cloned DynamicCache with simulated Base/Residual reconstruction.

    ``importance_by_layer`` comes from the full-precision attention map for the
    current query. This makes block selection an oracle-guided upper-bound
    simulation. The real Base-Key-only selector still needs implementation.
    """
    if mode not in {"fwht2", "fwht4", "progressive15"}:
        raise ValueError(f"Unsupported bit-plane mode {mode!r}")
    if block_size <= 0 or not 0.0 < refine_ratio <= 1.0:
        raise ValueError("block_size must be positive and refine_ratio in (0, 1]")

    original_bytes = dynamic_cache_bytes(cache)
    sequence_length = dynamic_cache_length(cache)
    if not sequence_length:
        raise ValueError("Cannot quantize an empty cache")

    refined_fraction_sum = 0.0
    selected_blocks_sum = 0
    layers_processed = 0
    for layer_index, layer in enumerate(cache.layers):
        if layer.keys is None or layer.values is None:
            continue
        selected_tokens = None
        refined_fraction = 1.0 if mode == "fwht4" else 0.0
        selected_blocks = 0
        if mode == "progressive15":
            importance = None
            if importance_by_layer is not None and layer_index < len(importance_by_layer):
                importance = importance_by_layer[layer_index]
            selected_tokens, refined_fraction, selected_blocks = _select_blocks(
                importance,
                sequence_length,
                block_size,
                refine_ratio,
                layer.keys.device,
            )
        layer.keys = _reconstruct(layer.keys, mode, selected_tokens)
        layer.values = _reconstruct(layer.values, mode, selected_tokens)
        refined_fraction_sum += refined_fraction
        selected_blocks_sum += selected_blocks
        layers_processed += 1

    actual_bytes = dynamic_cache_bytes(cache)
    mean_refined_fraction = refined_fraction_sum / max(layers_processed, 1)
    if mode == "fwht2":
        data_bits = 2.0
    elif mode == "fwht4":
        data_bits = 4.0
    else:
        data_bits = 2.0 + 2.0 * mean_refined_fraction
    head_dim = next(
        layer.keys.shape[-1] for layer in cache.layers if layer.keys is not None
    )
    metadata_bits = 32.0 / head_dim
    element_count = sum(
        tensor.numel()
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
        if tensor is not None
    )
    selected_index_bytes = selected_blocks_sum * 4
    estimated_packed_bytes = math.ceil(
        element_count * (data_bits + metadata_bits) / 8
    ) + selected_index_bytes
    return {
        "method": mode,
        "sequence_length_before": sequence_length,
        "sequence_length_after": dynamic_cache_length(cache),
        "actual_bf16_cache_bytes_before": original_bytes,
        "actual_bf16_cache_bytes_after": actual_bytes,
        "estimated_packed_cache_bytes_including_min_scale_and_block_indices": estimated_packed_bytes,
        "estimated_packed_cache_bits_per_element": data_bits + metadata_bits,
        "selected_block_count_across_layers": selected_blocks_sum,
        "refined_token_fraction": mean_refined_fraction,
        "block_size": block_size,
        "selection_source": "full_precision_attention_oracle" if mode == "progressive15" else "not_applicable",
    }
