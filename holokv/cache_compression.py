"""Diagnostic cache transforms for the HoloKV Phase 0 prototype."""

from __future__ import annotations

import math

import torch

from holokv.cache_compat import dynamic_cache_bytes, dynamic_cache_length
from holokv.holographic_ops import fwht
from holokv.selective_fold import selective_partition


def _scatter_sum(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    slot_count: int,
) -> torch.Tensor:
    batch, heads, token_count, width = values.shape
    indices = group_ids.view(1, 1, token_count, 1).expand(batch, heads, token_count, width)
    result = torch.zeros(
        (batch, heads, slot_count, width),
        dtype=values.dtype,
        device=values.device,
    )
    result.scatter_add_(2, indices, values)
    return result


def _group_weights(
    importance: torch.Tensor,
    group_ids: torch.Tensor,
    slot_count: int,
) -> torch.Tensor:
    batch, heads, token_count = importance.shape
    indices = group_ids.view(1, 1, token_count).expand(batch, heads, token_count)
    group_totals = torch.zeros(
        (batch, heads, slot_count),
        dtype=importance.dtype,
        device=importance.device,
    )
    group_totals.scatter_add_(2, indices, importance)
    denominators = group_totals.gather(2, indices).clamp_min(1e-12)
    return importance / denominators


def _weighted_group_mean(
    values: torch.Tensor,
    importance: torch.Tensor,
    group_ids: torch.Tensor,
    slot_count: int,
) -> torch.Tensor:
    normalized = _group_weights(importance, group_ids, slot_count)
    return _scatter_sum(values * normalized.unsqueeze(-1), group_ids, slot_count).to(values.dtype)


def _fold_cold_region(
    keys: torch.Tensor,
    values: torch.Tensor,
    importance: torch.Tensor,
    sink_tokens: int,
    active_window: int,
    slot_count: int,
    method: str,
    seed: int,
    layer_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequence_length = keys.shape[-2]
    cold_end = sequence_length - active_window
    cold_keys = keys[:, :, sink_tokens:cold_end, :]
    cold_values = values[:, :, sink_tokens:cold_end, :]
    cold_importance = importance[:, :, sink_tokens:cold_end]
    cold_count = cold_keys.shape[-2]

    group_ids = torch.div(
        torch.arange(cold_count, device=keys.device) * slot_count,
        cold_count,
        rounding_mode="floor",
    ).to(torch.long)
    counts = torch.zeros(slot_count, dtype=torch.float32, device=keys.device)
    counts.scatter_add_(
        0,
        group_ids,
        torch.ones(cold_count, dtype=torch.float32, device=keys.device),
    )
    counts = counts.to(dtype=keys.dtype).clamp_min(1)

    if method == "avg":
        key_weights = counts.reciprocal().index_select(0, group_ids)
        folded_keys = _scatter_sum(
            cold_keys * key_weights.view(1, 1, cold_count, 1), group_ids, slot_count
        )
        value_weights = counts.reciprocal().index_select(0, group_ids)
        folded_values = _scatter_sum(
            cold_values * value_weights.view(1, 1, cold_count, 1), group_ids, slot_count
        )
    elif method == "A":
        key_weights = _group_weights(cold_importance, group_ids, slot_count)
        generator = torch.Generator(device=keys.device)
        generator.manual_seed(seed + layer_index)
        signatures = torch.randint(
            0,
            2,
            (cold_count, keys.shape[-1]),
            device=keys.device,
            generator=generator,
            dtype=torch.int32,
        ).to(keys.dtype)
        signatures = signatures.mul_(2).sub_(1)

        encoded_keys = fwht(cold_keys.float(), dim=-1)
        encoded_values = fwht(cold_values.float(), dim=-1)
        signed_weights = key_weights.float().unsqueeze(-1) * signatures.unsqueeze(0).unsqueeze(0)
        folded_key_spectrum = _scatter_sum(
            encoded_keys * signed_weights,
            group_ids,
            slot_count,
        )
        folded_value_spectrum = _scatter_sum(
            encoded_values * signed_weights,
            group_ids,
            slot_count,
        )
        folded_keys = fwht(folded_key_spectrum, dim=-1).to(keys.dtype)
        folded_values = fwht(folded_value_spectrum, dim=-1).to(values.dtype)
    elif method == "selective":
        token_importance = cold_importance.mean(dim=(0, 1)).detach().cpu().tolist()
        retained_indices, fold_group_ids, fold_slot_count = selective_partition(
            token_importance, slot_count
        )
        if fold_slot_count == 0:
            folded_keys = cold_keys[:, :, :0, :]
            folded_values = cold_values[:, :, :0, :]
        else:
            retained_index_tensor = torch.tensor(
                retained_indices, dtype=torch.long, device=keys.device
            )
            folded_index_tensor = torch.tensor(
                [index for index in range(cold_count) if index not in set(retained_indices)],
                dtype=torch.long,
                device=keys.device,
            )
            fold_groups = torch.tensor(
                fold_group_ids, dtype=torch.long, device=keys.device
            )
            folded_cold_keys = cold_keys.index_select(-2, folded_index_tensor)
            folded_cold_values = cold_values.index_select(-2, folded_index_tensor)
            folded_importance = cold_importance.index_select(-1, folded_index_tensor)
            folded_keys = _weighted_group_mean(
                folded_cold_keys, folded_importance, fold_groups, fold_slot_count
            )
            folded_values = _weighted_group_mean(
                folded_cold_values, folded_importance, fold_groups, fold_slot_count
            )
        if fold_slot_count == 0:
            retained = cold_keys
            retained_values = cold_values
        else:
            retained_index_tensor = torch.tensor(
                retained_indices, dtype=torch.long, device=keys.device
            )
            retained = cold_keys.index_select(-2, retained_index_tensor)
            retained_values = cold_values.index_select(-2, retained_index_tensor)
        sink_keys = keys[:, :, :sink_tokens, :]
        sink_values = values[:, :, :sink_tokens, :]
        window_keys = keys[:, :, -active_window:, :]
        window_values = values[:, :, -active_window:, :]
        return (
            torch.cat((sink_keys, retained, folded_keys, window_keys), dim=-2),
            torch.cat((sink_values, retained_values, folded_values, window_values), dim=-2),
        )
    elif method in {"B", "D"}:
        key_scores = cold_keys.float().norm(dim=-1)
        group_index = group_ids.view(1, 1, cold_count).expand_as(key_scores)
        maximum_scores = torch.full(
            (keys.shape[0], keys.shape[1], slot_count),
            -torch.inf,
            dtype=key_scores.dtype,
            device=keys.device,
        )
        maximum_scores.scatter_reduce_(2, group_index, key_scores, reduce="amax", include_self=True)
        is_maximum = key_scores == maximum_scores.gather(2, group_index)
        token_indices = torch.arange(cold_count, device=keys.device).view(1, 1, cold_count)
        token_indices = token_indices.expand_as(group_index)
        candidates = torch.where(is_maximum, token_indices, cold_count)
        representative_indices = torch.full(
            (keys.shape[0], keys.shape[1], slot_count),
            cold_count,
            dtype=torch.long,
            device=keys.device,
        )
        representative_indices.scatter_reduce_(
            2, group_index, candidates, reduce="amin", include_self=True
        )
        folded_keys = cold_keys.gather(
            2,
            representative_indices.unsqueeze(-1).expand(-1, -1, -1, keys.shape[-1]),
        )
        folded_values = _weighted_group_mean(
            cold_values, cold_importance, group_ids, slot_count
        )
    else:
        raise ValueError(f"Unsupported cold-folding method {method!r}")

    sink_keys = keys[:, :, :sink_tokens, :]
    sink_values = values[:, :, :sink_tokens, :]
    window_keys = keys[:, :, -active_window:, :]
    window_values = values[:, :, -active_window:, :]
    return (
        torch.cat((sink_keys, folded_keys, window_keys), dim=-2),
        torch.cat((sink_values, folded_values, window_values), dim=-2),
    )


def _quantize_in_fwht_domain(values: torch.Tensor, bits: int) -> torch.Tensor:
    if bits not in {2, 4, 8}:
        raise ValueError("Diagnostic quantization supports 2, 4, or 8 bits")
    source_dtype = values.dtype
    spectrum = fwht(values.float(), dim=-1)
    quant_max = 2 ** (bits - 1) - 1
    scales = spectrum.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / quant_max
    quantized = (spectrum / scales).round().clamp(-quant_max, quant_max)
    reconstructed = fwht(quantized * scales, dim=-1)
    return reconstructed.to(source_dtype)


def quantize_cache_component(cache: object, component: str, bits: int) -> None:
    if component not in {"keys", "values"}:
        raise ValueError("component must be 'keys' or 'values'")
    for layer in cache.layers:
        tensor = getattr(layer, component, None)
        if tensor is not None:
            setattr(layer, component, _quantize_in_fwht_domain(tensor, bits).contiguous())


def _apply_fwht_quantization(cache: object, bits: int) -> None:
    quantize_cache_component(cache, "keys", bits)
    quantize_cache_component(cache, "values", bits)


def _cache_importance(
    keys: torch.Tensor,
    scores: torch.Tensor | None,
) -> torch.Tensor:
    if scores is None:
        return keys.float().norm(dim=-1)
    if scores.ndim != 1 or scores.shape[0] < keys.shape[-2]:
        raise ValueError("Importance scores must cover the cached sequence")
    return (
        scores[: keys.shape[-2]]
        .to(device=keys.device, dtype=torch.float32)
        .view(1, 1, -1)
        .expand(keys.shape[0], keys.shape[1], -1)
    )


def compress_dynamic_cache(
    cache: object,
    method: str,
    budget_fraction: float,
    importance_by_layer: list[torch.Tensor] | None = None,
    sink_tokens: int = 4,
    active_window: int = 128,
    seed: int = 42,
    reference_length: int | None = None,
) -> dict[str, int | float | str]:
    """Mutate a cloned DynamicCache using a Phase 0 diagnostic method.

    Cache tensors are BF16/FP16 after reconstruction. INT quantization modes
    therefore report their packed-size estimate separately from actual tensor
    bytes and do not claim an INT kernel or VRAM reduction.
    """
    if not 0 < budget_fraction <= 1:
        raise ValueError("budget_fraction must be in (0, 1]")

    length_before = dynamic_cache_length(cache)
    bytes_before = dynamic_cache_bytes(cache)
    if not getattr(cache, "layers", None) or length_before == 0:
        raise ValueError("Cannot compress an empty DynamicCache")

    if method == "full":
        return {
            "method": method,
            "sequence_length_before": length_before,
            "sequence_length_after": length_before,
            "actual_cache_bytes_before": bytes_before,
            "actual_cache_bytes_after": bytes_before,
            "estimated_packed_cache_bytes": bytes_before,
        }

    if method == "C":
        bits = 8 if budget_fraction >= 0.5 else 4
        _apply_fwht_quantization(cache, bits)
        bytes_after = dynamic_cache_bytes(cache)
        return {
            "method": method,
            "quantization_bits_per_key_value": bits,
            "sequence_length_before": length_before,
            "sequence_length_after": dynamic_cache_length(cache),
            "actual_cache_bytes_before": bytes_before,
            "actual_cache_bytes_after": bytes_after,
            "estimated_packed_cache_bytes": bytes_before * bits / 16,
        }

    budget_reference = length_before if reference_length is None else reference_length
    token_budget_fraction = budget_fraction
    if method == "D":
        # D uses 8-bit cache values, so sequence folding must account for the
        # additional 2x byte reduction to keep the requested total budget fair.
        token_budget_fraction = min(1.0, budget_fraction / 0.5)
    target_length = max(
        sink_tokens + 1,
        int(round(budget_reference * token_budget_fraction)),
    )
    target_length = min(target_length, length_before)

    if method == "D":
        bits = 8
        _apply_fwht_quantization(cache, bits)
    else:
        bits = 16

    for layer_index, layer in enumerate(cache.layers):
        keys = layer.keys
        values = layer.values
        if keys is None or values is None:
            continue

        layer_scores = None
        if importance_by_layer is not None and layer_index < len(importance_by_layer):
            layer_scores = importance_by_layer[layer_index]
        importance = _cache_importance(keys, layer_scores)

        if method == "streaming":
            keep_recent = max(1, target_length - min(sink_tokens, length_before - 1))
            layer.keys = torch.cat(
                (keys[:, :, :sink_tokens, :], keys[:, :, -keep_recent:, :]), dim=-2
            ).contiguous()
            layer.values = torch.cat(
                (values[:, :, :sink_tokens, :], values[:, :, -keep_recent:, :]), dim=-2
            ).contiguous()
            continue

        window = min(active_window, max(1, target_length - sink_tokens))
        window = min(window, max(1, length_before - sink_tokens))
        cold_count = max(0, length_before - sink_tokens - window)
        slot_count = max(0, target_length - sink_tokens - window)

        if method == "h2o":
            cold_scores = importance[:, :, sink_tokens:length_before - window].mean(dim=(0, 1))
            keep_cold = min(slot_count, cold_count)
            top_indices = torch.topk(cold_scores, k=keep_cold, largest=True).indices + sink_tokens
            keep_indices = torch.cat(
                (
                    torch.arange(sink_tokens, device=keys.device),
                    top_indices,
                    torch.arange(length_before - window, length_before, device=keys.device),
                )
            ).sort().values
            layer.keys = keys.index_select(-2, keep_indices).contiguous()
            layer.values = values.index_select(-2, keep_indices).contiguous()
            continue

        if method not in {"avg", "A", "B", "D", "selective"}:
            raise ValueError(f"Unsupported Phase 0 method {method!r}")
        if cold_count == 0 or slot_count == 0:
            keep_recent = max(1, target_length - min(sink_tokens, length_before - 1))
            layer.keys = torch.cat(
                (keys[:, :, :sink_tokens, :], keys[:, :, -keep_recent:, :]), dim=-2
            ).contiguous()
            layer.values = torch.cat(
                (values[:, :, :sink_tokens, :], values[:, :, -keep_recent:, :]), dim=-2
            ).contiguous()
            continue

        layer.keys, layer.values = _fold_cold_region(
            keys=keys,
            values=values,
            importance=importance,
            sink_tokens=sink_tokens,
            active_window=window,
            slot_count=min(slot_count, cold_count),
            method=method,
            seed=seed,
            layer_index=layer_index,
        )

    bytes_after = dynamic_cache_bytes(cache)
    return {
        "method": method,
        "quantization_bits_per_key_value": bits,
        "sequence_length_before": length_before,
        "sequence_length_after": dynamic_cache_length(cache),
        "actual_cache_bytes_before": bytes_before,
        "actual_cache_bytes_after": bytes_after,
        "estimated_packed_cache_bytes": bytes_after * bits / 16,
    }
