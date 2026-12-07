"""Helpers for the mutable DynamicCache layout reported by Transformers 5.26."""

from __future__ import annotations

from copy import deepcopy


def clone_dynamic_cache(cache: object) -> object:
    """Deep-clone a DynamicCache and explicitly detach its key/value storage."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        raise TypeError("Expected a DynamicCache object exposing .layers")

    cloned = deepcopy(cache)
    cloned_layers = getattr(cloned, "layers", None)
    if cloned_layers is None or len(cloned_layers) != len(layers):
        raise RuntimeError("DynamicCache clone did not preserve the layer structure")

    for source_layer, cloned_layer in zip(layers, cloned_layers):
        for name in ("keys", "values"):
            tensor = getattr(source_layer, name, None)
            if tensor is not None:
                setattr(cloned_layer, name, tensor.detach().clone().contiguous())

    return cloned


def dynamic_cache_length(cache: object) -> int:
    layers = getattr(cache, "layers", None)
    if not layers:
        return 0
    keys = getattr(layers[0], "keys", None)
    if keys is None:
        return 0
    return int(keys.shape[-2])


def slice_dynamic_cache(cache: object, sequence_length: int) -> object:
    """Return an isolated cache containing the first ``sequence_length`` tokens."""
    cloned = clone_dynamic_cache(cache)
    current_length = dynamic_cache_length(cloned)
    if sequence_length < 0 or sequence_length > current_length:
        raise ValueError(
            f"Requested cache length {sequence_length} is outside [0, {current_length}]"
        )

    for layer in cloned.layers:
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if tensor is not None:
                setattr(layer, name, tensor[:, :, :sequence_length, :].contiguous())

    return cloned


def dynamic_cache_bytes(cache: object) -> int:
    total_bytes = 0
    for layer in getattr(cache, "layers", ()):
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if tensor is not None:
                total_bytes += tensor.numel() * tensor.element_size()
    return total_bytes
