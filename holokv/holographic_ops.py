"""Torch operators for the HoloKV Phase 0 prototype.

The operators are separated from the dependency-free CPU math checks so the
algebraic preflight can run before installing or provisioning a GPU stack.
"""

from __future__ import annotations

import math

import torch


def fwht(values: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Apply a normalized, orthogonal Walsh-Hadamard transform along ``dim``."""
    if not values.is_floating_point():
        raise TypeError("FWHT input must be a floating-point tensor")

    dimension = dim if dim >= 0 else values.ndim + dim
    if dimension < 0 or dimension >= values.ndim:
        raise IndexError("FWHT dimension is out of range")

    length = values.shape[dimension]
    if length == 0 or length & (length - 1):
        raise ValueError("FWHT dimension must have a non-empty power-of-two length")

    transformed = values.movedim(dimension, -1).contiguous()
    block_size = 1
    while block_size < length:
        blocks = transformed.reshape(
            *transformed.shape[:-1], length // (2 * block_size), 2, block_size
        )
        left = blocks.select(-2, 0)
        right = blocks.select(-2, 1)
        transformed = torch.stack((left + right, left - right), dim=-2).reshape_as(
            transformed
        )
        block_size *= 2

    transformed = transformed * (1.0 / math.sqrt(length))
    return transformed.movedim(-1, dimension)


def signed_superposition(
    keys: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    signatures: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one diagnostic signed-superposition slot from a token block.

    ``keys`` and ``values`` use shape ``[tokens, ..., head_dim]``. ``weights``
    has one scalar per token, and ``signatures`` matches the key/value shape.
    The result is a candidate representation for testing. It carries no claim
    that attention over the slot is equivalent to attention over its tokens.
    """
    if keys.shape != values.shape or keys.shape != signatures.shape:
        raise ValueError("Keys, values, and signatures must have matching shapes")
    if keys.ndim < 2:
        raise ValueError("Keys and values must include token and feature dimensions")
    if weights.ndim != 1 or weights.shape[0] != keys.shape[0]:
        raise ValueError("Weights must contain one scalar per token")
    if not torch.all((signatures == 1) | (signatures == -1)):
        raise ValueError("Signatures must contain only -1 or +1")

    transformed_keys = fwht(keys, dim=-1)
    transformed_values = fwht(values, dim=-1)
    broadcast_shape = (weights.shape[0],) + (1,) * (keys.ndim - 1)
    weighted_signatures = signatures * weights.reshape(broadcast_shape)
    key_slot = (transformed_keys * weighted_signatures).sum(dim=0)
    value_slot = (transformed_values * weighted_signatures).sum(dim=0)
    return key_slot, value_slot
