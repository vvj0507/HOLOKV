"""Dependency-free toy implementation for FWHT Progressive Bit-Plane KV attention.

Implements two-stage block-level progressive bit-plane quantization in the
Fast Walsh-Hadamard Transform (FWHT) domain without keeping BF16/FP originals:
  - Base plane: high 2-bit packed representation read for all tokens in Stage 1.
  - Residual plane: low 2-bit packed representation read only for top-k blocks
    selected per decode query in Stage 2, reconstructing exact 4-bit values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Vector = Sequence[float]


def _dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _softmax(logits: Sequence[float]) -> list[float]:
    maximum = max(logits)
    weights = [math.exp(value - maximum) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def _l2_error(left: Vector, right: Vector) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _kl_divergence(p_true: Sequence[float], p_approx: Sequence[float]) -> float:
    eps = 1e-12
    total = 0.0
    for pt, pa in zip(p_true, p_approx, strict=True):
        if pt > eps:
            total += pt * math.log(pt / max(pa, eps))
    return max(0.0, total)


def fwht(vector: Vector) -> list[float]:
    """Orthonormal Fast Walsh-Hadamard Transform (self-inverse, length = 2^m)."""
    n = len(vector)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a positive power of 2, got {n}")
    data = [float(x) for x in vector]
    step = 1
    while step < n:
        for start in range(0, n, step * 2):
            for offset in range(step):
                a = data[start + offset]
                b = data[start + offset + step]
                data[start + offset] = a + b
                data[start + offset + step] = a - b
        step *= 2
    inv_sqrt_n = 1.0 / math.sqrt(n)
    return [x * inv_sqrt_n for x in data]


@dataclass(frozen=True)
class BitPlaneVector:
    """4-bit unsigned quantized vector split into 2-bit Base + 2-bit Residual."""

    q_hi: tuple[int, ...]  # 2-bit Base plane in {0, 1, 2, 3}
    q_lo: tuple[int, ...]  # 2-bit Residual plane in {0, 1, 2, 3}
    min_val: float
    scale: float

    def dequant_base_2bit(self) -> list[float]:
        """Unbiased midpoint reconstruction from Base 2-bit plane only."""
        return [(hi * 4 + 1.5) * self.scale + self.min_val for hi in self.q_hi]

    def dequant_refined_4bit(self) -> list[float]:
        """Exact 4-bit reconstruction by combining Base 2-bit + Residual 2-bit."""
        return [
            ((hi << 2) | lo) * self.scale + self.min_val
            for hi, lo in zip(self.q_hi, self.q_lo, strict=True)
        ]


def quantize_bitplane_4bit(vector: Vector) -> BitPlaneVector:
    """Quantize a vector to 4-bit unsigned [0..15] and split into (2-bit, 2-bit)."""
    min_val = min(vector)
    max_val = max(vector)
    span = max_val - min_val
    if span <= 1e-12:
        zeros = (0,) * len(vector)
        return BitPlaneVector(q_hi=zeros, q_lo=zeros, min_val=min_val, scale=0.0)
    scale = span / 15.0
    inv_scale = 1.0 / scale
    q_hi: list[int] = []
    q_lo: list[int] = []
    for x in vector:
        q4 = int(round((x - min_val) * inv_scale))
        q4 = 0 if q4 < 0 else (15 if q4 > 15 else q4)
        q_hi.append(q4 >> 2)
        q_lo.append(q4 & 3)
    return BitPlaneVector(
        q_hi=tuple(q_hi),
        q_lo=tuple(q_lo),
        min_val=min_val,
        scale=scale,
    )


def quantize_uniform_2bit_direct(vector: Vector) -> list[float]:
    """Direct 2-bit uniform quantization [0..3] (for Raw 2-bit / FWHT 2-bit baselines)."""
    min_val = min(vector)
    max_val = max(vector)
    span = max_val - min_val
    if span <= 1e-12:
        return [min_val for _ in vector]
    scale = span / 3.0
    inv_scale = 1.0 / scale
    out: list[float] = []
    for x in vector:
        q2 = int(round((x - min_val) * inv_scale))
        q2 = 0 if q2 < 0 else (3 if q2 > 3 else q2)
        out.append(q2 * scale + min_val)
    return out


@dataclass(frozen=True)
class AttentionMetrics:
    output: list[float]
    probs: list[float]
    l2_error: float
    kl_divergence: float
    top1_match: bool
    top5_recall: float
    refined_token_ratio: float
    effective_read_bits_per_elem: float


def full_attention(
    query: Vector,
    keys: Sequence[Vector],
    values: Sequence[Vector],
) -> tuple[list[float], list[float]]:
    scale = 1.0 / math.sqrt(len(query))
    logits = [_dot(query, k) * scale for k in keys]
    probs = _softmax(logits)
    d_v = len(values[0])
    output = [
        sum(p * v[c] for p, v in zip(probs, values, strict=True))
        for c in range(d_v)
    ]
    return output, probs


def evaluate_against_full(
    output: list[float],
    probs: list[float],
    full_output: Sequence[float],
    full_probs: Sequence[float],
    refined_token_ratio: float,
    effective_read_bits_per_elem: float,
) -> AttentionMetrics:
    full_top1 = max(range(len(full_probs)), key=full_probs.__getitem__)
    approx_top1 = max(range(len(probs)), key=probs.__getitem__)
    k_eval = min(5, len(full_probs))
    full_topk = set(
        sorted(range(len(full_probs)), key=full_probs.__getitem__, reverse=True)[:k_eval]
    )
    approx_topk = set(
        sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:k_eval]
    )
    return AttentionMetrics(
        output=output,
        probs=probs,
        l2_error=_l2_error(full_output, output),
        kl_divergence=_kl_divergence(full_probs, probs),
        top1_match=(full_top1 == approx_top1),
        top5_recall=len(full_topk & approx_topk) / k_eval,
        refined_token_ratio=refined_token_ratio,
        effective_read_bits_per_elem=effective_read_bits_per_elem,
    )


class ProgressiveBitPlaneCache:
    """Stores FWHT-transformed K/V as 2-bit Base + 2-bit Residual bit-planes."""

    def __init__(
        self,
        keys: Sequence[Vector],
        values: Sequence[Vector],
        use_fwht: bool = True,
    ) -> None:
        if len(keys) != len(values) or not keys:
            raise ValueError("keys and values must have the same non-zero length")
        self.use_fwht = use_fwht
        self.seq_len = len(keys)
        self.head_dim = len(keys[0])
        self.k_planes = [
            quantize_bitplane_4bit(fwht(k) if use_fwht else k) for k in keys
        ]
        self.v_planes = [
            quantize_bitplane_4bit(fwht(v) if use_fwht else v) for v in values
        ]

    def attend(
        self,
        query: Vector,
        block_size: int = 16,
        refine_ratio: float = 0.15,
        local_window: int = 0,
        mode: str = "progressive",
    ) -> tuple[list[float], list[float], float, float]:
        """Run attention in FWHT (or raw) domain with selectable bit-plane mode.

        Modes:
          - "base2": read only 2-bit Base plane for all tokens.
          - "full4": read both Base + Residual (4-bit) for all tokens.
          - "progressive": Stage 1 reads 2-bit Base Key for all tokens; Stage 2
            reads 2-bit Residual K/V only for top blocks + local window.
        """
        q_work = fwht(query) if self.use_fwht else list(query)
        scale = 1.0 / math.sqrt(self.head_dim)
        # Scale metadata overhead per token: 2 FP16 numbers (min_val, scale) = 32 bits / head_dim
        meta_bits = 32.0 / self.head_dim

        if mode == "base2":
            logits = [
                _dot(q_work, kp.dequant_base_2bit()) * scale for kp in self.k_planes
            ]
            probs = _softmax(logits)
            v_vecs = [vp.dequant_base_2bit() for vp in self.v_planes]
            out_work = [
                sum(p * v[c] for p, v in zip(probs, v_vecs, strict=True))
                for c in range(self.head_dim)
            ]
            output = fwht(out_work) if self.use_fwht else out_work
            return output, probs, 0.0, 2.0 + meta_bits

        if mode == "full4":
            logits = [
                _dot(q_work, kp.dequant_refined_4bit()) * scale for kp in self.k_planes
            ]
            probs = _softmax(logits)
            v_vecs = [vp.dequant_refined_4bit() for vp in self.v_planes]
            out_work = [
                sum(p * v[c] for p, v in zip(probs, v_vecs, strict=True))
                for c in range(self.head_dim)
            ]
            output = fwht(out_work) if self.use_fwht else out_work
            return output, probs, 1.0, 4.0 + meta_bits

        if mode != "progressive":
            raise ValueError(f"Unsupported mode: {mode}")

        # Stage 1: Coarse scan over all tokens using 2-bit Base Keys only
        coarse_logits = [
            _dot(q_work, kp.dequant_base_2bit()) * scale for kp in self.k_planes
        ]
        num_blocks = math.ceil(self.seq_len / block_size)
        block_scores: list[tuple[float, int]] = []
        for b in range(num_blocks):
            start = b * block_size
            end = min(self.seq_len, start + block_size)
            # Max-logit block scoring catches sharp needle peaks reliably
            block_scores.append((max(coarse_logits[start:end]), b))

        k_blocks = max(1, int(math.ceil(num_blocks * refine_ratio)))
        selected_blocks = {
            b for _, b in sorted(block_scores, key=lambda item: item[0], reverse=True)[:k_blocks]
        }

        refined_mask = [False] * self.seq_len
        for b in selected_blocks:
            start = b * block_size
            end = min(self.seq_len, start + block_size)
            for idx in range(start, end):
                refined_mask[idx] = True
        if local_window > 0:
            for idx in range(max(0, self.seq_len - local_window), self.seq_len):
                refined_mask[idx] = True

        # Stage 2: Selective 4-bit refinement only for selected blocks
        final_logits = list(coarse_logits)
        for idx, is_refined in enumerate(refined_mask):
            if is_refined:
                final_logits[idx] = _dot(q_work, self.k_planes[idx].dequant_refined_4bit()) * scale

        probs = _softmax(final_logits)
        v_vecs = [
            self.v_planes[idx].dequant_refined_4bit()
            if refined_mask[idx]
            else self.v_planes[idx].dequant_base_2bit()
            for idx in range(self.seq_len)
        ]
        out_work = [
            sum(p * v[c] for p, v in zip(probs, v_vecs, strict=True))
            for c in range(self.head_dim)
        ]
        output = fwht(out_work) if self.use_fwht else out_work

        refined_ratio = sum(refined_mask) / self.seq_len
        # Average read bits per element across K and V:
        # Base 2-bit is read for all tokens; Residual 2-bit is read only for refined tokens.
        effective_bits = 2.0 + 2.0 * refined_ratio + meta_bits
        return output, probs, refined_ratio, effective_bits
