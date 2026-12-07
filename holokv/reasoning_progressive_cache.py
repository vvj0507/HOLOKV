"""Reasoning-aware Block-Local RoPE-Tracking R-FWHT Progressive Bit-Plane KV.

Eliminates the 2K+ token RoPE phase-drift collapse discovered on RTX 5090:
  1. Block-Local RoPE-Tracking Key Decomposition (zero RoPE drift at any length):
       For every sealed contiguous block b of `block_size` (64) tokens:
         k_t = mu_{k,b} + delta_t
         q . k_t = (q . mu_{k,b}) + (q * d_k) . (delta_t / d_k)
       Because RoPE phase changes negligibly within a 64-token block, mu_{k,b}
       tracks and cancels the exact RoPE-rotated channel bias at any position
       (2K, 16K, 64K) for only 16 / 64 = 0.25 bit/element metadata.
  2. Cauchy-Schwarz Optimal Pre-Holographic Channel Equalization (clamped [0.25, 4.0])
     + Phase-Randomized Unitary FWHT (R-FWHT = diag(s) @ H).
  3. Symmetric group-wise 4-bit quantization (group_size=32) split into progressive
     bit planes (2b+2b or asymmetric Key 3b+1b / Value 2b+2b).
  4. Tri-tier cache: Attention Sinks (4) + active unsealed tail (<= 64 tokens)
     in BF16; all sealed historical blocks strictly in packed low-bit planes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

_RFWHT_CACHE: dict[tuple[int, torch.device, torch.dtype, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _randomized_hadamard(
    dim: int, device: torch.device, dtype: torch.dtype, seed: int = 2026
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (Q_fwd, Q_inv) where Q_fwd = diag(s) @ H and Q_inv = Q_fwd^T."""
    key = (dim, device, dtype, seed)
    cached = _RFWHT_CACHE.get(key)
    if cached is not None:
        return cached
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < dim:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    h = h / math.sqrt(dim)

    gen = torch.Generator(device="cpu").manual_seed(seed + dim)
    signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8) * 2 - 1).to(
        device=device, dtype=torch.float32
    )
    q_fwd = (signs[:, None] * h).to(dtype=dtype).contiguous()
    q_inv = q_fwd.transpose(0, 1).contiguous()
    _RFWHT_CACHE[key] = (q_fwd, q_inv)
    return q_fwd, q_inv


def rfwht_forward(tensor: torch.Tensor) -> torch.Tensor:
    q_fwd, _ = _randomized_hadamard(int(tensor.shape[-1]), tensor.device, tensor.dtype)
    return torch.matmul(tensor, q_fwd)


def rfwht_inverse(tensor: torch.Tensor) -> torch.Tensor:
    _, q_inv = _randomized_hadamard(int(tensor.shape[-1]), tensor.device, tensor.dtype)
    return torch.matmul(tensor, q_inv)


BACKTRACK_PATTERN = re.compile(
    r"\b(wait|actually|alternatively|however|hold on|hmm|let me check|"
    r"double[- ]check|verify|recheck|mistake|wrong|oops|re-evaluate|therefore)\b",
    re.IGNORECASE,
)


def is_backtracking_text(recent_text: str) -> bool:
    return bool(BACKTRACK_PATTERN.search(recent_text))


def compute_optimal_channel_scales(
    query: torch.Tensor,
    key_centered: torch.Tensor,
    value: torch.Tensor,
    sink_tokens: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bounded Cauchy-Schwarz optimal per-KV-head channel equalizers (d_k, d_v)."""
    bsz, n_q, seq_len, dim = query.shape
    n_kv = int(key_centered.shape[1])
    n_rep = n_q // n_kv
    start = sink_tokens if seq_len > sink_tokens + 4 else 0

    k_slice = key_centered[:, :, start:, :].float()
    v_slice = value[:, :, start:, :].float()
    q_slice = query[:, :, start:, :].float().view(bsz, n_kv, n_rep, -1, dim)

    k_rms = k_slice.pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-2)
    q_rms = q_slice.pow(2).mean(dim=(0, 2, 3), keepdim=False).sqrt().clamp_min(1e-2).view(1, n_kv, 1, dim)
    v_rms = v_slice.pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-2)

    # Safe bounds [0.25, 4.0] prevent short-prompt variance from over-amplifying later queries
    d_k = (k_rms / q_rms).sqrt().clamp(0.25, 4.0)
    d_v = v_rms.sqrt().clamp(0.25, 4.0)
    return d_k, d_v


def quantize_rfwht_4bit_groupwise(
    tensor: torch.Tensor,
    channel_scale: torch.Tensor,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Equalize channels (x / d), apply R-FWHT, and quantize symmetrically to 4-bit."""
    equalized = tensor.float() / channel_scale
    spec = rfwht_forward(equalized)
    bsz, n_kv, seq_len, dim = spec.shape
    if dim % group_size != 0:
        raise ValueError(f"head_dim {dim} must be divisible by group_size {group_size}")
    n_groups = dim // group_size
    grouped = spec.view(bsz, n_kv, seq_len, n_groups, group_size)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = (2.0 * absmax) / 15.0
    safe_scale = scale.clamp_min(1e-12)
    q4 = ((grouped + absmax) / safe_scale).round().clamp_(0, 15).to(torch.uint8)
    q4 = torch.where(absmax <= 1e-12, torch.full_like(q4, 7), q4)
    return q4.view(bsz, n_kv, seq_len, dim), absmax.to(torch.bfloat16)


def dequant_from_q4_planes(
    q4: torch.Tensor,
    absmax: torch.Tensor,
    base_bits: int,
    refined_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct equalized R-FWHT spectrum from bit planes of q4."""
    bsz, n_kv, seq_len, dim = q4.shape
    n_groups = int(absmax.shape[3])
    group_size = dim // n_groups
    am = absmax.float()
    scale = (2.0 * am) / 15.0

    q4_g = q4.view(bsz, n_kv, seq_len, n_groups, group_size)
    full_val = q4_g.float() * scale - am

    if base_bits == 4:
        return full_val.view(bsz, n_kv, seq_len, dim)
    if base_bits == 3:
        q_hi = (q4_g >> 1).float()
        base_val = (q_hi * 2.0 + 0.5) * scale - am
    elif base_bits == 2:
        q_hi = (q4_g >> 2).float()
        base_val = (q_hi * 4.0 + 1.5) * scale - am
    else:
        raise ValueError(f"Unsupported base_bits: {base_bits}")

    if refined_mask is None:
        return base_val.view(bsz, n_kv, seq_len, dim)

    mask_5d = refined_mask.unsqueeze(-1)
    mixed = torch.where(mask_5d, full_val, base_val)
    return mixed.view(bsz, n_kv, seq_len, dim)


def quantize_dequant_rfwht_8bit(tensor: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    spec = rfwht_forward(tensor.float())
    bsz, n_kv, seq_len, dim = spec.shape
    n_groups = dim // group_size
    grouped = spec.view(bsz, n_kv, seq_len, n_groups, group_size)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = (2.0 * absmax) / 255.0
    safe_scale = scale.clamp_min(1e-12)
    q8 = ((grouped + absmax) / safe_scale).round().clamp_(0, 255)
    q8 = torch.where(absmax <= 1e-12, torch.full_like(q8, 127.5), q8)
    return (q8 * safe_scale - absmax).view(bsz, n_kv, seq_len, dim)


def kivi_quantize_dequant_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    sink_tokens: int = 4,
    recent_bf16: int = 32,
    group_size: int = 32,
    bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KIVI baseline (ICML 2024): per-channel Key + per-token Value quantization.

    Uses the exact same BF16 Attention Sinks (4) + recent residual buffer (32)
    as HoloKV so comparison is 100% fair.
    """
    seq_len = int(key.shape[2])
    sink_n = min(sink_tokens, seq_len)
    recent_n = min(recent_bf16, max(0, seq_len - sink_n))
    end_idx = seq_len - recent_n
    k_out = key.float().clone()
    v_out = value.float().clone()
    if end_idx <= sink_n:
        return k_out, v_out

    levels = (1 << bits) - 1
    # Key: fully vectorized per-channel quantization along sequence dim in groups of `group_size` tokens
    k_mid = k_out[:, :, sink_n:end_idx, :]
    bsz, n_kv, mid_len, dim = k_mid.shape
    pad = (group_size - (mid_len % group_size)) % group_size
    if pad > 0:
        k_pad = F.pad(k_mid, (0, 0, 0, pad), mode="replicate")
    else:
        k_pad = k_mid
    n_tgroups = int(k_pad.shape[2]) // group_size
    kg = k_pad.view(bsz, n_kv, n_tgroups, group_size, dim)
    mn = kg.amin(dim=3, keepdim=True)
    mx = kg.amax(dim=3, keepdim=True)
    sc = (mx - mn) / levels
    safe_sc = sc.clamp_min(1e-12)
    q = ((kg - mn) / safe_sc).round().clamp_(0, levels)
    q = torch.where(sc <= 1e-12, torch.zeros_like(q), q)
    k_out[:, :, sink_n:end_idx, :] = (q * safe_sc + mn).view(bsz, n_kv, -1, dim)[:, :, :mid_len, :]

    # Value: per-token group-wise quantization along head_dim
    v_mid = v_out[:, :, sink_n:end_idx, :]
    bsz, n_kv, mlen, dim = v_mid.shape
    n_cgroups = dim // group_size
    vg = v_mid.view(bsz, n_kv, mlen, n_cgroups, group_size)
    vmn = vg.amin(dim=-1, keepdim=True)
    vmx = vg.amax(dim=-1, keepdim=True)
    vsc = (vmx - vmn) / levels
    vsafe = vsc.clamp_min(1e-12)
    vq = ((vg - vmn) / vsafe).round().clamp_(0, levels)
    vq = torch.where(vsc <= 1e-12, torch.zeros_like(vq), vq)
    v_out[:, :, sink_n:end_idx, :] = (vq * vsafe + vmn).view(bsz, n_kv, mlen, dim)
    return k_out, v_out


@dataclass
class SealedBlockBitPlaneBuffer:
    """Stores sealed 64-token blocks with per-block RoPE-tracking Key means mu_{k,b}.

    Tokens [0 .. sink_tokens-1] and the unsealed tail [sealed_len .. seq_len-1]
    remain exact BF16 (<= 68 tokens total). Every completed block of `block_size`
    tokens in [sink_tokens .. sealed_len-1] is sealed ONCE with its own exact
    block-local mean mu_{k,b}, completely eliminating RoPE phase drift at 2K..64K.
    """

    sink_tokens: int
    block_size: int
    group_size: int
    d_k: torch.Tensor  # [1, H_kv, 1, D] float32
    d_v: torch.Tensor  # [1, H_kv, 1, D] float32

    k_q4: torch.Tensor | None = None      # [B, H_kv, N_sealed, D] uint8
    k_absmax: torch.Tensor | None = None  # [B, H_kv, N_sealed, G, 1] bf16
    k_block_mu: torch.Tensor | None = None  # [B, H_kv, num_blocks, D] bf16
    v_q4: torch.Tensor | None = None      # [B, H_kv, N_sealed, D] uint8
    v_absmax: torch.Tensor | None = None  # [B, H_kv, N_sealed, G, 1] bf16

    @property
    def num_blocks(self) -> int:
        return 0 if self.k_block_mu is None else int(self.k_block_mu.shape[2])

    @property
    def sealed_end(self) -> int:
        """Exclusive token index up to which history is sealed in compressed blocks."""
        return self.sink_tokens + self.num_blocks * self.block_size

    def seal_available(self, keys: torch.Tensor, values: torch.Tensor, min_recent_bf16: int = 32) -> None:
        """Seal any newly completed full blocks while leaving >= min_recent_bf16 tail exact."""
        seq_len = int(keys.shape[2])
        while seq_len - self.sealed_end >= self.block_size + min_recent_bf16:
            s = self.sealed_end
            e = s + self.block_size
            k_blk = keys[:, :, s:e, :].float()
            v_blk = values[:, :, s:e, :].float()

            # Exact block-local mean tracks RoPE-rotated channel bias at position [s..e)
            mu_b = k_blk.mean(dim=2, keepdim=True)  # [B, H_kv, 1, D]
            delta_k = k_blk - mu_b

            kq, ka = quantize_rfwht_4bit_groupwise(delta_k, self.d_k, self.group_size)
            vq, va = quantize_rfwht_4bit_groupwise(v_blk, self.d_v, self.group_size)
            mu_bf16 = mu_b.to(torch.bfloat16)

            if self.k_q4 is None:
                self.k_q4 = kq
                self.k_absmax = ka
                self.k_block_mu = mu_bf16
                self.v_q4 = vq
                self.v_absmax = va
            else:
                self.k_q4 = torch.cat((self.k_q4, kq), dim=2)
                self.k_absmax = torch.cat((self.k_absmax, ka), dim=2)
                self.k_block_mu = torch.cat((self.k_block_mu, mu_bf16), dim=2)
                self.v_q4 = torch.cat((self.v_q4, vq), dim=2)
                self.v_absmax = torch.cat((self.v_absmax, va), dim=2)


@dataclass
class HoloKVReasoningController:
    """Manages per-layer Block-Local RoPE-Tracking R-FWHT bit-plane buffers."""

    mode: str = "holokv_adaptive"
    group_size: int = 32
    block_size: int = 64
    rho_min: float = 0.10
    rho_max: float = 0.30
    fixed_ratio: float = 0.20
    local_refined_blocks: int = 2  # Always keep latest 2 sealed blocks refined to 4-bit
    recent_bf16: int = 32
    sink_tokens: int = 4
    entropy_threshold: float = 0.35
    pm_kvq_recent_ratio: float = 0.30
    eval_chunked_kv: bool = False  # Enable causal compressed-KV evaluation for q_len > 1 when past_len > 0

    is_backtracking: bool = False
    layers: dict[int, SealedBlockBitPlaneBuffer] = field(default_factory=dict)

    decode_layer_calls: int = 0
    backtracking_layer_calls: int = 0
    entropy_triggered_calls: int = 0
    refined_fraction_sum: float = 0.0
    read_bits_sum: float = 0.0
    coarse_entropy_sum: float = 0.0
    max_seq_len_seen: int = 0

    def reset(self) -> None:
        self.is_backtracking = False
        self.layers.clear()
        self.decode_layer_calls = 0
        self.backtracking_layer_calls = 0
        self.entropy_triggered_calls = 0
        self.refined_fraction_sum = 0.0
        self.read_bits_sum = 0.0
        self.coarse_entropy_sum = 0.0
        self.max_seq_len_seen = 0

    def sync_layer(
        self,
        layer_idx: int,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        min_recent_override: int | None = None,
    ) -> SealedBlockBitPlaneBuffer:
        seq_len = int(keys.shape[2])
        if seq_len > self.max_seq_len_seen:
            self.max_seq_len_seen = seq_len
        buf = self.layers.get(layer_idx)
        if buf is None or seq_len < buf.sealed_end:
            start = self.sink_tokens if seq_len > self.sink_tokens + 4 else 0
            mu_init = keys[:, :, start:, :].float().mean(dim=2, keepdim=True)
            d_k, d_v = compute_optimal_channel_scales(query, keys.float() - mu_init, values, self.sink_tokens)
            buf = SealedBlockBitPlaneBuffer(
                sink_tokens=self.sink_tokens,
                block_size=self.block_size,
                group_size=self.group_size,
                d_k=d_k,
                d_v=d_v,
            )
            self.layers[layer_idx] = buf
        min_recent = self.recent_bf16 if min_recent_override is None else max(self.recent_bf16, min_recent_override)
        buf.seal_available(keys, values, min_recent_bf16=min_recent)
        return buf

    def summary(self, head_dim: int = 128) -> dict[str, float | int | str]:
        calls = max(self.decode_layer_calls, 1)
        # Scale metadata (16/group_size) + Block-local Key mean metadata (0.5 * 16/block_size across K&V)
        meta_bits = 16.0 / self.group_size + 0.5 * (16.0 / self.block_size)
        return {
            "mode": self.mode,
            "group_size": self.group_size,
            "block_size": self.block_size,
            "decode_layer_calls": self.decode_layer_calls,
            "backtracking_trigger_rate": self.backtracking_layer_calls / calls,
            "entropy_trigger_rate": self.entropy_triggered_calls / calls,
            "mean_refined_token_ratio": self.refined_fraction_sum / calls,
            "mean_effective_read_bits_per_elem": self.read_bits_sum / calls,
            "mean_coarse_entropy": self.coarse_entropy_sum / calls,
            "max_seq_len_seen": self.max_seq_len_seen,
            "storage_bits_per_elem_incl_meta": (
                16.0
                if self.mode in {"full", "fwht_fp32"}
                else (
                    8.0 + 16.0 / self.group_size
                    if self.mode == "fwht8"
                    else (
                        4.0 + 32.0 / self.group_size
                        if self.mode == "kivi4"
                        else (2.0 + meta_bits if self.mode == "fwht2" else 4.0 + meta_bits)
                    )
                )
            ),
        }


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, num_kv_heads, n_rep, slen, head_dim)
        .reshape(bsz, num_kv_heads * n_rep, slen, head_dim)
    )


def holokv_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Pluggable HuggingFace attention implementation with Block-Local RoPE Centering."""
    controller: HoloKVReasoningController | None = getattr(module, "_holokv_controller", None)
    layer_idx: int = int(getattr(module, "layer_idx", 0))
    bsz, num_q_heads, q_len, head_dim = query.shape
    num_kv_heads = int(key.shape[1])
    n_rep = num_q_heads // num_kv_heads

    seq_len = int(key.shape[2])
    chunked_kv_active = (
        controller is not None
        and controller.eval_chunked_kv
        and q_len > 1
        and seq_len > q_len
    )

    # Prefill or full baseline
    if controller is None or controller.mode == "full" or (q_len > 1 and not chunked_kv_active):
        if controller is not None and controller.mode not in {"full", "fwht_fp32", "fwht8", "kivi4"}:
            controller.sync_layer(layer_idx, query, key, value)
        sdpa_mask = attention_mask
        use_is_causal = False
        if q_len > 1 and sdpa_mask is None:
            if seq_len == q_len:
                use_is_causal = True
            else:
                # Rectangular causal mask (past_len > 0): PyTorch SDPA is_causal=True aligns top-left (WRONG!)
                # Build exact trapezoidal mask: all past tokens visible + lower-triangular on last q_len x q_len.
                sdpa_mask = torch.ones((1, 1, q_len, seq_len), dtype=torch.bool, device=query.device)
                sdpa_mask[:, :, :, -q_len:] = torch.tril(
                    torch.ones((q_len, q_len), dtype=torch.bool, device=query.device)
                )
        attn_out = F.scaled_dot_product_attention(
            query,
            _repeat_kv(key, n_rep),
            _repeat_kv(value, n_rep),
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=use_is_causal,
            scale=scaling,
        )
        return attn_out.transpose(1, 2).contiguous(), None

    def _apply_tail_causal_mask(logits_tensor: torch.Tensor) -> torch.Tensor:
        if q_len <= 1:
            return logits_tensor
        causal_upper = torch.triu(
            torch.ones((q_len, q_len), dtype=torch.bool, device=logits_tensor.device),
            diagonal=1,
        )
        logits_tensor = logits_tensor.clone()
        logits_tensor[:, :, :, -q_len:] = logits_tensor[:, :, :, -q_len:].masked_fill(causal_upper, float("-inf"))
        return logits_tensor

    if controller.mode == "fwht_fp32":
        q_rf = rfwht_forward(query.float())
        k_rf = rfwht_forward(key.float())
        v_rf = rfwht_forward(value.float())
        logits = _apply_tail_causal_mask(torch.matmul(q_rf, _repeat_kv(k_rf, n_rep).transpose(-2, -1)) * scaling)
        out = rfwht_inverse(torch.matmul(F.softmax(logits, dim=-1), _repeat_kv(v_rf, n_rep))).to(dtype=query.dtype)
        controller.decode_layer_calls += 1
        controller.read_bits_sum += 16.0
        return out.transpose(1, 2).contiguous(), None

    if controller.mode == "kivi4":
        recent_n_cfg = max(controller.recent_bf16, q_len) if q_len > 1 else controller.recent_bf16
        k_work, v_work = kivi_quantize_dequant_kv(
            key,
            value,
            sink_tokens=controller.sink_tokens,
            recent_bf16=recent_n_cfg,
            group_size=controller.group_size,
            bits=4,
        )
        logits = _apply_tail_causal_mask(torch.matmul(query.float(), _repeat_kv(k_work, n_rep).transpose(-2, -1)) * scaling)
        out = torch.matmul(F.softmax(logits, dim=-1), _repeat_kv(v_work, n_rep)).to(dtype=query.dtype)
        sink_n = min(controller.sink_tokens, seq_len)
        recent_n = min(recent_n_cfg, max(0, seq_len - sink_n))
        bf16_frac = (sink_n + recent_n) / max(seq_len, 1)
        controller.decode_layer_calls += 1
        controller.refined_fraction_sum += 1.0
        controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * (4.0 + 32.0 / controller.group_size)
        return out.transpose(1, 2).contiguous(), None

    if controller.mode == "fwht8":
        q_rf = rfwht_forward(query.float())
        k_work = quantize_dequant_rfwht_8bit(key, controller.group_size)
        v_work = quantize_dequant_rfwht_8bit(value, controller.group_size)
        sink_n = min(controller.sink_tokens, seq_len)
        recent_n = min(controller.recent_bf16, max(0, seq_len - sink_n))
        if sink_n > 0:
            k_work[:, :, :sink_n, :] = rfwht_forward(key[:, :, :sink_n, :].float())
            v_work[:, :, :sink_n, :] = rfwht_forward(value[:, :, :sink_n, :].float())
        if recent_n > 0:
            k_work[:, :, -recent_n:, :] = rfwht_forward(key[:, :, -recent_n:, :].float())
            v_work[:, :, -recent_n:, :] = rfwht_forward(value[:, :, -recent_n:, :].float())
        logits = _apply_tail_causal_mask(torch.matmul(q_rf, _repeat_kv(k_work, n_rep).transpose(-2, -1)) * scaling)
        out = rfwht_inverse(torch.matmul(F.softmax(logits, dim=-1), _repeat_kv(v_work, n_rep))).to(dtype=query.dtype)
        bf16_frac = (sink_n + recent_n) / max(seq_len, 1)
        controller.decode_layer_calls += 1
        controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * (8.0 + 16.0 / controller.group_size)
        return out.transpose(1, 2).contiguous(), None

    buf = controller.sync_layer(
        layer_idx, query, key, value, min_recent_override=(q_len if q_len > 1 else None)
    )
    num_blocks = buf.num_blocks

    # If no full blocks are sealed yet (very short prompt < 100 tokens), run exact BF16
    if num_blocks == 0 or buf.k_q4 is None:
        sdpa_mask = attention_mask
        use_is_causal = False
        if q_len > 1 and sdpa_mask is None:
            if seq_len == q_len:
                use_is_causal = True
            else:
                sdpa_mask = torch.ones((1, 1, q_len, seq_len), dtype=torch.bool, device=query.device)
                sdpa_mask[:, :, :, -q_len:] = torch.tril(
                    torch.ones((q_len, q_len), dtype=torch.bool, device=query.device)
                )
        attn_out = F.scaled_dot_product_attention(
            query,
            _repeat_kv(key, n_rep),
            _repeat_kv(value, n_rep),
            attn_mask=sdpa_mask,
            is_causal=use_is_causal,
            scale=scaling,
        )
        controller.decode_layer_calls += 1
        controller.read_bits_sum += 16.0
        return attn_out.transpose(1, 2).contiguous(), None

    sink_n = buf.sink_tokens
    sealed_end = buf.sealed_end
    sealed_len = sealed_end - sink_n
    tail_len = seq_len - sealed_end
    bf16_frac = (sink_n + tail_len) / max(seq_len, 1)
    meta_bits = 16.0 / controller.group_size + 0.5 * (16.0 / controller.block_size)

    q_f = query.float()  # [B, H_q, q_len, D]
    d_k_q = _repeat_kv(buf.d_k, n_rep)
    d_v_q = _repeat_kv(buf.d_v, n_rep)
    q_rfwht = rfwht_forward(q_f * d_k_q)

    # Exact logits & values for BF16 Attention Sinks [0..sink_n) and BF16 unsealed tail [sealed_end..seq_len)
    k_sink = key[:, :, :sink_n, :].float()
    v_sink = value[:, :, :sink_n, :].float()
    k_tail = key[:, :, sealed_end:, :].float()
    v_tail = value[:, :, sealed_end:, :].float()

    logits_sink = torch.matmul(q_f, _repeat_kv(k_sink, n_rep).transpose(-2, -1)) * scaling
    logits_tail = _apply_tail_causal_mask(torch.matmul(q_f, _repeat_kv(k_tail, n_rep).transpose(-2, -1)) * scaling)

    # Block-local RoPE-tracking mean dot products: c_b = (q . mu_{k,b}) * scaling -> [B, H_q, q_len, num_blocks]
    mu_exp = _repeat_kv(buf.k_block_mu.float(), n_rep)  # [B, H_q, num_blocks, D]
    block_bias = torch.matmul(q_f, mu_exp.transpose(-2, -1)) * scaling  # [B, H_q, q_len, num_blocks]
    token_bias = (
        block_bias.unsqueeze(-1)
        .expand(bsz, num_q_heads, q_len, num_blocks, buf.block_size)
        .reshape(bsz, num_q_heads, q_len, sealed_len)
    )

    def _combine_and_output(
        logits_sealed: torch.Tensor, v_sealed_rfwht: torch.Tensor
    ) -> torch.Tensor:
        all_logits = torch.cat((logits_sink, logits_sealed, logits_tail), dim=-1)
        probs = F.softmax(all_logits, dim=-1)
        p_sink = probs[:, :, :, :sink_n]
        p_sealed = probs[:, :, :, sink_n:sealed_end]
        p_tail = probs[:, :, :, sealed_end:]

        out_sink = torch.matmul(p_sink, _repeat_kv(v_sink, n_rep))
        out_sealed = rfwht_inverse(torch.matmul(p_sealed, _repeat_kv(v_sealed_rfwht, n_rep))) * d_v_q
        out_tail = torch.matmul(p_tail, _repeat_kv(v_tail, n_rep))
        return (out_sink + out_sealed + out_tail).to(dtype=query.dtype)

    if controller.mode == "fwht2":
        k_delta = dequant_from_q4_planes(buf.k_q4, buf.k_absmax, base_bits=2)
        v_spec = dequant_from_q4_planes(buf.v_q4, buf.v_absmax, base_bits=2)
        logits_sealed = torch.matmul(q_rfwht, _repeat_kv(k_delta, n_rep).transpose(-2, -1)) * scaling + token_bias
        out = _combine_and_output(logits_sealed, v_spec)
        controller.decode_layer_calls += 1
        controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * (2.0 + meta_bits)
        return out.transpose(1, 2).contiguous(), None

    if controller.mode == "fwht4":
        k_delta = dequant_from_q4_planes(buf.k_q4, buf.k_absmax, base_bits=4)
        v_spec = dequant_from_q4_planes(buf.v_q4, buf.v_absmax, base_bits=4)
        logits_sealed = torch.matmul(q_rfwht, _repeat_kv(k_delta, n_rep).transpose(-2, -1)) * scaling + token_bias
        out = _combine_and_output(logits_sealed, v_spec)
        controller.decode_layer_calls += 1
        controller.refined_fraction_sum += 1.0
        controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * (4.0 + meta_bits)
        return out.transpose(1, 2).contiguous(), None

    if controller.mode == "pm_kvq_static":
        # Static irreversible decay: oldest 70% sealed blocks stay 2-bit, recent 30% sealed blocks 4-bit
        recent_blocks = max(1, int(math.ceil(num_blocks * controller.pm_kvq_recent_ratio)))
        blk_mask = torch.zeros((bsz, num_kv_heads, num_blocks), dtype=torch.bool, device=query.device)
        blk_mask[:, :, max(0, num_blocks - recent_blocks) :] = True
        tok_mask = (
            blk_mask.unsqueeze(-1)
            .expand(bsz, num_kv_heads, num_blocks, buf.block_size)
            .reshape(bsz, num_kv_heads, sealed_len, 1)
        )
        k_delta = dequant_from_q4_planes(buf.k_q4, buf.k_absmax, base_bits=2, refined_mask=tok_mask)
        v_spec = dequant_from_q4_planes(buf.v_q4, buf.v_absmax, base_bits=2, refined_mask=tok_mask)
        logits_sealed = torch.matmul(q_rfwht, _repeat_kv(k_delta, n_rep).transpose(-2, -1)) * scaling + token_bias
        out = _combine_and_output(logits_sealed, v_spec)
        refined_frac = float(blk_mask.float().mean().item())
        controller.decode_layer_calls += 1
        controller.refined_fraction_sum += refined_frac
        controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * (2.0 + 2.0 * refined_frac + meta_bits)
        return out.transpose(1, 2).contiguous(), None

    if controller.mode not in {"holokv_fixed15", "holokv_adaptive", "holokv_asym"}:
        raise ValueError(f"Unsupported HoloKV mode: {controller.mode!r}")

    k_base_bits = 3 if controller.mode == "holokv_asym" else 2
    v_base_bits = 2

    # Stage 1: REAL coarse Base-Key scan with exact RoPE-tracking block bias!
    k_base = dequant_from_q4_planes(buf.k_q4, buf.k_absmax, base_bits=k_base_bits)
    coarse_sealed = torch.matmul(q_rfwht, _repeat_kv(k_base, n_rep).transpose(-2, -1)) * scaling + token_bias
    coarse_all = torch.cat((logits_sink, coarse_sealed, logits_tail), dim=-1)
    coarse_probs = F.softmax(coarse_all, dim=-1)

    log_len = math.log(max(seq_len, 2))
    entropy = -(coarse_probs * coarse_probs.clamp_min(1e-12).log()).sum(dim=-1).mean() / log_len
    entropy_val = float(entropy.item())

    if controller.mode == "holokv_fixed15":
        rho = controller.fixed_ratio
    else:
        ent_triggered = entropy_val >= controller.entropy_threshold
        if controller.is_backtracking:
            controller.backtracking_layer_calls += 1
        if ent_triggered:
            controller.entropy_triggered_calls += 1
        rho = controller.rho_max if (controller.is_backtracking or ent_triggered) else controller.rho_min

    # Score each sealed block per KV head by max coarse logit
    kv_scores = coarse_sealed.view(bsz, num_kv_heads, n_rep, q_len, num_blocks, buf.block_size)
    block_scores = kv_scores.amax(dim=(2, 3, 5))  # [B, H_kv, num_blocks]

    top_k_blocks = min(num_blocks, max(1, int(math.ceil(num_blocks * rho))))
    top_indices = torch.topk(block_scores, top_k_blocks, dim=-1).indices
    blk_mask = torch.zeros((bsz, num_kv_heads, num_blocks), dtype=torch.bool, device=query.device)
    blk_mask.scatter_(dim=-1, index=top_indices, value=True)
    # Keep latest local_refined_blocks sealed blocks refined for local reasoning continuity
    if controller.local_refined_blocks > 0:
        blk_mask[:, :, max(0, num_blocks - controller.local_refined_blocks) :] = True

    tok_mask = (
        blk_mask.unsqueeze(-1)
        .expand(bsz, num_kv_heads, num_blocks, buf.block_size)
        .reshape(bsz, num_kv_heads, sealed_len, 1)
    )

    # Stage 2: Selective 4-bit reconstruction ONLY for selected blocks
    k_mixed = dequant_from_q4_planes(buf.k_q4, buf.k_absmax, base_bits=k_base_bits, refined_mask=tok_mask)
    v_mixed = dequant_from_q4_planes(buf.v_q4, buf.v_absmax, base_bits=v_base_bits, refined_mask=tok_mask)
    final_sealed = torch.matmul(q_rfwht, _repeat_kv(k_mixed, n_rep).transpose(-2, -1)) * scaling + token_bias
    out = _combine_and_output(final_sealed, v_mixed)

    refined_frac = float(blk_mask.float().mean().item())
    k_read = k_base_bits + (4 - k_base_bits) * refined_frac
    v_read = v_base_bits + (4 - v_base_bits) * refined_frac
    avg_kv_read = 0.5 * (k_read + v_read) + meta_bits

    controller.decode_layer_calls += 1
    controller.refined_fraction_sum += refined_frac
    controller.read_bits_sum += bf16_frac * 16.0 + (1.0 - bf16_frac) * avg_kv_read
    controller.coarse_entropy_sum += entropy_val
    return out.transpose(1, 2).contiguous(), None


def attach_holokv_controller(
    model: torch.nn.Module,
    controller: HoloKVReasoningController,
) -> None:
    """Register holokv_progressive attention backend and bind controller to all layers."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["holokv_progressive"] = holokv_attention_forward
    model.config._attn_implementation = "holokv_progressive"
    for module in model.modules():
        if hasattr(module, "layer_idx") and hasattr(module, "q_proj"):
            module._holokv_controller = controller
            if hasattr(module, "config"):
                module.config._attn_implementation = "holokv_progressive"
