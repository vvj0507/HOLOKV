"""Real uint8 packed bit-plane storage and zero-double-read fused Triton decode kernels.

Key v2 optimization (eliminates Stage-2 k_base double-read):
  - Stage 1 reads `k_base` (2-bit) ONCE for all tokens, writing compact
    `coarse_logits` (bf16) and per-block max logits `block_max` (fp32).
  - Stage 2 iterates over blocks with Flash-style online softmax:
      * Selected blocks (5-15%): load `k_base + k_res` and `v_base + v_res` -> exact 4-bit.
      * Unselected warm blocks: NEVER reload `k_base` or `k_res` (reuse Stage-1 `coarse_logits`),
        load ONLY `v_base` (2-bit).
      * Unselected cold blocks with `block_max < global_max - skip_delta` (optional
        exact softmax-tail pruning, e.g. delta=14.0 -> exp(-14) < 1e-6): skip `v_base` too!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


def pack_q4_to_bitplanes(q4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack uint8 q4 [B, H_kv, T, 128] (values 0..15) into real 2-bit Base & Residual uint8."""
    if q4.shape[-1] != 128:
        raise ValueError(f"Triton bit-plane packing currently requires head_dim=128, got {q4.shape[-1]}")
    hi = (q4 >> 2) & 3
    lo = q4 & 3
    base_packed = (
        hi[..., 0:32]
        | (hi[..., 32:64] << 2)
        | (hi[..., 64:96] << 4)
        | (hi[..., 96:128] << 6)
    ).contiguous()
    res_packed = (
        lo[..., 0:32]
        | (lo[..., 32:64] << 2)
        | (lo[..., 64:96] << 4)
        | (lo[..., 96:128] << 6)
    ).contiguous()
    return base_packed, res_packed


def unpack_bitplanes_to_q4(base_packed: torch.Tensor, res_packed: torch.Tensor) -> torch.Tensor:
    b0 = base_packed & 3
    b1 = (base_packed >> 2) & 3
    b2 = (base_packed >> 4) & 3
    b3 = (base_packed >> 6) & 3
    r0 = res_packed & 3
    r1 = (res_packed >> 2) & 3
    r2 = (res_packed >> 4) & 3
    r3 = (res_packed >> 6) & 3
    return torch.cat(
        ((b0 << 2) | r0, (b1 << 2) | r1, (b2 << 2) | r2, (b3 << 2) | r3),
        dim=-1,
    )


@dataclass
class RealPackedBitPlaneKV:
    """Real GPU uint8-packed bit-plane KV cache (zero BF16 history storage)."""

    k_base: torch.Tensor    # [B, H_kv, T, 32] uint8
    k_res: torch.Tensor     # [B, H_kv, T, 32] uint8
    k_absmax: torch.Tensor  # [B, H_kv, T, 4]  bfloat16
    v_base: torch.Tensor    # [B, H_kv, T, 32] uint8
    v_res: torch.Tensor     # [B, H_kv, T, 32] uint8
    v_absmax: torch.Tensor  # [B, H_kv, T, 4]  bfloat16

    def actual_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.k_base, self.k_res, self.k_absmax, self.v_base, self.v_res, self.v_absmax)
        )


@triton.jit
def _stage1_base2_block_score_kernel(
    q_ptr,            # [B, H_q, 128]
    k_base_ptr,       # [B, H_kv, T, 32] uint8
    k_am_ptr,         # [B, H_kv, T, 4] bf16
    coarse_log_ptr,   # [B, H_q, T] fp32
    block_max_ptr,    # [B, H_q, NUM_BLOCKS] fp32
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kt,
    stride_ab, stride_ah, stride_at,
    stride_cb, stride_ch,
    stride_mb, stride_mh,
    T,
    n_rep,
    scaling,
    BLOCK_T: tl.constexpr,
):
    """Stage 1: Read 2-bit Base Keys ONCE; emit both coarse_logits and block_max."""
    b = tl.program_id(0)
    hq = tl.program_id(1)
    blk = tl.program_id(2)
    hkv = hq // n_rep

    offs_c = tl.arange(0, 32)
    q_base = q_ptr + b * stride_qb + hq * stride_qh
    q0 = tl.load(q_base + offs_c).to(tl.float32)
    q1 = tl.load(q_base + 32 + offs_c).to(tl.float32)
    q2 = tl.load(q_base + 64 + offs_c).to(tl.float32)
    q3 = tl.load(q_base + 96 + offs_c).to(tl.float32)

    t_start = blk * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    t_mask = offs_t < T

    kb_ptrs = k_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
    b_u8 = tl.load(kb_ptrs, mask=t_mask[:, None], other=0)

    am_base = k_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
    am0 = tl.load(am_base + 0, mask=t_mask, other=0.0).to(tl.float32)
    am1 = tl.load(am_base + 1, mask=t_mask, other=0.0).to(tl.float32)
    am2 = tl.load(am_base + 2, mask=t_mask, other=0.0).to(tl.float32)
    am3 = tl.load(am_base + 3, mask=t_mask, other=0.0).to(tl.float32)

    s0 = (2.0 * am0) / 15.0
    s1 = (2.0 * am1) / 15.0
    s2 = (2.0 * am2) / 15.0
    s3 = (2.0 * am3) / 15.0

    k0 = ((b_u8 & 3).to(tl.float32) * 4.0 + 1.5) * s0[:, None] - am0[:, None]
    k1 = (((b_u8 >> 2) & 3).to(tl.float32) * 4.0 + 1.5) * s1[:, None] - am1[:, None]
    k2 = (((b_u8 >> 4) & 3).to(tl.float32) * 4.0 + 1.5) * s2[:, None] - am2[:, None]
    k3 = (((b_u8 >> 6) & 3).to(tl.float32) * 4.0 + 1.5) * s3[:, None] - am3[:, None]

    dot = (
        tl.sum(k0 * q0[None, :], axis=1)
        + tl.sum(k1 * q1[None, :], axis=1)
        + tl.sum(k2 * q2[None, :], axis=1)
        + tl.sum(k3 * q3[None, :], axis=1)
    ) * scaling
    dot = tl.where(t_mask, dot, -1e9)
    tl.store(coarse_log_ptr + b * stride_cb + hq * stride_ch + offs_t, dot, mask=t_mask)
    bmax = tl.max(dot, axis=0)
    tl.store(block_max_ptr + b * stride_mb + hq * stride_mh + blk, bmax)


@triton.jit
def _stage2_zero_reread_attn_kernel(
    q_ptr,            # [B, H_q, 128]
    k_base_ptr,       # [B, H_kv, T, 32] uint8
    k_res_ptr,        # [B, H_kv, T, 32] uint8
    k_am_ptr,         # [B, H_kv, T, 4]  bf16
    v_base_ptr,       # [B, H_kv, T, 32] uint8
    v_res_ptr,        # [B, H_kv, T, 32] uint8
    v_am_ptr,         # [B, H_kv, T, 4]  bf16
    coarse_log_ptr,   # [B, H_q, T] fp32 (reused for unselected blocks -> ZERO k_base reread!)
    block_max_ptr,    # [B, H_q, NUM_BLOCKS] fp32
    global_max_ptr,   # [B, H_q] fp32
    sel_mask_ptr,     # [B, H_kv, NUM_BLOCKS] uint8
    out_ptr,          # [B, H_q, 128] fp32
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kt,
    stride_ab, stride_ah, stride_at,
    stride_cb, stride_ch,
    stride_mb, stride_mh,
    stride_gb,
    stride_sb, stride_sh,
    stride_ob, stride_oh,
    T,
    num_blocks,
    n_rep,
    scaling,
    skip_delta,       # e.g. 14.0 skips blocks with exp(-14)<1e-6; <=0 disables skip
    USE_COARSE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Stage 2: Never re-reads k_base for unselected blocks; optionally skips dead V blocks."""
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // n_rep

    offs_c = tl.arange(0, 32)
    q_base = q_ptr + b * stride_qb + hq * stride_qh
    q0 = tl.load(q_base + offs_c).to(tl.float32)
    q1 = tl.load(q_base + 32 + offs_c).to(tl.float32)
    q2 = tl.load(q_base + 64 + offs_c).to(tl.float32)
    q3 = tl.load(q_base + 96 + offs_c).to(tl.float32)

    gmax = tl.load(global_max_ptr + b * stride_gb + hq) if USE_COARSE else 0.0
    m_i = -1e9
    l_i = 0.0
    acc0 = tl.zeros([32], dtype=tl.float32)
    acc1 = tl.zeros([32], dtype=tl.float32)
    acc2 = tl.zeros([32], dtype=tl.float32)
    acc3 = tl.zeros([32], dtype=tl.float32)

    for blk in range(0, num_blocks):
        is_sel = tl.load(sel_mask_ptr + b * stride_sb + hkv * stride_sh + blk)
        run_blk = 1
        if USE_COARSE and (skip_delta > 0.0):
            if is_sel == 0:
                bmax = tl.load(block_max_ptr + b * stride_mb + hq * stride_mh + blk)
                if (gmax - bmax) > skip_delta:
                    run_blk = 0

        if run_blk != 0:
            t_start = blk * BLOCK_T
            offs_t = t_start + tl.arange(0, BLOCK_T)
            t_mask = offs_t < T

            if is_sel != 0:
                # SELECTED BLOCK: read Base + Residual K & V -> exact 4-bit
                kb_ptrs = k_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                kr_ptrs = k_res_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                kb_u8 = tl.load(kb_ptrs, mask=t_mask[:, None], other=0)
                kr_u8 = tl.load(kr_ptrs, mask=t_mask[:, None], other=0)

                kam_base = k_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
                kam0 = tl.load(kam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
                kam1 = tl.load(kam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
                kam2 = tl.load(kam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
                kam3 = tl.load(kam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
                ks0 = (2.0 * kam0) / 15.0
                ks1 = (2.0 * kam1) / 15.0
                ks2 = (2.0 * kam2) / 15.0
                ks3 = (2.0 * kam3) / 15.0

                k0 = (((kb_u8 & 3) << 2) | (kr_u8 & 3)).to(tl.float32) * ks0[:, None] - kam0[:, None]
                k1 = ((((kb_u8 >> 2) & 3) << 2) | ((kr_u8 >> 2) & 3)).to(tl.float32) * ks1[:, None] - kam1[:, None]
                k2 = ((((kb_u8 >> 4) & 3) << 2) | ((kr_u8 >> 4) & 3)).to(tl.float32) * ks2[:, None] - kam2[:, None]
                k3 = ((((kb_u8 >> 6) & 3) << 2) | ((kr_u8 >> 6) & 3)).to(tl.float32) * ks3[:, None] - kam3[:, None]

                logits = (
                    tl.sum(k0 * q0[None, :], axis=1)
                    + tl.sum(k1 * q1[None, :], axis=1)
                    + tl.sum(k2 * q2[None, :], axis=1)
                    + tl.sum(k3 * q3[None, :], axis=1)
                ) * scaling
                logits = tl.where(t_mask, logits, -1e9)

                vb_ptrs = v_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                vr_ptrs = v_res_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                vb_u8 = tl.load(vb_ptrs, mask=t_mask[:, None], other=0)
                vr_u8 = tl.load(vr_ptrs, mask=t_mask[:, None], other=0)
                vam_base = v_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
                vam0 = tl.load(vam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
                vam1 = tl.load(vam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
                vam2 = tl.load(vam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
                vam3 = tl.load(vam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
                vs0 = (2.0 * vam0) / 15.0
                vs1 = (2.0 * vam1) / 15.0
                vs2 = (2.0 * vam2) / 15.0
                vs3 = (2.0 * vam3) / 15.0

                v0 = (((vb_u8 & 3) << 2) | (vr_u8 & 3)).to(tl.float32) * vs0[:, None] - vam0[:, None]
                v1 = ((((vb_u8 >> 2) & 3) << 2) | ((vr_u8 >> 2) & 3)).to(tl.float32) * vs1[:, None] - vam1[:, None]
                v2 = ((((vb_u8 >> 4) & 3) << 2) | ((vr_u8 >> 4) & 3)).to(tl.float32) * vs2[:, None] - vam2[:, None]
                v3 = ((((vb_u8 >> 6) & 3) << 2) | ((vr_u8 >> 6) & 3)).to(tl.float32) * vs3[:, None] - vam3[:, None]
            else:
                # UNSELECTED BLOCK: reuse Stage-1 coarse logits (ZERO K HBM reads!) when USE_COARSE
                if USE_COARSE:
                    logits = tl.load(
                        coarse_log_ptr + b * stride_cb + hq * stride_ch + offs_t,
                        mask=t_mask,
                        other=-1e9,
                    )
                else:
                    kb_ptrs = k_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                    kb_u8 = tl.load(kb_ptrs, mask=t_mask[:, None], other=0)
                    kam_base = k_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
                    kam0 = tl.load(kam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
                    kam1 = tl.load(kam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
                    kam2 = tl.load(kam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
                    kam3 = tl.load(kam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
                    ks0 = (2.0 * kam0) / 15.0
                    ks1 = (2.0 * kam1) / 15.0
                    ks2 = (2.0 * kam2) / 15.0
                    ks3 = (2.0 * kam3) / 15.0
                    k0 = ((kb_u8 & 3).to(tl.float32) * 4.0 + 1.5) * ks0[:, None] - kam0[:, None]
                    k1 = (((kb_u8 >> 2) & 3).to(tl.float32) * 4.0 + 1.5) * ks1[:, None] - kam1[:, None]
                    k2 = (((kb_u8 >> 4) & 3).to(tl.float32) * 4.0 + 1.5) * ks2[:, None] - kam2[:, None]
                    k3 = (((kb_u8 >> 6) & 3).to(tl.float32) * 4.0 + 1.5) * ks3[:, None] - kam3[:, None]
                    logits = (
                        tl.sum(k0 * q0[None, :], axis=1)
                        + tl.sum(k1 * q1[None, :], axis=1)
                        + tl.sum(k2 * q2[None, :], axis=1)
                        + tl.sum(k3 * q3[None, :], axis=1)
                    ) * scaling
                    logits = tl.where(t_mask, logits, -1e9)

                # Load ONLY 2-bit Base Value
                vb_ptrs = v_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                vb_u8 = tl.load(vb_ptrs, mask=t_mask[:, None], other=0)
                vam_base = v_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
                vam0 = tl.load(vam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
                vam1 = tl.load(vam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
                vam2 = tl.load(vam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
                vam3 = tl.load(vam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
                vs0 = (2.0 * vam0) / 15.0
                vs1 = (2.0 * vam1) / 15.0
                vs2 = (2.0 * vam2) / 15.0
                vs3 = (2.0 * vam3) / 15.0

                v0 = ((vb_u8 & 3).to(tl.float32) * 4.0 + 1.5) * vs0[:, None] - vam0[:, None]
                v1 = (((vb_u8 >> 2) & 3).to(tl.float32) * 4.0 + 1.5) * vs1[:, None] - vam1[:, None]
                v2 = (((vb_u8 >> 4) & 3).to(tl.float32) * 4.0 + 1.5) * vs2[:, None] - vam2[:, None]
                v3 = (((vb_u8 >> 6) & 3).to(tl.float32) * 4.0 + 1.5) * vs3[:, None] - vam3[:, None]

            m_blk = tl.max(logits, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(t_mask, tl.exp(logits - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
            acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
            acc2 = acc2 * alpha + tl.sum(p[:, None] * v2, axis=0)
            acc3 = acc3 * alpha + tl.sum(p[:, None] * v3, axis=0)

            m_i = m_new
            l_i = l_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-12)
    out_base = out_ptr + b * stride_ob + hq * stride_oh
    tl.store(out_base + offs_c, acc0 * inv_l)
    tl.store(out_base + 32 + offs_c, acc1 * inv_l)
    tl.store(out_base + 64 + offs_c, acc2 * inv_l)
    tl.store(out_base + 96 + offs_c, acc3 * inv_l)


def triton_holokv_decode(
    q_rfwht: torch.Tensor,          # [B, H_q, 1, 128]
    kv: RealPackedBitPlaneKV,
    scaling: float,
    refine_ratio: float = 0.15,
    block_size: int = 64,
    mode: str = "progressive",      # "base2", "full4", "progressive"
    skip_delta: float = 0.0,        # >0 (e.g. 14.0) skips dead V blocks with weight < exp(-delta)
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_q, q_len, dim = q_rfwht.shape
    assert q_len == 1 and dim == 128
    n_kv = int(kv.k_base.shape[1])
    seq_len = int(kv.k_base.shape[2])
    n_rep = n_q // n_kv
    num_blocks = math.ceil(seq_len / block_size)

    q_3d = q_rfwht.squeeze(2).contiguous()

    if mode == "base2":
        sel_mask = torch.zeros((bsz, n_kv, num_blocks), dtype=torch.uint8, device=q_rfwht.device)
        coarse_logits = torch.empty((1, 1, 1), dtype=torch.float32, device=q_rfwht.device)
        block_max = torch.empty((bsz, n_q, num_blocks), dtype=torch.float32, device=q_rfwht.device)
        global_max = torch.zeros((bsz, n_q), dtype=torch.float32, device=q_rfwht.device)
        use_coarse = False
    elif mode == "full4":
        sel_mask = torch.ones((bsz, n_kv, num_blocks), dtype=torch.uint8, device=q_rfwht.device)
        coarse_logits = torch.empty((1, 1, 1), dtype=torch.float32, device=q_rfwht.device)
        block_max = torch.empty((bsz, n_q, num_blocks), dtype=torch.float32, device=q_rfwht.device)
        global_max = torch.zeros((bsz, n_q), dtype=torch.float32, device=q_rfwht.device)
        use_coarse = False
    elif mode == "progressive":
        coarse_logits = torch.empty((bsz, n_q, seq_len), dtype=torch.float32, device=q_rfwht.device)
        block_max = torch.empty((bsz, n_q, num_blocks), dtype=torch.float32, device=q_rfwht.device)
        _stage1_base2_block_score_kernel[(bsz, n_q, num_blocks)](
            q_3d,
            kv.k_base,
            kv.k_absmax,
            coarse_logits,
            block_max,
            q_3d.stride(0), q_3d.stride(1),
            kv.k_base.stride(0), kv.k_base.stride(1), kv.k_base.stride(2),
            kv.k_absmax.stride(0), kv.k_absmax.stride(1), kv.k_absmax.stride(2),
            coarse_logits.stride(0), coarse_logits.stride(1),
            block_max.stride(0), block_max.stride(1),
            seq_len,
            n_rep,
            scaling,
            BLOCK_T=block_size,
        )
        global_max = block_max.amax(dim=-1).contiguous()  # [B, H_q]
        kv_block_max = block_max.view(bsz, n_kv, n_rep, num_blocks).amax(dim=2)
        k_blocks = min(num_blocks, max(1, int(math.ceil(num_blocks * refine_ratio))))
        top_idx = torch.topk(kv_block_max, k_blocks, dim=-1).indices
        sel_mask = torch.zeros((bsz, n_kv, num_blocks), dtype=torch.uint8, device=q_rfwht.device)
        sel_mask.scatter_(dim=-1, index=top_idx, value=1)
        sel_mask[:, :, 0] = 1
        sel_mask[:, :, -1] = 1
        use_coarse = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    out_3d = torch.empty((bsz, n_q, 128), dtype=torch.float32, device=q_rfwht.device)
    _stage2_zero_reread_attn_kernel[(bsz, n_q)](
        q_3d,
        kv.k_base,
        kv.k_res,
        kv.k_absmax,
        kv.v_base,
        kv.v_res,
        kv.v_absmax,
        coarse_logits,
        block_max,
        global_max,
        sel_mask,
        out_3d,
        q_3d.stride(0), q_3d.stride(1),
        kv.k_base.stride(0), kv.k_base.stride(1), kv.k_base.stride(2),
        kv.k_absmax.stride(0), kv.k_absmax.stride(1), kv.k_absmax.stride(2),
        coarse_logits.stride(0), coarse_logits.stride(1),
        block_max.stride(0), block_max.stride(1),
        global_max.stride(0),
        sel_mask.stride(0), sel_mask.stride(1),
        out_3d.stride(0), out_3d.stride(1),
        seq_len,
        num_blocks,
        n_rep,
        scaling,
        skip_delta,
        USE_COARSE=use_coarse,
        BLOCK_T=block_size,
    )
    return out_3d.unsqueeze(2), sel_mask


@triton.jit
def _single_pass_self_refining_kernel(
    q_ptr,          # [B, H_q, 128]
    k_base_ptr,     # [B, H_kv, T, 32] uint8
    k_res_ptr,      # [B, H_kv, T, 32] uint8
    k_am_ptr,       # [B, H_kv, T, 4]  bf16
    v_base_ptr,     # [B, H_kv, T, 32] uint8
    v_res_ptr,      # [B, H_kv, T, 32] uint8
    v_am_ptr,       # [B, H_kv, T, 4]  bf16
    out_ptr,        # [B, H_q, 128] fp32
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kt,
    stride_ab, stride_ah, stride_at,
    stride_ob, stride_oh,
    T,
    num_blocks,
    n_rep,
    scaling,
    refine_delta,   # refine block to 4-bit if m_blk >= m_i - refine_delta (e.g. 3.5 linear, 5.5 backtrack)
    skip_delta,     # skip V read completely if m_blk < m_i - skip_delta (e.g. 14.0 -> exp(-14) < 1e-6)
    BLOCK_T: tl.constexpr,
):
    """Single-Pass Online Self-Refining Bit-Plane Kernel (Triton v3).

    Zero Stage-1 launch, zero topk, zero coarse_logits HBM traffic, zero k_base re-read!
    Processes block 0 (sinks) and block num_blocks-1 (recent) first so the running
    softmax peak m_i is immediately calibrated before scanning historical blocks.
    """
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // n_rep

    offs_c = tl.arange(0, 32)
    q_base = q_ptr + b * stride_qb + hq * stride_qh
    q0 = tl.load(q_base + offs_c).to(tl.float32)
    q1 = tl.load(q_base + 32 + offs_c).to(tl.float32)
    q2 = tl.load(q_base + 64 + offs_c).to(tl.float32)
    q3 = tl.load(q_base + 96 + offs_c).to(tl.float32)

    m_i = -1e9
    l_i = 0.0
    acc0 = tl.zeros([32], dtype=tl.float32)
    acc1 = tl.zeros([32], dtype=tl.float32)
    acc2 = tl.zeros([32], dtype=tl.float32)
    acc3 = tl.zeros([32], dtype=tl.float32)

    for step in range(0, num_blocks):
        # Visit order: step 0 -> blk 0 (sinks), step 1 -> blk num_blocks-1 (recent), then 1..num_blocks-2
        if step == 0:
            blk = 0
        elif step == 1 and num_blocks > 1:
            blk = num_blocks - 1
        else:
            blk = step - 1

        is_anchor = (blk == 0) or (blk == num_blocks - 1)
        t_start = blk * BLOCK_T
        offs_t = t_start + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T

        # Always load 2-bit Base Key + absmax ONCE into registers
        kb_ptrs = k_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
        kb_u8 = tl.load(kb_ptrs, mask=t_mask[:, None], other=0)
        kam_base = k_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
        kam0 = tl.load(kam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
        kam1 = tl.load(kam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
        kam2 = tl.load(kam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
        kam3 = tl.load(kam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
        ks0 = (2.0 * kam0) / 15.0
        ks1 = (2.0 * kam1) / 15.0
        ks2 = (2.0 * kam2) / 15.0
        ks3 = (2.0 * kam3) / 15.0

        # Coarse 2-bit logits in registers
        k0_b = ((kb_u8 & 3).to(tl.float32) * 4.0 + 1.5) * ks0[:, None] - kam0[:, None]
        k1_b = (((kb_u8 >> 2) & 3).to(tl.float32) * 4.0 + 1.5) * ks1[:, None] - kam1[:, None]
        k2_b = (((kb_u8 >> 4) & 3).to(tl.float32) * 4.0 + 1.5) * ks2[:, None] - kam2[:, None]
        k3_b = (((kb_u8 >> 6) & 3).to(tl.float32) * 4.0 + 1.5) * ks3[:, None] - kam3[:, None]
        logits = (
            tl.sum(k0_b * q0[None, :], axis=1)
            + tl.sum(k1_b * q1[None, :], axis=1)
            + tl.sum(k2_b * q2[None, :], axis=1)
            + tl.sum(k3_b * q3[None, :], axis=1)
        ) * scaling
        logits = tl.where(t_mask, logits, -1e9)
        m_blk = tl.max(logits, axis=0)

        # Tier 3: Dead cold block (exp(m_blk - m_i) < exp(-skip_delta)) -> SKIP ALL K_res, V_base, V_res!
        skip_blk = (not is_anchor) and (skip_delta > 0.0) and ((m_i - m_blk) > skip_delta)
        if not skip_blk:
            do_refine = is_anchor or ((m_i - m_blk) <= refine_delta)

            vb_ptrs = v_base_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
            vb_u8 = tl.load(vb_ptrs, mask=t_mask[:, None], other=0)
            vam_base = v_am_ptr + b * stride_ab + hkv * stride_ah + offs_t * stride_at
            vam0 = tl.load(vam_base + 0, mask=t_mask, other=0.0).to(tl.float32)
            vam1 = tl.load(vam_base + 1, mask=t_mask, other=0.0).to(tl.float32)
            vam2 = tl.load(vam_base + 2, mask=t_mask, other=0.0).to(tl.float32)
            vam3 = tl.load(vam_base + 3, mask=t_mask, other=0.0).to(tl.float32)
            vs0 = (2.0 * vam0) / 15.0
            vs1 = (2.0 * vam1) / 15.0
            vs2 = (2.0 * vam2) / 15.0
            vs3 = (2.0 * vam3) / 15.0

            if do_refine:
                # Tier 1: Hot/Anchor block -> load ONLY k_res + v_res (kb_u8 ALREADY in registers!)
                kr_ptrs = k_res_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                kr_u8 = tl.load(kr_ptrs, mask=t_mask[:, None], other=0)
                vr_ptrs = v_res_ptr + b * stride_kb + hkv * stride_kh + offs_t[:, None] * stride_kt + offs_c[None, :]
                vr_u8 = tl.load(vr_ptrs, mask=t_mask[:, None], other=0)

                k0 = (((kb_u8 & 3) << 2) | (kr_u8 & 3)).to(tl.float32) * ks0[:, None] - kam0[:, None]
                k1 = ((((kb_u8 >> 2) & 3) << 2) | ((kr_u8 >> 2) & 3)).to(tl.float32) * ks1[:, None] - kam1[:, None]
                k2 = ((((kb_u8 >> 4) & 3) << 2) | ((kr_u8 >> 4) & 3)).to(tl.float32) * ks2[:, None] - kam2[:, None]
                k3 = ((((kb_u8 >> 6) & 3) << 2) | ((kr_u8 >> 6) & 3)).to(tl.float32) * ks3[:, None] - kam3[:, None]
                logits = (
                    tl.sum(k0 * q0[None, :], axis=1)
                    + tl.sum(k1 * q1[None, :], axis=1)
                    + tl.sum(k2 * q2[None, :], axis=1)
                    + tl.sum(k3 * q3[None, :], axis=1)
                ) * scaling
                logits = tl.where(t_mask, logits, -1e9)
                m_blk = tl.max(logits, axis=0)

                v0 = (((vb_u8 & 3) << 2) | (vr_u8 & 3)).to(tl.float32) * vs0[:, None] - vam0[:, None]
                v1 = ((((vb_u8 >> 2) & 3) << 2) | ((vr_u8 >> 2) & 3)).to(tl.float32) * vs1[:, None] - vam1[:, None]
                v2 = ((((vb_u8 >> 4) & 3) << 2) | ((vr_u8 >> 4) & 3)).to(tl.float32) * vs2[:, None] - vam2[:, None]
                v3 = ((((vb_u8 >> 6) & 3) << 2) | ((vr_u8 >> 6) & 3)).to(tl.float32) * vs3[:, None] - vam3[:, None]
            else:
                # Tier 2: Warm block -> reuse logits_2b in registers, 2-bit Base Value only!
                v0 = ((vb_u8 & 3).to(tl.float32) * 4.0 + 1.5) * vs0[:, None] - vam0[:, None]
                v1 = (((vb_u8 >> 2) & 3).to(tl.float32) * 4.0 + 1.5) * vs1[:, None] - vam1[:, None]
                v2 = (((vb_u8 >> 4) & 3).to(tl.float32) * 4.0 + 1.5) * vs2[:, None] - vam2[:, None]
                v3 = (((vb_u8 >> 6) & 3).to(tl.float32) * 4.0 + 1.5) * vs3[:, None] - vam3[:, None]

            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(t_mask, tl.exp(logits - m_new), 0.0)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
            acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
            acc2 = acc2 * alpha + tl.sum(p[:, None] * v2, axis=0)
            acc3 = acc3 * alpha + tl.sum(p[:, None] * v3, axis=0)

            m_i = m_new
            l_i = l_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-12)
    out_base = out_ptr + b * stride_ob + hq * stride_oh
    tl.store(out_base + offs_c, acc0 * inv_l)
    tl.store(out_base + 32 + offs_c, acc1 * inv_l)
    tl.store(out_base + 64 + offs_c, acc2 * inv_l)
    tl.store(out_base + 96 + offs_c, acc3 * inv_l)


def triton_holokv_single_pass_decode(
    q_rfwht: torch.Tensor,          # [B, H_q, 1, 128]
    kv: RealPackedBitPlaneKV,
    scaling: float,
    refine_delta: float = 4.0,
    skip_delta: float = 14.0,
    block_size: int = 64,
) -> torch.Tensor:
    """Single-Pass Online Self-Refining Decode (Triton v3) -> [B, H_q, 1, 128] fp32."""
    bsz, n_q, q_len, dim = q_rfwht.shape
    assert q_len == 1 and dim == 128
    n_kv = int(kv.k_base.shape[1])
    seq_len = int(kv.k_base.shape[2])
    n_rep = n_q // n_kv
    num_blocks = math.ceil(seq_len / block_size)

    q_3d = q_rfwht.squeeze(2).contiguous()
    out_3d = torch.empty((bsz, n_q, 128), dtype=torch.float32, device=q_rfwht.device)
    _single_pass_self_refining_kernel[(bsz, n_q)](
        q_3d,
        kv.k_base,
        kv.k_res,
        kv.k_absmax,
        kv.v_base,
        kv.v_res,
        kv.v_absmax,
        out_3d,
        q_3d.stride(0), q_3d.stride(1),
        kv.k_base.stride(0), kv.k_base.stride(1), kv.k_base.stride(2),
        kv.k_absmax.stride(0), kv.k_absmax.stride(1), kv.k_absmax.stride(2),
        out_3d.stride(0), out_3d.stride(1),
        seq_len,
        num_blocks,
        n_rep,
        scaling,
        refine_delta,
        skip_delta,
        BLOCK_T=block_size,
    )
    return out_3d.unsqueeze(2)
