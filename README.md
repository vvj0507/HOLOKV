# HoloKV

**Block-Local RoPE-Tracking Unitary Holographic Progressive Bit-Plane KV-Cache Compression for Long-CoT and Long-Context LLM Inference**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](#installation)
[![Triton GPU Kernel](https://img.shields.io/badge/Triton-Single--Pass%20v3-teal.svg)](#quick-reproduction)
[![Paper](https://img.shields.io/badge/Manuscript-Neurocomputing%20(Submitted)-navy.svg)](paper/main.tex)

**HoloKV** is a **zero-calibration**, algorithm–hardware co-designed progressive bit-plane KV-cache compression framework tailored for Long Chain-of-Thought (Long-CoT) reasoning LLMs and high-concurrency long-context GPU serving.

<p align="center">
  <img src="paper/figures/fig1_architecture.png" width="96%" alt="HoloKV System Architecture"/>
</p>

---

## Key Highlights

- **Block-Local RoPE-Tracking Key Decomposition**: Seals contiguous 64-token KV blocks with exact per-block Key centroids $\boldsymbol{\mu}_{k,b}$ (+0.25 bit/Key metadata, 0.125 bit/elem across K+V) folded via Softmax shift-invariance, eliminating 2K+ token RoPE phase-drift repetition collapse (`0/3 -> 3/3` clean passes on 2K–3.8K Long-CoT trajectories).
- **Cauchy–Schwarz Optimal Channel Equalization + R-FWHT**: Closed-form online channel scaling paired with phase-randomized orthonormal Fast Walsh–Hadamard Transform (`Q = diag(s) H`) cuts 28-layer mean attention relative L2 error on `DeepSeek-R1-Distill-Qwen-7B` from `0.1459` (raw 4-bit) to **`0.0361`** (outperforming `KIVI-4bit` at `0.0506`).
- **Zero-Noise WikiText-2 4K PPL Anchor (114,656 Tokens)**: `HoloKV Full-4b` achieves **`+0.0048`** $\Delta$PPL on `Qwen-7B` (**10.1× tighter** than `KIVI-4bit` at `+0.0483`) and **`+0.0096`** on `Llama-8B`; `HoloKV-Adaptive` cuts $\Delta$PPL by **63.0%** (`Qwen-7B`) and **62.7%** (`Llama-8B`) vs. static allocation, winning **31 / 32 (96.9%)** 4K windows.
- **Real `uint8` 4-to-1 Stripe Bit-Plane Packing (`-71.88%` Real GPU KV VRAM)**: Zero BF16 history retained; decoupled 2-bit base + 2-bit residual planes + FP16 group-32 scales require **`4.50 bits/element`** packed (`72 B` vs. `256 B` in BF16; `4.625 bits/element` total including amortized $\boldsymbol{\mu}_{k,b}$, `-71.09%`).
- **Single-Pass Online Self-Refining Triton v3 Decode Kernel**: Calibrates running softmax peak $m_i$ on anchor blocks (Block `0` & Block `N-1`) and performs in-register 3-tier routing (Hot 4-bit / Warm 2-bit / Cold Value-skip) in **one kernel launch** with zero `k_base` re-reads (`max_abs_diff = 1.6e-7` vs. FP32 reference).
- **Dual-Hardware Serving Gains (`RTX 5090 32 GB` & `A100-SXM4 40 GB`)**: Up to **4.10×** kernel speedup (`RTX 5090`) and **2.32×–2.95×** (`A100-40GB`), **2.27× / 1.29×** real end-to-end 7B/8B decode speedup at `B=8, L=16K`, and **4× higher batch concurrency** without OOM—sustaining **1,048,576 concurrent KV tokens** (`B=32, L=32K`) at `223.4 tok/s` on a single 32 GB GPU.

---

## Verified Benchmark Summary

All numbers below are reproducible directly from the verified JSON logs archived in [`results/rtx5090/`](results/rtx5090/) and [`results/a100_40gb/`](results/a100_40gb/).

### 1. Zero-Noise Compressed-KV Perplexity (WikiText-2 4K, 114,656 Tokens, A100-40GB)

16 non-overlapping 4,096-token windows per model, 512-token prefill, 64-token causal decode chunks over strictly compressed historical KV caches (57,328 scored tokens per model).

| Method | Storage (b) | Qwen-7B PPL $\downarrow$ | Qwen $\Delta$PPL | Qwen Read b | Llama-8B PPL $\downarrow$ | Llama $\Delta$PPL | Llama Read b |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full BF16 | 16.000 | 22.7515 | 0.0000 | 16.00 | 11.4951 | 0.0000 | 16.00 |
| KIVI-4bit (ICML '24) | 5.000 | 22.7998 | +0.0483 | 5.42 | 11.4920 | -0.0031 | 5.42 |
| HoloKV Base-2b (`fwht2`) | 2.625 | 23.6535 | +0.9020 | 3.59 | 11.8369 | +0.3418 | 3.59 |
| **HoloKV Full-4b (`fwht4`)** | **4.625** | **22.7563** | **+0.0048** | 5.45 | **11.5047** | **+0.0096** | 5.45 |
| HoloKV-Static (Recent 30%) | 4.625 | 23.2630 | +0.5115 | 4.18 | 11.7453 | +0.2502 | 4.18 |
| **HoloKV-Adaptive (Dual-Trigger)** | **4.625** | **22.9407** | **+0.1892** | **4.22** | **11.5885** | **+0.0934** | **3.98** |

> `HoloKV-Adaptive` beats `HoloKV-Static` on **31/32 (96.9%)** windows (`16/16` on Qwen-7B, `15/16` on Llama-8B) while refining only `21.1%` vs. `31.9%` of blocks on Llama-8B.

### 2. Dual-Model Multi-Needle NIAH (216 Total Runs, 4K / 8K / 16K)

| Method | Qwen-7B Exact Set | Qwen-7B Recall | Qwen-7B Read b | Llama-8B Recall | Llama-8B Read b |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full BF16 | 77.8% (14/18) | 83.3% (15/18) | 16.00 | 100.0% (18/18) | 16.00 |
| KIVI-4bit | 66.7% (12/18) | 72.2% (13/18) | 5.06 | 100.0% (18/18) | 5.06 |
| R-FWHT 2-bit | 72.2% (13/18) | 72.2% (13/18) | 2.75 | 100.0% (18/18) | 2.75 |
| R-FWHT 4-bit | 77.8% (14/18) | 83.3% (15/18) | 4.73 | 100.0% (18/18) | 4.73 |
| **HoloKV-Static** | **83.3% (15/18)** | **83.3% (15/18)** | 3.35 | **100.0% (18/18)** | 3.36 |
| **HoloKV-Adaptive** | **77.8% (14/18)** | **83.3% (15/18)** | **3.34** | **100.0% (18/18)** | **3.02** |

### 3. Dual-Model Long-CoT MATH-500 Subsets ($T{=}0.6, \text{top\_p}{=}0.95$, max 4,096 tok)

| Model (Subset) | Method | Pass@1 | Solved | Mean Gen Tok | Mean Read b | BT Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen-7B** (12 prob, RTX 5090) | Full BF16 | 75.0% | 9/12 | 2,332 | 16.00 | — |
| **Qwen-7B** (12 prob, RTX 5090) | KIVI-4bit | 66.7% | 8/12 | 2,522 | 5.68 | — |
| **Qwen-7B** (12 prob, RTX 5090) | R-FWHT 4-bit | 66.7% | 8/12 | 2,385 | 5.93 | — |
| **Qwen-7B** (12 prob, RTX 5090) | **HoloKV-Static** | **83.3%** | **10/12** | 2,428 | **4.84** | 0.0% |
| **Qwen-7B** (12 prob, RTX 5090) | **HoloKV-Adaptive** | **75.0%** | **9/12** | 2,534 | 4.93 | 9.7% |
| **Llama-8B** (10 prob, A100-40GB) | Full BF16 | 80.0% | 8/10 | 1,607 | 16.00 | — |
| **Llama-8B** (10 prob, A100-40GB) | **HoloKV-Static** | **90.0%** | **9/10** | 1,461 | 5.66 | 0.0% |
| **Llama-8B** (10 prob, A100-40GB) | **HoloKV-Adaptive** | **80.0%** | **8/10** | 1,697 | **5.63** | 7.1% |

### 4. End-to-End 7B/8B Serving (Full Loaded Weights, Real Packed Triton v3)

| GPU / Model | Config ($B, L$) | BF16 Peak VRAM | HoloKV Peak VRAM | BF16 (tok/s) | HoloKV (tok/s) | Speedup / Capacity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090 32 GB** (`Qwen-7B`) | `B=8, L=16K` | 22.99 GB | **16.21 GB** | 99.7 | **226.6** | **2.27×** (`-6.78 GB`) |
| **RTX 5090 32 GB** (`Qwen-7B`) | `B=16, L=16K` | OOM | **18.18 GB** | OOM | **295.1** | **2× batch** |
| **RTX 5090 32 GB** (`Qwen-7B`) | `B=32, L=16K` | OOM | **22.13 GB** | OOM | **402.4** | **4× batch (4.04× peak)** |
| **RTX 5090 32 GB** (`Qwen-7B`) | `B=32, L=32K` | OOM | **30.02 GB** | OOM | **223.4** | **1.05M KV tokens** |
| **A100-40GB** (`Llama-8B`) | `B=8, L=16K` | 32.97 GB | **19.47 GB** | 41.7 | **53.9** | **1.29×** (`-13.50 GB`) |
| **A100-40GB** (`Llama-8B`) | `B=16, L=16K` | OOM | **23.98 GB** | OOM | **73.0** | **2× batch** |
| **A100-40GB** (`Llama-8B`) | `B=32, L=16K` | OOM | **33.00 GB** | OOM | **84.5** | **4× batch (2.03× peak)** |
| **A100-40GB** (`Llama-8B`) | `B=16, L=32K` | OOM | **33.00 GB** | OOM | **37.9** | **524K KV tokens** |

---

## Repository Structure

```text
HoloKV/
├── holokv/
│   ├── __init__.py                      # Lazy public API exports
│   ├── reasoning_progressive_cache.py   # Block-Local RoPE-Tracking R-FWHT Cache & HF Attention hook
│   ├── triton_bitplane_kernel.py        # 4-to-1 uint8 stripe packer & Single-Pass Triton v3 kernel
│   ├── progressive_bitplane_torch.py    # PyTorch bit-plane reference implementation
│   ├── progressive_bitplane_toy.py      # Dependency-free theoretical verification suite
│   ├── attention_error_bound.py         # Cauchy-Schwarz & attention error bound checks
│   ├── cache_compat.py                  # HuggingFace Transformers Cache compatibility layer
│   ├── math_eval.py                     # MATH-500 & AIME 2024 answer extraction and grading
│   └── niah_eval.py                     # Multi-Needle NIAH prompt generator and evaluator
├── scripts/
│   ├── eval_kv_ppl.py                   # Zero-noise WikiText-2 4K compressed-KV PPL evaluator
│   ├── run_paper_main_eval.py           # Resumable NIAH / MATH-500 / AIME 2024 benchmark runner
│   ├── bench_triton_speed_vram.py       # Dual-hardware Triton v3 correctness & latency benchmark
│   ├── bench_e2e_7b_vram_tps.py         # Full-model 7B/8B Peak VRAM, OOM cliff & throughput benchmark
│   ├── plot_paper_figures.py            # Regenerates 2D publication figures (Figs 1, 3-7) from JSON
│   ├── plot_3d_figures.py               # Regenerates 3D publication figures (Figs 2, 8) from JSON
│   ├── run_cpu_preflight.py             # Fast CPU-only sanity verification
│   └── HoloKV_Colab_A100.ipynb          # Reproducible Google Colab A100 notebook
├── results/
│   ├── rtx5090/                         # Verified RTX 5090 32 GB JSON logs (7 benchmarks)
│   └── a100_40gb/                       # Verified A100-SXM4 40 GB JSON logs (7 benchmarks)
├── paper/
│   ├── main.tex                         # Neurocomputing (elsarticle) LaTeX manuscript
│   ├── references.bib                   # Verified BibTeX bibliography
│   ├── Highlights.txt                   # Elsevier manuscript highlights
│   └── figures/                         # All 9 300-DPI publication figures (PDF + PNG)
├── tests/                               # Pytest unit test suite
├── CITATION.cff                         # GitHub citation metadata
├── LICENSE                              # MIT License
├── pyproject.toml                       # Editable Python package config
└── requirements.txt                     # Runtime & GPU benchmark dependencies
```

---

## Installation

```bash
git clone https://github.com/<your-username>/HoloKV.git
cd HoloKV

# Editable install (CPU-only tests & plotting)
pip install -e ".[plot,dev]"

# Full GPU & Triton v3 kernel environment (CUDA 12.x, PyTorch >= 2.4, Triton >= 3.0)
pip install -r requirements.txt
pip install -e .
```

---

## Quickstart API

### 1. Attach HoloKV to a HuggingFace Causal LM (`Qwen` / `Llama`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from holokv import HoloKVReasoningController, attach_holokv_controller

model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")

controller = HoloKVReasoningController(
    mode="holokv_adaptive",
    block_size=64,
    sink_tokens=4,
    rho_min=0.10,
    rho_max=0.30,
)
attach_holokv_controller(model, controller)
```

### 2. Real Packed `uint8` Bit-Planes & Single-Pass Triton v3 Decode Kernel
```python
import math
import torch
from holokv import (
    RealPackedBitPlaneKV,
    pack_q4_to_bitplanes,
    rfwht_forward,
    triton_holokv_single_pass_decode,
)
from holokv.reasoning_progressive_cache import quantize_rfwht_4bit_groupwise

B, H_q, H_kv, L, D = 8, 28, 4, 16384, 128
ones_scale = torch.ones(1, H_kv, 1, D, device="cuda", dtype=torch.float32)

q_rfwht = rfwht_forward(torch.randn(B, H_q, 1, D, device="cuda", dtype=torch.bfloat16))
k_q4, k_am = quantize_rfwht_4bit_groupwise(torch.randn(B, H_kv, L, D, device="cuda", dtype=torch.bfloat16), ones_scale)
v_q4, v_am = quantize_rfwht_4bit_groupwise(torch.randn(B, H_kv, L, D, device="cuda", dtype=torch.bfloat16), ones_scale)

k_base, k_res = pack_q4_to_bitplanes(k_q4)
v_base, v_res = pack_q4_to_bitplanes(v_q4)
packed_kv = RealPackedBitPlaneKV(k_base, k_res, k_am, v_base, v_res, v_am)  # 4.50 bits/elem (-71.88% GPU KV VRAM)

out = triton_holokv_single_pass_decode(
    q_rfwht, packed_kv, scaling=1.0 / math.sqrt(D), refine_delta=4.0, skip_delta=14.0
)
```

---

## Quick Reproduction

### 1. Run Unit Tests (CPU or GPU)
```bash
pytest -v
```

### 2. Zero-Noise WikiText-2 4K Compressed-KV Perplexity
```bash
PYTHONPATH=. python scripts/eval_kv_ppl.py \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --dataset wikitext2 --seq-len 4096 --prefill-len 512 --chunk-size 64 \
  --max-windows 16 \
  --methods full kivi4 fwht2 fwht4 pm_kvq_static holokv_adaptive \
  --output results/ppl_wikitext2_4k_qwen7b.json --resume
```

### 3. Multi-Needle NIAH & Long-CoT MATH-500
```bash
# Multi-Needle NIAH (4K / 8K / 16K, 108 runs)
PYTHONPATH=. python scripts/run_paper_main_eval.py \
  --benchmark niah \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --methods full kivi4 pm_kvq_static fwht2 fwht4 holokv_adaptive \
  --output results/niah_qwen7b.json --resume

# Long-CoT MATH-500 subset
PYTHONPATH=. python scripts/run_paper_main_eval.py \
  --benchmark math500 \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --num-problems 12 --max-new-tokens 4096 \
  --methods full kivi4 pm_kvq_static fwht4 holokv_adaptive \
  --output results/math500_qwen7b.json --resume
```

### 4. Triton v3 Kernel & End-to-End 7B/8B Serving Benchmarks
```bash
# Triton v3 numerical exactness (1.6e-7 vs FP32) & latency micro-benchmark
PYTHONPATH=. python scripts/bench_triton_speed_vram.py \
  --model-name qwen7b \
  --output results/triton_v3_qwen7b.json

# End-to-end 7B/8B Peak VRAM, OOM cliff, and throughput (tokens/s)
PYTHONPATH=. python scripts/bench_e2e_7b_vram_tps.py \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --output results/e2e_qwen7b.json
```

### 5. Regenerate All 9 Publication Figures from Verified JSON Logs
```bash
python scripts/plot_paper_figures.py
python scripts/plot_3d_figures.py
```

---

## Citation

If you find **HoloKV** useful in your research, please cite:

```bibtex
@article{jiang2026holokv,
  title   = {{HoloKV}: Block-Local {RoPE}-Tracking Unitary Holographic Progressive Bit-Plane {KV}-Cache Compression for Long-{CoT} and Long-Context {LLM} Inference},
  author  = {Jiang, Yijia},
  journal = {Submitted to Neurocomputing},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
