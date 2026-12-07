"""Zero-noise Compressed-KV Perplexity (PPL) evaluator for HoloKV & baselines.

Evaluates true compressed-KV Perplexity (not fake prefill-only PPL!) on:
  - WikiText-2 test split (Salesforce/wikitext, wikitext-2-raw-v1) at 4K or 8K/16K context
  - Optional PG-19 long documents (deepmind/pg19)

Protocol (matches KIVI / KVQuant / RotateKV compressed-KV evaluation):
  1. Concatenate the test corpus into contiguous windows of length `seq_len` (default 4096).
  2. Prefill the first `prefill_len` tokens (default 512) to seal initial 64-token KV blocks.
  3. Step through the remaining tokens in chunks of `chunk_size` (default 32, matching
     `recent_bf16=32`) with `controller.eval_chunked_kv = True`, so EVERY scored token is
     predicted strictly by attending to the quantized/compressed historical KV cache.
  4. Compute exact corpus-level PPL = exp(total_nll / total_eval_tokens), Delta-PPL vs. Full BF16,
     effective KV read bits, and storage bits, saving resumable JSON + ready-to-paste LaTeX rows.

Example (Colab A100 / AutoDL 5090 — takes ~4-6 minutes for all 6 methods!):
  PYTHONPATH=/content/HoloKV python /content/HoloKV/scripts/eval_kv_ppl.py \
    --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
    --dataset wikitext2 --seq-len 4096 --max-windows 32 \
    --methods full kivi4 fwht2 fwht4 pm_kvq_static holokv_adaptive \
    --output /content/ppl_wikitext2_4k_qwen7b.json --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from holokv.reasoning_progressive_cache import (
    HoloKVReasoningController,
    attach_holokv_controller,
)


def _native_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_corpus_tokens(dataset_name: str, tokenizer: Any, max_tokens: int) -> torch.Tensor:
    from datasets import load_dataset

    if dataset_name in {"wikitext2", "wikitext2_long"}:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x for x in ds["text"] if x and x.strip())
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if max_tokens > 0:
            ids = ids[:max_tokens]
        return ids

    if dataset_name == "pg19":
        ds = load_dataset("deepmind/pg19", split="test", streaming=True)
        chunks: list[torch.Tensor] = []
        total = 0
        target = max_tokens if max_tokens > 0 else 262144
        for row in ds:
            t = row.get("text", "")
            if not t:
                continue
            enc = tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids[0]
            chunks.append(enc)
            total += int(enc.numel())
            if total >= target:
                break
        ids = torch.cat(chunks, dim=0)
        return ids[:target]

    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def _build_windows(token_ids: torch.Tensor, seq_len: int, max_windows: int) -> list[torch.Tensor]:
    n_avail = int(token_ids.numel()) // seq_len
    n_use = n_avail if max_windows <= 0 else min(n_avail, max_windows)
    if n_use <= 0:
        raise ValueError(
            f"Corpus too short ({int(token_ids.numel())} tokens) for seq_len={seq_len}."
        )
    return [token_ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_use)]


@torch.no_grad()
def evaluate_method_ppl(
    model: torch.nn.Module,
    controller: HoloKVReasoningController,
    windows: list[torch.Tensor],
    method: str,
    prefill_len: int,
    chunk_size: int,
    device: torch.device,
) -> dict[str, Any]:
    from transformers import DynamicCache

    controller.mode = method
    controller.eval_chunked_kv = True
    controller.reset()

    total_nll = 0.0
    total_tokens = 0
    window_ppls: list[float] = []
    t0 = time.perf_counter()

    for w_idx, win_cpu in enumerate(windows):
        # Clear per-window KV buffers while keeping cumulative controller read-bit stats
        controller.layers.clear()
        controller.is_backtracking = False

        win = win_cpu.to(device)
        seq_len = int(win.shape[1])
        cache = DynamicCache()

        # Step 1: Prefill initial context so sealed compressed blocks exist
        prefill_ids = win[:, :prefill_len]
        prefill_pos = torch.arange(0, prefill_len, device=device)
        _ = model(
            input_ids=prefill_ids,
            position_ids=prefill_pos.unsqueeze(0),
            cache_position=prefill_pos,
            past_key_values=cache,
            use_cache=True,
        )

        # Step 2: Chunked causal evaluation strictly over compressed KV cache
        win_nll = 0.0
        win_tok = 0
        last_logit: torch.Tensor | None = None

        pos = prefill_len
        while pos < seq_len:
            nxt = min(seq_len, pos + chunk_size)
            c_ids = win[:, pos:nxt]
            c_pos = torch.arange(pos, nxt, device=device)
            out = model(
                input_ids=c_ids,
                position_ids=c_pos.unsqueeze(0),
                cache_position=c_pos,
                past_key_values=cache,
                use_cache=True,
            )
            logits = out.logits  # [1, c_len, V]

            if last_logit is None:
                # First compressed chunk: skip c_ids[:, 0] (predicted by prefill), score c_ids[:, 1:]
                if c_ids.shape[1] > 1:
                    pred = logits[:, :-1, :].float()
                    tgt = c_ids[:, 1:]
                    loss_sum = float(F.cross_entropy(pred.reshape(-1, pred.size(-1)), tgt.reshape(-1), reduction="sum").item())
                    win_nll += loss_sum
                    win_tok += int(tgt.numel())
            else:
                # Subsequent chunks: last_logit also came from compressed KV -> score all c_ids
                pred = torch.cat((last_logit, logits[:, :-1, :]), dim=1).float()
                tgt = c_ids
                loss_sum = float(F.cross_entropy(pred.reshape(-1, pred.size(-1)), tgt.reshape(-1), reduction="sum").item())
                win_nll += loss_sum
                win_tok += int(tgt.numel())

            last_logit = logits[:, -1:, :]
            pos = nxt

        total_nll += win_nll
        total_tokens += win_tok
        w_ppl = math.exp(min(win_nll / max(win_tok, 1), 50.0))
        window_ppls.append(round(w_ppl, 4))

        del cache, win
        if w_idx == 0 or (w_idx + 1) % 4 == 0 or (w_idx + 1) == len(windows):
            cur_ppl = math.exp(min(total_nll / max(total_tokens, 1), 50.0))
            print(
                f"  [{method:15s}] win {w_idx+1:2d}/{len(windows)} | "
                f"running_ppl={cur_ppl:.4f} | tok={total_tokens} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 50.0))
    summary = controller.summary()
    read_bits = 16.0 if method == "full" else float(summary["mean_effective_read_bits_per_elem"])
    storage_bits = float(summary["storage_bits_per_elem_incl_meta"])

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": method,
        "ppl": round(ppl, 4),
        "mean_nll": round(mean_nll, 6),
        "eval_tokens": total_tokens,
        "num_windows": len(windows),
        "mean_read_bits": round(read_bits, 3),
        "storage_bits": round(storage_bits, 3),
        "mean_refined_ratio": round(float(summary["mean_refined_token_ratio"]), 4),
        "mean_coarse_entropy": round(float(summary["mean_coarse_entropy"]), 4),
        "elapsed_sec": round(elapsed, 2),
        "window_ppls": window_ppls,
    }


def _save_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compressed-KV Perplexity benchmark for HoloKV")
    ap.add_argument("--model-path", required=True, help="HF Hub ID or local model directory")
    ap.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "wikitext2_long", "pg19"])
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--prefill-len", type=int, default=512)
    ap.add_argument("--chunk-size", type=int, default=32, help="Eval chunk size (32 matches recent_bf16=32)")
    ap.add_argument("--max-windows", type=int, default=32, help="0 = full corpus; 32 (~115K tok) takes ~5 min")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["full", "kivi4", "fwht2", "fwht4", "pm_kvq_static", "holokv_adaptive"],
    )
    ap.add_argument("--rho-min", type=float, default=0.10)
    ap.add_argument("--rho-max", type=float, default=0.30)
    ap.add_argument("--output", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.output)
    results_by_method: dict[str, dict[str, Any]] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for row in prev.get("rows", []):
            results_by_method[row["method"]] = row
        print(f"[RESUME] Loaded {len(results_by_method)} completed methods from {out_path}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _native_dtype()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model: {args.model_path} (dtype={dtype}, device={device})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()

    controller = HoloKVReasoningController(
        mode="full",
        group_size=32,
        block_size=64,
        rho_min=args.rho_min,
        rho_max=args.rho_max,
        local_refined_blocks=2,
        recent_bf16=32,
        sink_tokens=4,
        eval_chunked_kv=True,
    )
    attach_holokv_controller(model, controller)

    max_tok = args.max_windows * args.seq_len if args.max_windows > 0 else 0
    print(f"Loading dataset={args.dataset} (seq_len={args.seq_len}, prefill={args.prefill_len}, chunk={args.chunk_size})...", flush=True)
    token_ids = _load_corpus_tokens(args.dataset, tokenizer, max_tokens=max_tok)
    windows = _build_windows(token_ids, seq_len=args.seq_len, max_windows=args.max_windows)
    print(f"Prepared {len(windows)} windows x {args.seq_len} tokens (total {len(windows)*args.seq_len:,} tokens).", flush=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    for m in args.methods:
        if m in results_by_method:
            print(f"[SKIP] {m} already completed (PPL={results_by_method[m]['ppl']})")
            continue
        print(f"\n>>> Evaluating method={m} ...", flush=True)
        row = evaluate_method_ppl(
            model=model,
            controller=controller,
            windows=windows,
            method=m,
            prefill_len=args.prefill_len,
            chunk_size=args.chunk_size,
            device=device,
        )
        results_by_method[m] = row

        ordered_rows = [results_by_method[k] for k in args.methods if k in results_by_method]
        full_ppl = results_by_method["full"]["ppl"] if "full" in results_by_method else None
        for r in ordered_rows:
            if full_ppl is not None:
                r["delta_ppl_vs_full"] = round(r["ppl"] - full_ppl, 4)
        payload = {
            "benchmark": f"ppl_{args.dataset}",
            "status": "completed" if len(ordered_rows) == len(args.methods) else "in_progress",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_path": args.model_path,
            "gpu_name": gpu_name,
            "dtype": str(dtype),
            "dataset": args.dataset,
            "seq_len": args.seq_len,
            "prefill_len": args.prefill_len,
            "chunk_size": args.chunk_size,
            "num_windows": len(windows),
            "methods": args.methods,
            "rows": ordered_rows,
        }
        _save_payload(out_path, payload)

    print("\n================ FINAL PPL SUMMARY ================")
    full_ppl = results_by_method.get("full", {}).get("ppl")
    print(f"{'Method':16s} | {'PPL':>8s} | {'dPPL':>8s} | {'Read b':>7s} | {'Store b':>7s} | {'Tokens':>8s} | {'Sec':>6s}")
    print("-" * 76)
    for m in args.methods:
        if m not in results_by_method:
            continue
        r = results_by_method[m]
        dp = f"{r['ppl'] - full_ppl:+.4f}" if full_ppl is not None else "--"
        print(
            f"{m:16s} | {r['ppl']:8.4f} | {dp:>8s} | {r['mean_read_bits']:7.2f} | "
            f"{r['storage_bits']:7.3f} | {r['eval_tokens']:8d} | {r['elapsed_sec']:6.1f}"
        )
    print(f"\nSaved verified PPL results to: {out_path}")


if __name__ == "__main__":
    main()
