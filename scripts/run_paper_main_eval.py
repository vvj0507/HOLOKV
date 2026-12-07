"""Unified, resumable paper benchmark runner for HoloKV v3.0.

Supports:
  - math500: HuggingFaceH4/MATH-500 Pass@1 (default 50 problems, max 4096 tokens)
  - aime24:  AIME 2024 competition math Pass@1 (30 problems, max 6144 tokens)
  - niah:    Single & Multi-Needle Long-Context NIAH at 4K/8K/16K across depths
             0.1 / 0.5 / 0.9 (directly tests reversible early-context retrieval
             where static decay PM-KVQ fails on depth=0.1!).

Features:
  - Supports both local paths (AutoDL) and HuggingFace Hub repo IDs (Colab A100).
  - Full checkpoint resume (`--resume`): never loses progress on Colab timeout.
  - Compares `full`, `kivi4`, `pm_kvq_static`, `fwht2`, `fwht4`, `holokv_adaptive`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from holokv.math_eval import FALLBACK_MATH_PROBLEMS, answers_match
from holokv.niah_eval import score_needle_answer
from holokv.reasoning_progressive_cache import (
    HoloKVReasoningController,
    attach_holokv_controller,
    is_backtracking_text,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METHODS = (
    "full",
    "kivi4",
    "pm_kvq_static",
    "fwht4",
    "holokv_adaptive",
)


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_hf_jsonl(repo_id: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    raw = hf_hub_download(repo_id, filename, repo_type="dataset")
    with open(raw, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_math_dataset(benchmark: str, num_problems: int, level_min: int = 1) -> list[dict[str, str]]:
    if benchmark == "math500":
        ds = None
        try:
            from datasets import load_dataset

            ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
        except Exception:
            try:
                ds = _load_hf_jsonl("HuggingFaceH4/MATH-500", "test.jsonl")
            except Exception as exc:
                print(f"[WARN] Failed loading MATH-500 ({exc}); using fallback.", flush=True)
        if ds:
            rows = []
            for idx, item in enumerate(ds):
                lvl = int(item.get("level", 3))
                if lvl >= level_min:
                    rows.append(
                        {
                            "id": str(item.get("unique_id", f"math500_{idx}")),
                            "level": str(lvl),
                            "problem": str(item["problem"]),
                            "answer": str(item["answer"]),
                        }
                    )
                if len(rows) >= num_problems:
                    break
            if rows:
                return rows
        return FALLBACK_MATH_PROBLEMS[:num_problems]

    if benchmark == "aime24":
        for repo in ("HuggingFaceH4/aime_2024", "Maxwell-Jia/AIME_2024"):
            try:
                from datasets import load_dataset

                ds = list(load_dataset(repo, split="train"))
                rows = []
                for idx, item in enumerate(ds[:num_problems]):
                    prob = item.get("problem") or item.get("Problem") or ""
                    ans = item.get("answer") or item.get("Answer") or ""
                    rows.append(
                        {
                            "id": str(item.get("id", item.get("ID", f"aime24_{idx}"))),
                            "level": "AIME",
                            "problem": str(prob),
                            "answer": str(ans),
                        }
                    )
                if rows:
                    return rows
            except Exception as exc:
                print(f"[WARN] Could not load {repo} ({exc})", flush=True)
        raise RuntimeError("Could not load AIME 2024 dataset from HuggingFace.")

    raise ValueError(f"Unknown math benchmark: {benchmark}")


def build_math_prompt(tokenizer: object, problem: str) -> torch.Tensor:
    msg = (
        "Solve the following math problem step by step. "
        "Put your final answer within \\boxed{}.\n\n"
        f"{problem}"
    )
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = f"User: {msg}\nAssistant:\n"
    return tokenizer(text, return_tensors="pt").input_ids


def build_niah_prompt(
    tokenizer: object,
    target_length: int,
    depth: float,
    needle_count: int,
) -> tuple[torch.Tensor, list[str]]:
    """Construct a clean single/multi-needle long-context prompt with exact depth placement."""
    filler = (
        "Archive log entry: routine calibration check completed across distributed compute nodes "
        "with nominal thermal margins and stable power delivery across all racks. "
    )
    codes = [f"HOLO-{1000 + target_length % 899 + i * 137}" for i in range(needle_count)]
    needles = [
        f"\n[CRITICAL RECORD #{i + 1}] The secret verification passkey #{i + 1} is {code}.\n"
        for i, code in enumerate(codes)
    ]
    question = (
        "\nQuestion: List ALL secret verification passkeys mentioned in the archive above, "
        "separated by commas, with no extra commentary. Answer:"
    )

    filler_ids = tokenizer.encode(filler, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    needle_id_lists = [tokenizer.encode(n, add_special_tokens=False) for n in needles]
    needle_total = sum(len(x) for x in needle_id_lists)
    filler_budget = max(256, target_length - len(q_ids) - needle_total - 16)

    # Spread multi-needles cleanly around `depth` (e.g. depth=0.1 places needle 1 at 10%, needle 2 at 25%)
    chunks: list[int] = []
    if tokenizer.bos_token_id is not None:
        chunks.append(tokenizer.bos_token_id)

    insert_positions = []
    for i in range(needle_count):
        pos_frac = min(0.92, depth + i * 0.15)
        insert_positions.append(int(filler_budget * pos_frac))

    cur_filler = 0
    for i, pos in enumerate(insert_positions):
        while cur_filler < pos:
            take = min(len(filler_ids), pos - cur_filler)
            chunks.extend(filler_ids[:take])
            cur_filler += take
        chunks.extend(needle_id_lists[i])

    while cur_filler < filler_budget:
        take = min(len(filler_ids), filler_budget - cur_filler)
        chunks.extend(filler_ids[:take])
        cur_filler += take

    chunks.extend(q_ids)
    return torch.tensor([chunks], dtype=torch.long), codes


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > top_p
        sorted_probs = torch.where(remove_mask, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_indices.gather(-1, sampled_sorted)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def generate_with_controller(
    model: torch.nn.Module,
    tokenizer: object,
    input_ids: torch.Tensor,
    controller: HoloKVReasoningController,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[str, int, float]:
    controller.reset()
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    eos_id = tokenizer.eos_token_id
    generated: list[int] = []
    recent_window_ids: list[int] = []
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=True, return_dict=True)
        past_key_values = outputs.past_key_values
        next_token = _sample_next_token(outputs.logits[:, -1, :], temperature, top_p, generator)

        for step in range(max_new_tokens):
            tok_id = int(next_token.item())
            if eos_id is not None and tok_id == eos_id:
                break
            generated.append(tok_id)
            recent_window_ids.append(tok_id)
            if len(recent_window_ids) > 12:
                recent_window_ids.pop(0)
            if step % 4 == 0:
                recent_text = tokenizer.decode(recent_window_ids, skip_special_tokens=True)
                controller.is_backtracking = is_backtracking_text(recent_text)

            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = outputs.past_key_values
            next_token = _sample_next_token(outputs.logits[:, -1, :], temperature, top_p, generator)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return tokenizer.decode(generated, skip_special_tokens=True), len(generated), elapsed


def aggregate_math(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_m: dict[str, list[dict[str, object]]] = {}
    for r in rows:
        by_m.setdefault(str(r["method"]), []).append(r)
    out = []
    for m, grp in by_m.items():
        n = len(grp)
        out.append(
            {
                "method": m,
                "problems": n,
                "pass_at_1": round(sum(bool(x["correct"]) for x in grp) / n, 4),
                "mean_gen_tokens": round(sum(int(x["gen_tokens"]) for x in grp) / n, 1),
                "mean_read_bits": round(
                    sum(float(x["controller_summary"]["mean_effective_read_bits_per_elem"]) for x in grp) / n, 3
                ),
                "storage_bits": float(grp[0]["controller_summary"]["storage_bits_per_elem_incl_meta"]),
                "mean_backtrack_rate": round(
                    sum(float(x["controller_summary"]["backtracking_trigger_rate"]) for x in grp) / n, 4
                ),
            }
        )
    return out


def aggregate_niah(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_m: dict[str, list[dict[str, object]]] = {}
    for r in rows:
        by_m.setdefault(str(r["method"]), []).append(r)
    out = []
    for m, grp in by_m.items():
        n = len(grp)
        depth01 = [x for x in grp if abs(float(x["depth"]) - 0.1) < 1e-6]
        out.append(
            {
                "method": m,
                "cases": n,
                "overall_retrieval_acc": round(sum(bool(x["retrieval_match"]) for x in grp) / n, 4),
                "depth_0.1_early_acc": round(
                    sum(bool(x["retrieval_match"]) for x in depth01) / max(len(depth01), 1), 4
                ),
                "mean_read_bits": round(
                    sum(float(x["controller_summary"]["mean_effective_read_bits_per_elem"]) for x in grp) / n, 3
                ),
                "storage_bits": float(grp[0]["controller_summary"]["storage_bits_per_elem_incl_meta"]),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("math500", "aime24", "niah"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--num-problems", type=int, default=50)
    parser.add_argument("--level-min", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--niah-lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--niah-depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--niah-needles", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--time-budget-min", type=float, default=240.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    started = time.monotonic()
    budget_sec = args.time_budget_min * 60.0
    local_only = Path(args.model_path).exists()

    print(f"Loading model ({'local' if local_only else 'HF Hub'}): {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=local_only,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)

    controller = HoloKVReasoningController()
    attach_holokv_controller(model, controller)

    # Load existing checkpoint if --resume
    existing_rows: list[dict[str, object]] = []
    done_keys: set[tuple[str, str]] = set()
    if args.resume and args.output.exists():
        prev = json.loads(args.output.read_text(encoding="utf-8"))
        existing_rows = list(prev.get("rows", []))
        for r in existing_rows:
            done_keys.add((str(r["case_id"]), str(r["method"])))
        print(f"[RESUME] Loaded {len(existing_rows)} completed runs from {args.output}", flush=True)

    payload: dict[str, object] = {
        "benchmark": args.benchmark,
        "status": "running",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "head_dim": head_dim,
        "methods": args.methods,
        "rows": existing_rows,
        "summaries": [],
    }
    save_json(args.output, payload)

    try:
        if args.benchmark in ("math500", "aime24"):
            problems = load_math_dataset(args.benchmark, args.num_problems, args.level_min)
            print(f"Loaded {len(problems)} problems for {args.benchmark}.", flush=True)
            for p_idx, prob in enumerate(problems):
                case_id = f"p{p_idx}_{prob['id']}"
                input_ids = build_math_prompt(tokenizer, prob["problem"])
                for method in args.methods:
                    if (case_id, method) in done_keys:
                        continue
                    if time.monotonic() - started >= budget_sec:
                        raise TimeoutError("Time budget reached")
                    controller.mode = method
                    text, gen_toks, elapsed = generate_with_controller(
                        model,
                        tokenizer,
                        input_ids,
                        controller,
                        args.max_new_tokens,
                        args.temperature,
                        args.top_p,
                        args.seed + p_idx,
                    )
                    ok, pred_norm, gold_norm = answers_match(text, prob["answer"])
                    csum = controller.summary(head_dim=head_dim)
                    row = {
                        "case_id": case_id,
                        "problem_index": p_idx,
                        "problem_id": prob["id"],
                        "level": prob.get("level", ""),
                        "method": method,
                        "correct": ok,
                        "pred_answer": pred_norm,
                        "gold_answer": gold_norm,
                        "gen_tokens": gen_toks,
                        "elapsed_sec": round(elapsed, 2),
                        "controller_summary": csum,
                        "response_tail": text[-320:],
                    }
                    payload["rows"].append(row)
                    done_keys.add((case_id, method))
                    print(
                        f"[{p_idx + 1}/{len(problems)}] {method:<16} ok={str(ok):<5} "
                        f"tok={gen_toks:<4} read_b={csum['mean_effective_read_bits_per_elem']:.2f} "
                        f"bt={csum['backtracking_trigger_rate']:.1%}",
                        flush=True,
                    )
                    payload["summaries"] = aggregate_math(payload["rows"])
                    save_json(args.output, payload)
        else:
            # Multi-Needle NIAH benchmark (greedy temperature=0.0 for deterministic retrieval)
            cases = [
                (length, depth, nc)
                for length in args.niah_lengths
                for depth in args.niah_depths
                for nc in args.niah_needles
            ]
            print(f"Running {len(cases)} NIAH cases x {len(args.methods)} methods...", flush=True)
            for c_idx, (length, depth, nc) in enumerate(cases):
                case_id = f"L{length}_D{depth}_N{nc}"
                input_ids, codes = build_niah_prompt(tokenizer, length, depth, nc)
                for method in args.methods:
                    if (case_id, method) in done_keys:
                        continue
                    if time.monotonic() - started >= budget_sec:
                        raise TimeoutError("Time budget reached")
                    controller.mode = method
                    text, gen_toks, elapsed = generate_with_controller(
                        model, tokenizer, input_ids, controller,
                        max_new_tokens=64, temperature=0.0, top_p=1.0, seed=args.seed,
                    )
                    sc = score_needle_answer(text, codes)
                    csum = controller.summary(head_dim=head_dim)
                    row = {
                        "case_id": case_id,
                        "context_length": length,
                        "depth": depth,
                        "needle_count": nc,
                        "expected_codes": codes,
                        "method": method,
                        "decoded_answer": text,
                        **sc,
                        "elapsed_sec": round(elapsed, 2),
                        "controller_summary": csum,
                    }
                    payload["rows"].append(row)
                    done_keys.add((case_id, method))
                    print(
                        f"[{c_idx + 1}/{len(cases)}] {case_id:<14} {method:<16} "
                        f"match={str(sc['retrieval_match']):<5} read_b={csum['mean_effective_read_bits_per_elem']:.2f}",
                        flush=True,
                    )
                    payload["summaries"] = aggregate_niah(payload["rows"])
                    save_json(args.output, payload)

        payload["status"] = "completed"
    except TimeoutError:
        payload["status"] = "time_budget_reached"
    finally:
        payload["elapsed_seconds"] = round(time.monotonic() - started, 2)
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        payload["summaries"] = (
            aggregate_niah(payload["rows"])
            if args.benchmark == "niah"
            else aggregate_math(payload["rows"])
        )
        save_json(args.output, payload)

    print(f"\n=== {args.benchmark.upper()} SUMMARY ===")
    print(json.dumps(payload["summaries"], indent=2))


if __name__ == "__main__":
    main()
