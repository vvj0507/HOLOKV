import math
import random
import unittest

from holokv.progressive_bitplane_toy import (
    ProgressiveBitPlaneCache,
    evaluate_against_full,
    full_attention,
    fwht,
    quantize_bitplane_4bit,
)


def _rand_vec(rng: random.Random, dim: int, scale: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(dim)]


def _normalize(vec: list[float], target_norm: float = 1.0) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    factor = target_norm / norm
    return [x * factor for x in vec]


def _make_outlier_dataset(
    seed: int = 42,
    seq_len: int = 256,
    head_dim: int = 64,
    outlier_scale: float = 14.0,
) -> tuple[list[list[float]], list[list[float]], list[tuple[int, list[float]]]]:
    """Create a synthetic KV cache with realistic LLM channel outliers and 4 needles."""
    rng = random.Random(seed)
    keys = [_rand_vec(rng, head_dim, scale=0.8) for _ in range(seq_len)]
    values = [_rand_vec(rng, head_dim, scale=1.0) for _ in range(seq_len)]

    # Inject strong channel outliers on channels 0 and 1 (typical Llama/Qwen Key behavior)
    for k in keys:
        k[0] += rng.choice([-1.0, 1.0]) * outlier_scale
        k[1] += rng.choice([-1.0, 1.0]) * (outlier_scale * 0.7)
    for v in values:
        v[0] += rng.choice([-1.0, 1.0]) * (outlier_scale * 0.4)

    # Inject 4 distinct needle tokens in 4 separate blocks, each matched by a distinct decode query
    needle_positions = [21, 87, 155, 229]
    queries: list[tuple[int, list[float]]] = []
    for idx, pos in enumerate(needle_positions):
        # Query lives in non-outlier subspace so raw 2-bit quantization gets wrecked by channel outliers
        q = [0.0, 0.0] + _rand_vec(rng, head_dim - 2, scale=1.0)
        q = _normalize(q, target_norm=math.sqrt(head_dim) * 1.2)
        # Needle key aligns strongly with q on non-outlier channels, while still carrying outliers
        needle_k = [keys[pos][0], keys[pos][1]] + [x * 0.85 for x in q[2:]]
        keys[pos] = needle_k
        # Distinct high-signal value for each needle
        needle_v = _rand_vec(rng, head_dim, scale=0.5)
        needle_v[4 + idx] = 8.0
        values[pos] = needle_v
        queries.append((pos, q))

    return keys, values, queries


def run_diagnostic_summary() -> dict[str, dict[str, float]]:
    """Run all 4 baselines on multi-query outlier NIAH and return averaged metrics."""
    keys, values, queries = _make_outlier_dataset()
    raw_cache = ProgressiveBitPlaneCache(keys, values, use_fwht=False)
    fwht_cache = ProgressiveBitPlaneCache(keys, values, use_fwht=True)

    configs = [
        ("Raw-2bit", raw_cache, "base2", 0.0),
        ("FWHT-2bit", fwht_cache, "base2", 0.0),
        ("HoloKV-Prog-15%", fwht_cache, "progressive", 0.15),
        ("FWHT-4bit", fwht_cache, "full4", 1.0),
    ]

    summary: dict[str, dict[str, float]] = {}
    for name, cache, mode, ratio in configs:
        l2_list: list[float] = []
        kl_list: list[float] = []
        top1_hits = 0
        top5_list: list[float] = []
        bits_list: list[float] = []

        for _, q in queries:
            full_out, full_probs = full_attention(q, keys, values)
            out, probs, _, eff_bits = cache.attend(
                q, block_size=16, refine_ratio=ratio, mode=mode
            )
            m = evaluate_against_full(out, probs, full_out, full_probs, ratio, eff_bits)
            l2_list.append(m.l2_error)
            kl_list.append(m.kl_divergence)
            top1_hits += int(m.top1_match)
            top5_list.append(m.top5_recall)
            bits_list.append(m.effective_read_bits_per_elem)

        n = len(queries)
        summary[name] = {
            "mean_l2": sum(l2_list) / n,
            "mean_kl": sum(kl_list) / n,
            "top1_acc": top1_hits / n,
            "mean_top5_recall": sum(top5_list) / n,
            "read_bits": sum(bits_list) / n,
        }
    return summary


class ProgressiveBitPlaneToyTests(unittest.TestCase):
    def test_fwht_is_orthonormal_and_self_inverse(self):
        rng = random.Random(7)
        q = _rand_vec(rng, 64)
        k = _rand_vec(rng, 64)
        q_hat = fwht(q)
        k_hat = fwht(k)

        # Inner product preserved
        dot_raw = sum(a * b for a, b in zip(q, k, strict=True))
        dot_hat = sum(a * b for a, b in zip(q_hat, k_hat, strict=True))
        self.assertAlmostEqual(dot_raw, dot_hat, places=10)

        # Self-inverse
        q_rec = fwht(q_hat)
        for a, b in zip(q, q_rec, strict=True):
            self.assertAlmostEqual(a, b, places=10)

    def test_bitplane_split_reconstructs_exact_4bit(self):
        rng = random.Random(11)
        vec = _rand_vec(rng, 32, scale=3.0)
        bp = quantize_bitplane_4bit(vec)
        refined = bp.dequant_refined_4bit()
        self.assertEqual(len(bp.q_hi), 32)
        self.assertEqual(len(bp.q_lo), 32)
        for hi, lo in zip(bp.q_hi, bp.q_lo, strict=True):
            self.assertIn(hi, (0, 1, 2, 3))
            self.assertIn(lo, (0, 1, 2, 3))
        # Refined 4-bit max error <= 0.5 * scale
        max_err = max(abs(a - b) for a, b in zip(vec, refined, strict=True))
        self.assertLessEqual(max_err, 0.5 * bp.scale + 1e-9)

    def test_multi_query_outlier_niah_progressive_beats_2bit_and_matches_4bit(self):
        summary = run_diagnostic_summary()
        raw2 = summary["Raw-2bit"]
        fwht2 = summary["FWHT-2bit"]
        prog = summary["HoloKV-Prog-15%"]
        fwht4 = summary["FWHT-4bit"]

        # Progressive preserves all 4 needles across 4 distinct decode queries
        self.assertEqual(prog["top1_acc"], 1.0)
        self.assertEqual(fwht4["top1_acc"], 1.0)

        # Progressive drastically cuts L2 output error & KL compared to Raw-2bit and FWHT-2bit
        self.assertLess(prog["mean_l2"], raw2["mean_l2"] * 0.25)
        self.assertLess(prog["mean_l2"], fwht2["mean_l2"] * 0.5)
        self.assertLess(prog["mean_kl"], fwht2["mean_kl"] * 0.5)

        # Effective read bandwidth is much lower than full 4-bit
        self.assertLess(prog["read_bits"], fwht4["read_bits"] - 1.2)

    def test_multi_evidence_dual_needle_query(self):
        keys, values, queries = _make_outlier_dataset(seed=99)
        # Build a single query that attends simultaneously to needle 0 and needle 2
        q_dual = [a + b for a, b in zip(queries[0][1], queries[2][1], strict=True)]
        full_out, full_probs = full_attention(q_dual, keys, values)

        fwht_cache = ProgressiveBitPlaneCache(keys, values, use_fwht=True)
        out2, probs2, _, bits2 = fwht_cache.attend(q_dual, block_size=16, mode="base2")
        out_p, probs_p, _, bits_p = fwht_cache.attend(
            q_dual, block_size=16, refine_ratio=0.15, mode="progressive"
        )
        m2 = evaluate_against_full(out2, probs2, full_out, full_probs, 0.0, bits2)
        mp = evaluate_against_full(out_p, probs_p, full_out, full_probs, 0.15, bits_p)

        # Both needle positions must be in top-2 of progressive attention
        top2 = set(sorted(range(len(probs_p)), key=probs_p.__getitem__, reverse=True)[:2])
        self.assertEqual(top2, {queries[0][0], queries[2][0]})
        self.assertLess(mp.l2_error, m2.l2_error * 0.5)
        self.assertLess(mp.kl_divergence, m2.kl_divergence * 0.5)

    def test_changed_sign_flipped_query_has_no_anchor_drift(self):
        rng = random.Random(123)
        seq_len, head_dim = 64, 32
        keys = [_rand_vec(rng, head_dim, scale=1.0) for _ in range(seq_len)]
        values = [_rand_vec(rng, head_dim, scale=1.0) for _ in range(seq_len)]
        q_pos = _normalize(_rand_vec(rng, head_dim), target_norm=math.sqrt(head_dim))
        q_neg = [-x for x in q_pos]
        # Plant opposite-sign keys matching q_pos and q_neg (cancellation & sign-flip stress)
        keys[5] = [x * 1.2 for x in q_pos]
        values[5] = [5.0] + [0.0] * (head_dim - 1)
        keys[41] = [x * 1.2 for x in q_neg]
        values[41] = [-5.0] + [0.0] * (head_dim - 1)

        fwht_cache = ProgressiveBitPlaneCache(keys, values, use_fwht=True)
        for q in (q_pos, q_neg):
            full_out, full_probs = full_attention(q, keys, values)
            out_p, probs_p, _, bits_p = fwht_cache.attend(
                q, block_size=8, refine_ratio=0.15, mode="progressive"
            )
            mp = evaluate_against_full(out_p, probs_p, full_out, full_probs, 0.15, bits_p)
            self.assertTrue(mp.top1_match)
            self.assertLess(mp.l2_error, 0.25)


if __name__ == "__main__":
    summary = run_diagnostic_summary()
    print("=== Multi-Query Outlier NIAH Toy Diagnostic (L=256, d=64, 4 queries) ===")
    print(f"{'Method':<18} {'L2 Err':>10} {'KL Div':>10} {'Top1':>8} {'Top5Rec':>9} {'ReadBits':>10}")
    for name, m in summary.items():
        print(
            f"{name:<18} {m['mean_l2']:>10.4f} {m['mean_kl']:>10.4f} "
            f"{m['top1_acc']:>8.2%} {m['mean_top5_recall']:>9.2%} {m['read_bits']:>10.2f}"
        )
    print()
    unittest.main()
