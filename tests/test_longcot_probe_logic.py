import py_compile
import re
import unittest
from pathlib import Path

from holokv.math_eval import answers_match, extract_boxed_answer

ROOT = Path(__file__).resolve().parents[1]

# Mirror the regex from reasoning_progressive_cache.py for torch-free verification
BACKTRACK_PATTERN = re.compile(
    r"\b(wait|actually|alternatively|however|hold on|hmm|let me check|"
    r"double[- ]check|verify|recheck|mistake|wrong|oops|re-evaluate|therefore)\b",
    re.IGNORECASE,
)


class LongCoTProbeLogicTests(unittest.TestCase):
    def test_extract_nested_boxed_fraction(self):
        text = "Let's check... Actually \\boxed{1/7} is wrong. Therefore the answer is \\boxed{\\frac{1}{8}}."
        self.assertEqual(extract_boxed_answer(text), "\\frac{1}{8}")
        ok, pred, gold = answers_match(text, "0.125")
        self.assertTrue(ok)
        self.assertEqual(pred, "\\frac{1}{8}")
        self.assertEqual(gold, "0.125")

    def test_extract_integer_and_negative_fraction(self):
        ok1, _, _ = answers_match("Final result: \\boxed{ 686 }.", "686")
        self.assertTrue(ok1)
        ok2, _, _ = answers_match("So \\boxed{-\\dfrac{2}{4}}", "-\\frac{1}{2}")
        self.assertTrue(ok2)
        ok3, _, _ = answers_match("So \\boxed{42}", "43")
        self.assertFalse(ok3)

    def test_backtracking_detector(self):
        self.assertTrue(bool(BACKTRACK_PATTERN.search("Wait, let me double-check step 2.")))
        self.assertTrue(bool(BACKTRACK_PATTERN.search("Actually, that sign should be negative.")))
        self.assertFalse(bool(BACKTRACK_PATTERN.search("Next we multiply 12 by 5 to get 60.")))

    def test_gpu_scripts_compile_cleanly(self):
        for rel in (
            "holokv/reasoning_progressive_cache.py",
            "holokv/triton_bitplane_kernel.py",
            "scripts/eval_kv_ppl.py",
            "scripts/run_paper_main_eval.py",
            "scripts/bench_triton_speed_vram.py",
            "scripts/bench_e2e_7b_vram_tps.py",
        ):
            py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
