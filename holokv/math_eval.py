"""Dependency-free MATH-500 / Long-CoT answer extraction and equivalence checking."""

from __future__ import annotations

import re
from fractions import Fraction


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last \\boxed{...} expression, properly handling nested braces."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    idx = start
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return text[start : idx - 1].strip()


def _extract_fallback_answer(text: str) -> str | None:
    """Fallback extraction when a model states a final answer without \\boxed{}."""
    # Prefer final inline math \(...\) or $...$ in the last 3 lines if present
    tail = "\n".join(text.strip().splitlines()[-4:])
    m_final = re.findall(
        r"(?:final answer is|the answer is|answer is|answer:)\s*([^\n]+)",
        tail,
        re.IGNORECASE,
    )
    candidate = m_final[-1].strip() if m_final else ""
    if not candidate:
        return None
    # Strip markdown bold/italic wrappers
    candidate = candidate.replace("**", "").strip().rstrip(".")
    # If there is an inline LaTeX expression \(...\) or $...$, prefer it
    latex_inline = re.findall(r"\\\((.+?)\\\)|\$(.+?)\$", candidate)
    if latex_inline:
        last = latex_inline[-1]
        return (last[0] or last[1]).strip()
    # If the phrase says "... is 42 inches", extract the value after the last "is" or "="
    m_eq = re.findall(r"(?:\bis\b|=)\s*([-+]?\d+(?:\.\d+)?(?:/\d+)?|\\frac\{[^}]+\}\{[^}]+\})", candidate, re.IGNORECASE)
    if m_eq:
        return m_eq[-1].strip()
    return candidate


def normalize_math_answer(ans: str | None) -> str:
    """Normalize LaTeX math strings for reliable Pass@1 comparison."""
    if ans is None:
        return ""
    s = ans.strip()
    # Strip markdown & math delimiters
    s = s.replace("**", "").replace("$", "")
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\[", "").replace("\\]", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\ ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Normalize degree symbols
    s = re.sub(r"\^\{\\circ\}|\^\\circ|°", "", s)
    # Strip common trailing units (e.g., "42 inches", "3\sqrt{13} units")
    s = re.sub(
        r"\s*(?:units?|inches?|in\.?|cm|mm|m|meters?|feet|ft|degrees?|deg)\s*\.?$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _try_parse_number(s: str) -> Fraction | None:
    """Try parsing integers, decimals, or \\frac{a}{b} into an exact Fraction."""
    frac_match = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if frac_match:
        sign = -1 if frac_match.group(1) == "-" else 1
        num = int(frac_match.group(2))
        den = int(frac_match.group(3))
        if den != 0:
            return Fraction(sign * num, den)
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def answers_match(predicted_text: str, gold_answer: str) -> tuple[bool, str, str]:
    """Return (is_correct, normalized_pred, normalized_gold)."""
    raw_pred = extract_boxed_answer(predicted_text)
    if raw_pred is None:
        raw_pred = _extract_fallback_answer(predicted_text)
    norm_pred = normalize_math_answer(raw_pred)
    norm_gold = normalize_math_answer(gold_answer)
    if not norm_pred or not norm_gold:
        return False, norm_pred, norm_gold
    if norm_pred == norm_gold:
        return True, norm_pred, norm_gold
    p_num = _try_parse_number(norm_pred)
    g_num = _try_parse_number(norm_gold)
    if p_num is not None and g_num is not None:
        return p_num == g_num, norm_pred, norm_gold
    return False, norm_pred, norm_gold


FALLBACK_MATH_PROBLEMS: list[dict[str, str]] = [
    {
        "id": "fallback_0",
        "problem": "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
        "answer": "80",
    },
    {
        "id": "fallback_1",
        "problem": "How many positive integers less than 1000 are divisible by neither 5 nor 7?",
        "answer": "686",
    },
    {
        "id": "fallback_2",
        "problem": "What is the remainder when 3^2025 is divided by 13?",
        "answer": "1",
    },
    {
        "id": "fallback_3",
        "problem": "A fair six-sided die is rolled three times. What is the probability that the sum of the three rolls is 10? Express your answer as a common fraction.",
        "answer": "\\frac{1}{8}",
    },
    {
        "id": "fallback_4",
        "problem": "Find the number of ordered pairs of positive integers (a, b) such that 1/a + 1/b = 1/12.",
        "answer": "15",
    },
]
