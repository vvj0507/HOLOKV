"""Answer extraction and exact-match scoring for the Phase 0 NIAH probe."""

from __future__ import annotations

import re
from collections.abc import Sequence


_CODE_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{3,}[-_]?\d{3,}(?![A-Za-z0-9])")


def extract_code_tokens(text: str) -> list[str]:
    """Extract complete code-like tokens without accepting partial substrings."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CODE_TOKEN.finditer(text):
        token = match.group(0).upper()
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def score_needle_answer(text: str, expected_codes: Sequence[str]) -> dict[str, object]:
    expected = [code.upper() for code in expected_codes]
    predicted = extract_code_tokens(text)
    expected_answer = " ".join(expected)
    normalized_text = " ".join(text.strip().upper().split())
    all_codes_found = all(code in predicted for code in expected)
    retrieval_match = len(predicted) == len(expected) and set(predicted) == set(expected)

    positions = [predicted.index(code) for code in expected if code in predicted]
    ordered_match = len(positions) == len(expected) and positions == sorted(positions)
    code_sequence_match = predicted == expected
    strict_format_match = normalized_text == expected_answer

    return {
        "expected_answer": expected_answer,
        "predicted_codes": predicted,
        "all_codes_found": all_codes_found,
        "retrieval_match": retrieval_match,
        "ordered_match": ordered_match,
        "code_sequence_match": code_sequence_match,
        "strict_format_match": strict_format_match,
        "exact_match": code_sequence_match and strict_format_match,
    }
