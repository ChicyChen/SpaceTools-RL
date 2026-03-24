from __future__ import annotations
"""Reward function for CV-Bench 2D Relation subset.

Ground truth is a choice letter ("A", "B", …) indicating the correct spatial relation.
We parse model answers flexibly (letter, letter in parentheses, or phrases like
"A is correct").
"""

import re
from typing import Optional

from .robos_vision import extract_solution

_CHOICES = {
    "A": [
        "choice a",
        "(a) a",
        "answer a",
    ],
    "B": [
        "choice b",
        "(b) b",
        "answer b",
    ],
}


# Regex patterns to detect letter quickly
_PATTERNS: list[re.Pattern] = [
    re.compile(r"\(\s*([A-Z])\s*\)", re.I),  # "(A)" anywhere
    re.compile(r"^\s*([A-Z])\s*$", re.I),  # single letter line
    re.compile(r"\b([A-Z])\b.*\b(correct|relation)\b", re.I),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())



def _extract_letter(answer: str) -> Optional[str]:
    """Extract letter from answer using regex and keyword heuristics."""
    ans = ans = answer.strip()

    tail = "\n".join(ans.splitlines()[-2:])
    for pat in _PATTERNS:
        m = pat.search(tail)
        if m:
            return m.group(1).upper()
    ans_norm = _normalize(ans)
    for letter, phrases in _CHOICES.items():
        if any(ph in ans_norm for ph in phrases):
            return letter
    return None


def compute_score(solution_str: str, ground_truth: str):
    """Return dict with fields score/acc/fmt (binary accuracy)."""
    pred_text = extract_solution(solution_str) or solution_str

    if pred_text is None:
        return 0.0

    pred_letter = _extract_letter(pred_text)
    gt_letter = ground_truth.strip().upper()

    acc = float(pred_letter == gt_letter) if pred_letter is not None else 0.0

    return acc
