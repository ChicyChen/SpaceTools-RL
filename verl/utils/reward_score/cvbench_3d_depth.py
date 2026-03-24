from __future__ import annotations
"""Reward function for CV-Bench 3D Depth subset.

Ground truth is expected to be the capital letter of the correct choice (e.g. "A" or "B").
We allow flexible parsing of model outputs:
- The bare letter "A" / "B" (case-insensitive)
- Letter wrapped in parentheses like "(A)"
- Phrases such as "A is closer" / "B is closer" (similar to BLINK Relative_Depth)
"""

import re
from typing import Optional

from .robos_vision import extract_solution


# Reuse phrase lists from blink_relative_depth but rename for clarity
_CHOICES = {
    "A": [
        "a is closer",
        "a closer",
        "point a is closer",
        "(a) a is closer",
        "choice a",
    ],
    "B": [
        "b is closer",
        "b closer",
        "point b is closer",
        "(b) b is closer",
        "choice b",
    ],
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


# Ordered regex patterns (most specific first)
_PATTERNS: list[re.Pattern] = [
    re.compile(r"\(\s*([A-Z])\s*\)", re.I),  # "(A)" anywhere
    re.compile(r"^\s*([A-Z])\s*$", re.I),  # bare letter on its own line
    re.compile(r"\b([A-Z])\b.*\bis\s+closer\s*$", re.I),  # "B is closer" at end
    re.compile(r"\b([A-Z])\s+is\s+closer\b", re.I),  # inline phrase
]


def _extract_letter(answer: str) -> Optional[str]:
    """Return capital letter if detected, else None."""
    ans = answer.strip()

    # Only look at the last two lines – avoids chain-of-thought noise
    tail = "\n".join(ans.splitlines()[-2:])

    for pat in _PATTERNS:
        m = pat.search(tail)
        if m:
            return m.group(1).upper()

    # Fallback: keyword search in full text
    ans_norm = _normalize(ans)
    for letter, phrases in _CHOICES.items():
        if any(ph in ans_norm for ph in phrases):
            return letter
    return None


def compute_score(solution_str: str, ground_truth: str):
    """Return 1.0 if answer correct else 0.0 along with auxiliary metrics."""
    # Extract concise prediction first (same helper used by vision scorer)
    pred_text = extract_solution(solution_str) or solution_str

    if pred_text is None:
        return 0.0

    pred_letter = _extract_letter(pred_text)
    gt_letter = ground_truth.strip().upper()

    acc = float(pred_letter == gt_letter) if pred_letter is not None else 0.0

    return acc
