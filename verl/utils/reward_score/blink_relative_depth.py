from __future__ import annotations

"""Reward function for BLINK Relative_Depth subset.

Ground truth is the letter "A" or "B" indicating which point is closer.
Model answer is expected to be a free-form string that contains either
letter A/B (case-insensitive) or the full choice text. We parse the
predicted answer and return 1.0 if it matches, else 0.0.
"""

import re
from typing import Optional

from .robos_vision import extract_solution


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


# Ordered list of regex patterns (most specific first)
_PATTERNS: list[re.Pattern] = [
    re.compile(r"\(\s*([AB])\s*\)\s*$", re.I),               # "(B)" at tail
    re.compile(r"^\s*([AB])\s*$", re.I),                         # bare letter on its own line
    re.compile(r"\b([AB])\b.*\bis\s+closer\s*$", re.I),       # "B is closer"
    re.compile(r"\b([AB])\s+is\s+closer\b", re.I),             # inline phrase
]


def _extract_letter(answer: str) -> Optional[str]:
    """Return 'A'/'B' if detected, else None."""
    # Remove common end markers
    ans = (
        answer.replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .strip()
    )

    # Consider only the last two lines – avoids chain-of-thought noise
    tail = "\n".join(ans.splitlines()[-2:])

    for pat in _PATTERNS:
        m = pat.search(tail)
        if m:
            return m.group(1).upper()

    # Fallback: simple keyword match in full text
    ans_norm = re.sub(r"\s+", " ", ans.lower())
    for letter, phrases in _CHOICES.items():
        if any(ph in ans_norm for ph in phrases):
            return letter
    return None


def compute_score(solution_str: str, ground_truth: str) -> float:
    """Return 1.0 if answer correct else 0.0."""

    # Extract concise prediction first (same helper used by vision scorer)
    pred_text = extract_solution(solution_str) or solution_str

    if pred_text is None:
        return 0.0

    pred_letter = _extract_letter(pred_text)
    gt_letter = ground_truth.strip().upper()
    if pred_letter is None:
        return 0.0
    return 1.0 if pred_letter == gt_letter else 0.0
