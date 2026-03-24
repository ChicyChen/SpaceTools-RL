from __future__ import annotations
"""Reward scorer for SpatialBench positional multiple-choice task.

Ground-truth answer is stored as single capital letter ("A"/"B"/"C"/"D").
We parse model output for the first occurrence of A–D (case-insensitive), allowing
variations like "(A)", "Choice A", or "A is correct".
"""

import re
from typing import Optional

from .robos_vision import extract_solution

_CHOICES = {
    "A": ["choice a", "answer a", "(a)", "option a"],
    "B": ["choice b", "answer b", "(b)", "option b"],
    "C": ["choice c", "answer c", "(c)", "option c"],
    "D": ["choice d", "answer d", "(d)", "option d"],
}


_PATTERNS: list[re.Pattern] = [
    re.compile(r"\(\s*([A-Z])\s*\)", re.I),  # "(A)" anywhere
    re.compile(r"^\s*([ABCD])\s*$", re.I),  # single letter line
    re.compile(r"\b([ABCD])\b.*\b(correct|is)\b", re.I),
]


def _normalize(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def _extract_letter(ans: str) -> Optional[str]:
    ans_clean = ans.strip()
    tail = "\n".join(ans_clean.splitlines()[-2:])
    for pat in _PATTERNS:
        m = pat.search(tail)
        if m:
            return m.group(1).upper()
    norm = _normalize(ans_clean)
    for letter, phrases in _CHOICES.items():
        if any(ph in norm for ph in phrases):
            return letter
    return None


def compute_score(solution_str: str, ground_truth: str):
    """Return dict score/acc/fmt (binary 1/0)."""
    pred_text = extract_solution(solution_str) or solution_str

    if pred_text is None:
        return 0.0

    pred_letter = _extract_letter(pred_text)
    gt_letter = ground_truth.strip().upper()

    acc = float(pred_letter == gt_letter) if pred_letter is not None else 0.0

    return acc