from __future__ import annotations
"""Generic multiple-choice reward for FlagEval ERQA tasks.

Ground-truth is a single capital letter (A/B/C/D).
We parse model output and return binary accuracy.
"""
import re
from typing import Optional

from .robos_vision import extract_solution

_LETTERS = ["A", "B", "C", "D", "E"]
_CHOICES = {L: [f"choice {L.lower()}", f"answer {L.lower()}", f"({L.lower()})", f"option {L.lower()}"] for L in _LETTERS}

_PATTERNS: list[re.Pattern] = [
    re.compile(r"\(\s*([A-Z])\s*\)", re.I),  # "(A)" anywhere
    re.compile(r"^\s*([A-E])\s*$", re.I),
    re.compile(r"\b([A-E])\b.*\b(correct|is)\b", re.I),
]


def _normalize(ans: str) -> str:
    return re.sub(r"\s+", " ", ans.strip().lower())


def _extract_letter(text: str) -> Optional[str]:
    tail = "\n".join(text.strip().splitlines()[-2:])
    for pat in _PATTERNS:
        m = pat.search(tail)
        if m:
            return m.group(1).upper()
    norm = _normalize(text)
    for L, phrases in _CHOICES.items():
        if any(p in norm for p in phrases):
            return L
    return None


def compute_score(solution_str: str, ground_truth: str):
    pred_text = extract_solution(solution_str) or solution_str
    if pred_text is None:
        return 0.0

    pred = _extract_letter(pred_text)
    gt = ground_truth.strip().upper()
    acc = 1.0 if pred == gt else 0.0
    return {"score": acc, "acc": acc, "fmt": 0.0}
