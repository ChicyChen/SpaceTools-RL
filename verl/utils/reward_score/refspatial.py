from __future__ import annotations

"""Reward functions for RefSpatial/LLaVA-Vision dataset.

Ground-truth values come in two formats:
1. A/B label (single character) – used by *depth* and *spatial* subsets.
   The score is 1.0 when the prediction’s final A/B tag matches the ground
   truth (case-insensitive), otherwise 0.0.  No Yes/No semantics are assumed.
2. Coordinate list string like "[(0.123, 0.456)]" – used by *vacant* and
   *object* subsets.  These are evaluated with negative distance to ground truth point.
"""

from typing import Tuple, List
import re
import warnings

from .robos_vision import (
    _parse_points,
    _compute_negative_distance_to_centroid,
)
from .robos_vision import extract_solution

__all__ = [
    "compute_score",
]

_AB_REGEX = re.compile(r"\b([AaBb])\b")


def _extract_ab(ans: str) -> Tuple[bool, str]:
    """Return (found, letter) where *letter* is "A" or "B"."""
    m = _AB_REGEX.search(ans)
    if m:
        return True, m.group(1).upper()

    return False, ""


def _compute_point_score(pred: str, gt: str) -> float:
    """Return score in [0,1] based on normalized distance of first predicted point.

    The formula mirrors robospatial point evaluation (negative distance to
    centroid). For single-gt‐point tasks this reduces to distance to that point.
    """
    gt_pts = _parse_points(gt)
    pred_pts = _parse_points(pred)
    if not gt_pts or not pred_pts:
        return 0.0

    return _compute_negative_distance_to_centroid(pred_pts, gt_pts)


def compute_score(predict_str: str, ground_truth: str, qa_type: str | None = None):  # noqa: D401 – simple
    """Compute reward for a RefSpatial sample.

    The function auto-detects the task type based on the ground-truth format.
    """
    gt_trim = ground_truth.strip()

    # Extract concise prediction first (same helper used by vision scorer)
    pred_text = extract_solution(predict_str) or predict_str

    if pred_text is None:
        return {
        "score": 0.0,
        "acc": 0.0,
        "fmt": 0.0,
        }

    # Determine task kind from qa_type if given or from ground_truth format
    kind = qa_type
    if kind is None:
        if ground_truth.strip().upper() in {"A", "B"}:
            kind = "depth"  # treat as AB-type
        else:
            kind = "vacant"  # coordinate style

    # ---- Case 1: A/B label -------------------------------------------------
    if kind in {"depth", "spatial"}:
        found, pred_letter = _extract_ab(pred_text)
        if not found:
            return {
            "score": 0.0,
            "acc": 0.0,
            "fmt": 0.0,
            }
        acc = 1.0 if pred_letter == gt_trim.upper() else 0.0
        return {
            "score": acc,
            "acc": acc,
            "fmt": 0.0,
        }

    # ---- Case 2: coordinate list ------------------------------------------
    if kind in {"vacant", "object"}:
        acc = _compute_point_score(pred_text, ground_truth)
        return {
            "score": acc,
            "acc": acc,
            "fmt": 0.0,
        }

    warnings.warn(
        f"[RefSpatial reward] Unhandled ground-truth format: {ground_truth!r}. Returning 0.0."
    )
    return 0.0
