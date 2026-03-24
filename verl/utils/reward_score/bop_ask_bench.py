from __future__ import annotations

"""Reward functions for BOP-ASK Bench.

Currently implemented:
• spatial_reasoning — answer should be yes/no (case-insensitive). We reuse the
  yes/no extraction helpers from `robos_all` to tolerate free-form answers and
  chain-of-thought.

Other question types will raise NotImplementedError until added.
"""

import math
import re

from .robos_vision import compute_yesno_score
from .robos_vision import _calculate_iou, extract_solution

# Match numbers like 0.5 or 1 (no scientific notation for simplicity)
# We disallow multiple dots to avoid cases such as "0.59.5" which would
# otherwise be captured by the previous pattern and later fail during
# float conversion.
#
# Capturing groups:
#   1) the x-coordinate
#   2) the y-coordinate
# e.g. "(0.35, 0.42)" → groups: "0.35", "0.42"
_PT_RE = re.compile(r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)")

# Match coordinates inside square brackets, e.g. [0.45, 0.67]
_PT_SQ_RE = re.compile(r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]")


# ----------------------------------------------------------------------------
# Generic coordinate extraction for pose / trajectory style questions
# ----------------------------------------------------------------------------

def _extract_points(text: str):
    """Return list of ``(x, y)`` floats extracted from *text*.

    The helper is intentionally tolerant to various formatting variations that
    we have observed in model outputs:

    * Parenthesised tuples: ``(0.34, 0.45)``  ⇐ canonical form
    * Square brackets: ``[0.34, 0.45]``       ⇐ some models use list syntax

    Both forms are accepted and **preserve the original order** they appear in
    *text*. This is achieved by scanning the string sequentially and picking
    whichever pattern (parenthesis or square bracket) matches next.
    """

    pts = []
    pos = 0  # current search position
    while True:
        m_paren = _PT_RE.search(text, pos)
        m_sq = _PT_SQ_RE.search(text, pos)

        # Choose the earliest upcoming match (if any)
        if m_paren and (not m_sq or m_paren.start() < m_sq.start()):
            m = m_paren
        elif m_sq:
            m = m_sq
        else:
            break  # no more matches

        try:
            pts.append((float(m.group(1)), float(m.group(2))))
        except ValueError:
            # Skip malformed numbers but continue parsing.
            pass

        pos = m.end()  # advance search window

    return pts


_GRASP_LABELS = [
    "Grasp center",
    "Left finger base",
    "Right finger base",
    "Left finger tip",
    "Right finger tip",
]


def _extract_grasp_points(text: str):
    """Parse grasp annotations from *text*.

    Expected canonical format (case-insensitive labels allowed)::

        Grasp center: [xc, yc], Left finger base: [xlb, ylb], Right finger base: [xrb, yrb],
        Left finger tip: [xlt, ylt], Right finger tip: [xrt, yrt]

    Returns
    -------
    list[tuple[float, float]]
        Five points **in fixed order matching _GRASP_LABELS**. Any missing or malformed
        entry is skipped; the caller should check the length.
    """

    pts = []
    for label in _GRASP_LABELS:
        # Build a pattern like r"Grasp center\s*:\s*\[x, y]"
        pattern = rf"{re.escape(label)}\s*:\s*{_PT_SQ_RE.pattern}"
        m = re.search(pattern, text, flags=re.I)
        if not m:
            # If that specific label not found, try to find next square‐bracket point
            # as a fallback to be more tolerant of formatting variations.
            # This still preserves order by sequential search.
            m_pt = _PT_SQ_RE.search(text)
            if m_pt:
                try:
                    pts.append((float(m_pt.group(1)), float(m_pt.group(2))))
                    # remove that occurrence to avoid double counting
                    text = text[m_pt.end():]
                except ValueError:
                    continue
            else:
                continue
        else:
            try:
                pts.append((float(m.group(1)), float(m.group(2))))
            except ValueError:
                continue
    return pts


def _chamfer_score(pred_pts, gt_pts, threshold: float = 0.15) -> float:
    """Symmetric Chamfer distance converted to a [0, 1] score.

    For each predicted point, find the nearest GT point (and vice-versa).
    Average all nearest-neighbour distances.  Convert to a score via
    ``max(0, 1 - chamfer / threshold)`` so that a Chamfer distance of 0
    maps to score 1.0 and distances >= *threshold* map to 0.0.
    """
    def _nn_dist(src, tgt):
        total = 0.0
        for sx, sy in src:
            best = min(math.hypot(sx - tx, sy - ty) for tx, ty in tgt)
            total += best
        return total / len(src)

    d_pred_to_gt = _nn_dist(pred_pts, gt_pts)
    d_gt_to_pred = _nn_dist(gt_pts, pred_pts)
    chamfer = (d_pred_to_gt + d_gt_to_pred) / 2.0
    return max(0.0, 1.0 - chamfer / threshold)


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def compute_score(solution_str: str, ground_truth: str, *, question_type: str, collapse_penalty: bool = False) -> float:
    """Compute score for a single BOP-ASK sample.

    Args:
        solution_str: model answer text.
        ground_truth: expected answer (usually stored in parquet as str).
        question_type: pose / trajectory / grasp / spatial_reasoning / object_rearrangement
    """
    if question_type == "spatial_reasoning":
        acc = compute_yesno_score(solution_str, ground_truth)
        base_score = float(acc)
        penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
        total = base_score - penalty
        return {
            "score": total,
            "acc": float(acc),
            "fmt": 0.0,
        }

    if question_type == "pose":
        # Extract predicted answer inside <answer> tags if present
        pred_text = extract_solution(solution_str) or solution_str

        gt_pts = _extract_points(ground_truth)
        pred_pts = _extract_points(pred_text)

        if len(gt_pts) != 8 or len(pred_pts) != 8:
            penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
            return {
                "score": 0.0 - penalty,
                "acc": 0.0,
                "fmt": 0.0,
            }

        # Compute IoU on point sets directly (function will take convex hull)
        iou = _calculate_iou(gt_pts, pred_pts)
        penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
        total = float(iou) - penalty
        return {
            "score": total,
            "acc": float(iou),
            "fmt": 0.0,
        }

    # ------------------------------------------------------------------
    # Grasp question type (five keyed points)
    # ------------------------------------------------------------------
    if question_type == "grasp":
        pred_text = extract_solution(solution_str) or solution_str

        gt_pts = _extract_grasp_points(ground_truth)
        pred_pts = _extract_grasp_points(pred_text)

        # print(f"gt_pts: {gt_pts}")
        # print(f"pred_pts: {pred_pts}")

        # Require exactly five points extracted
        wost_case_score = 10.0
        if len(pred_pts) != 5:
            return {
                "score": wost_case_score,
                "acc": wost_case_score,
                "fmt": 0.0,
            }

        # ------------------------------------------------------------------
        # Normalised Coordinate Error (NCE)
        # ------------------------------------------------------------------

        # Compute gripper width d = distance between left/right finger bases (pts[1], pts[2])
        try:
            d = math.hypot(gt_pts[1][0] - gt_pts[2][0], gt_pts[1][1] - gt_pts[2][1])
        except IndexError:
            d = 0.0

        def _score_nce(pred_pts, gt_pts, d):
            if d == 0.0:
                # Invalid ground truth; cannot compute NCE — treat as zero score.
                nce = wost_case_score  # worst case
            else:
                errs = [
                    math.hypot(px - gx, py - gy)
                    for (px, py), (gx, gy) in zip(pred_pts, gt_pts)
                ]
                mean_err = sum(errs) / len(errs)
                nce = mean_err / d
            return nce

        pred_pts_flip = [pred_pts[0], pred_pts[3], pred_pts[4], pred_pts[1], pred_pts[2]]
        nce = _score_nce(pred_pts, gt_pts, d)
        nce_flip = _score_nce(pred_pts_flip, gt_pts, d)

        nce = min(nce, nce_flip)
        nce = min(nce, 10.0) # cap it at 10. Sometimes if model decides to return integers, this number can be huge.

        return {
            "score": nce,
            "acc": nce,
            "fmt": 0.0,
        }

    # Placeholder for robot grasp question type
    if question_type == "robot_grasp":
        return {
            "score": 1.0,
            "acc": 1.0,
            "fmt": 0.0,
        }

    # ------------------------------------------------------------------
    # Trajectory question type (ordered path of waypoints)
    # ------------------------------------------------------------------
    if question_type == "trajectory":
        pred_text = extract_solution(solution_str) or solution_str

        gt_pts = _extract_points(ground_truth)
        pred_pts = _extract_points(pred_text)

        if not gt_pts or not pred_pts:
            penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
            return {"score": 0.0 - penalty, "acc": 0.0, "fmt": 0.0}

        # Use Chamfer distance (avg of nearest-neighbour distances in both
        # directions) to score how close the predicted path is to the GT path.
        # This handles different numbers of waypoints gracefully.
        score = _chamfer_score(pred_pts, gt_pts)
        penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
        total = score - penalty
        return {"score": total, "acc": score, "fmt": 0.0}

    # ------------------------------------------------------------------
    # Object rearrangement question type (unordered set of marker points)
    # ------------------------------------------------------------------
    if question_type == "object_rearrangement":
        pred_text = extract_solution(solution_str) or solution_str

        gt_pts = _extract_points(ground_truth)
        pred_pts = _extract_points(pred_text)

        if not gt_pts or not pred_pts:
            penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
            return {"score": 0.0 - penalty, "acc": 0.0, "fmt": 0.0}

        score = _chamfer_score(pred_pts, gt_pts)
        penalty = 0.3 if collapse_penalty and re.search(r"(?:\n\s*){5,}", solution_str) else 0.0
        total = score - penalty
        return {"score": total, "acc": score, "fmt": 0.0}

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    raise NotImplementedError(f"Reward for BOP-ASK {question_type} not implemented yet.")
