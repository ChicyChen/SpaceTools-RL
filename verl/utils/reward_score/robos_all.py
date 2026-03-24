"""Combined reward scoring for RoboSpatial tasks, supporting both Yes/No
questions and point‐picking questions (list of normalised (x, y) tuples).

For Yes/No questions we reuse the logic from `robos.py`.
For point‐picking questions we grant the full reward if **every** predicted
point lies within (or on the boundary of) the convex hull of the ground‐truth
points; otherwise the reward is 0.0.

For bounding box detection questions ("Find all instances of..."), we use IoU evaluation.
"""

from __future__ import annotations

import re
import math
import warnings
from typing import List, Sequence, Tuple

# Import shared utilities from robos_vision
from .robos_vision import (
    _compute_negative_distance_to_centroid,
    _compute_signed_distance_to_hull,
    _compute_area_change,
    _parse_bounding_boxes,
    _parse_minmax_bounding_boxes,
    _calculate_iou,
    _normalize_bbox_to_rectangle,
    _parse_chw_bounding_boxes,
    _compute_bbox_mse,
    _compute_bbox_mse_chw,
)

# Helper: rectangle from arbitrary 4-point list (local)
def _rect_from_points(points):
    x_min, y_min, x_max, y_max = _normalize_bbox_to_rectangle(points)
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]

# ---------------------------------------------------------------------------
# Yes/No helpers (copied from robos.py)
# ---------------------------------------------------------------------------
_YES_SET = {"yes", "y", "true", "1", "a"}
_NO_SET = {"no", "n", "false", "0", "b"}

# Class-imbalance weighting — kept for compatibility but currently inactive.
_W_NO = 0.0   # Penalty when GT == "yes"  but prediction == "no"
_W_YES = 0.0  # Penalty when GT == "no"   but prediction == "yes"


# --- Task type detection ---------------------------------------------------

def _detect_task_type(question: str) -> str:
    """Detect the task type from the question text.
    
    Returns:
        'bounding_box': For "Find all instances of..." questions
        'point': For "Pinpoint one point..." questions  
        'yesno': For yes/no questions
        'unknown': For unrecognized question types
    """
    question_lower = question.lower().strip()
    
    if "find all instances of" in question_lower:
        return "bounding_box"
    elif "pinpoint one point" in question_lower or "pinpoint several points" in question_lower:
        return "point"
    else:
        return "yesno"
    # elif any(word in question_lower for word in ["yes", "no", "true", "false"]):
    #     return "yesno"
    # else:
    #     return "unknown"


# --- Normalisation ---------------------------------------------------------

def _normalize(ans: str) -> str:
    """Lower-case, strip punctuation & whitespace (e.g. 'Yes.' → 'yes')."""
    ans = ans.strip().lower()
    ans = re.sub(r"[\s\.]*$", "", ans)  # remove trailing whitespace / dot
    return ans


def _to_bool(ans: str) -> Tuple[bool, bool]:
    """Return (is_valid, value) where *value* is True for yes, False for no."""
    norm = _normalize(ans)
    if norm in _YES_SET:
        return True, True
    if norm in _NO_SET:
        return True, False
    return False, False


# --- Yes/No extraction from free-form text ---------------------------------

_YES_NO_PATTERN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def _extract_yes_no(ans: str, *, search_from_end: bool = False) -> Tuple[bool, bool]:
    """Locate an explicit *yes* or *no* token inside *ans*."""

    is_valid, value = _to_bool(ans)
    if is_valid:
        return True, value

    if search_from_end:
        matches = list(_YES_NO_PATTERN.finditer(ans))
        if matches:
            found = matches[-1].group(1).lower()
            return True, found == "yes"
    else:
        match = _YES_NO_PATTERN.search(ans)
        if match:
            found = match.group(1).lower()
            return True, found == "yes"
    return False, False


# ---------------------------------------------------------------------------
# Point-picking helpers
# ---------------------------------------------------------------------------
_NUMBER_PATTERN = r"[+-]?(?:\d*\.\d+|\d+\.?)"
_POINT_REGEX = re.compile(r"\(\s*(%s)\s*,\s*(%s)\s*\)" % (_NUMBER_PATTERN, _NUMBER_PATTERN))


def _parse_points(text: str) -> List[Tuple[float, float]]:
    """Extract a list of (x, y) floats from *text*.

    Returns an empty list when no points are found.
    """
    return [(float(x), float(y)) for x, y in _POINT_REGEX.findall(text)]


# --- Bounding box utilities ------------------------------------------------
# (Imported from robos_vision for consistency)


# --- Geometry utilities ----------------------------------------------------

def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """2-D cross product (OA × OB). Positive if OAB makes a counter-clockwise turn."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Return the vertices of the convex hull in counter-clockwise order.

    Uses Andrew's monotone chain algorithm (O(n log n)).
    """
    if len(points) <= 1:
        return list(points)

    # Sort by x, then y.
    pts = sorted(points)

    # Build lower hull
    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    # Build upper hull
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    # Concatenate, removing the last point of each list (it's repeated).
    return lower[:-1] + upper[:-1]


def _is_point_in_convex_polygon(point: Tuple[float, float], polygon: Sequence[Tuple[float, float]]) -> bool:
    """Return True if *point* lies inside or on the boundary of a convex *polygon*."""
    if not polygon:
        return False
    if len(polygon) == 1:
        return point == polygon[0]
    if len(polygon) == 2:
        # Check if point lies on the segment [p0, p1].
        (x0, y0), (x1, y1) = polygon
        (xp, yp) = point
        cross = (x1 - x0) * (yp - y0) - (y1 - y0) * (xp - x0)
        if abs(cross) > 1e-9:
            return False  # not colinear
        dot = (xp - x0) * (xp - x1) + (yp - y0) * (yp - y1)
        return dot <= 1e-9  # within the segment

    # Ensure consistent orientation (CCW). Compute sign of first edge.
    sign = None
    n = len(polygon)
    for i in range(n):
        o = polygon[i]
        a = polygon[(i + 1) % n]
        cp = _cross(o, a, point)
        if abs(cp) < 1e-12:
            continue  # point is on the edge, accept
        current_sign = cp > 0
        if sign is None:
            sign = current_sign
        elif sign != current_sign:
            return False
    return True




# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_yesno_score(predict_str: str, ground_truth: str) -> float:
    """Score Yes/No predictions using the original RoboSpatial logic."""
    # Attempt GSM8k-style "#### <answer>" extraction.
    final_lines = re.findall(r"####\s*([^\n\r]*)", predict_str, flags=re.IGNORECASE)
    if final_lines:
        declared_ans = final_lines[-1]
        # 1) Case: the line itself contains the full tag, e.g. '<answer>B</answer>'
        tag_match = re.search(r'<answer>\s*(.*?)\s*</answer>', declared_ans, flags=re.IGNORECASE | re.DOTALL)
        if tag_match:
            declared_ans = tag_match.group(1)
        # 2) Case: the line is just the opening tag '<answer>' (old behaviour)
        elif declared_ans.strip() == '<answer>':
            # Extract content between <answer> and </answer> tags anywhere after the #### marker
            answer_match = re.search(r'####\s*<answer>\s*(.*?)\s*</answer>', predict_str, flags=re.IGNORECASE | re.DOTALL)
            if answer_match:
                declared_ans = answer_match.group(1)
        valid_pred, pred_val = _extract_yes_no(declared_ans, search_from_end=True)
    else:
        valid_pred, pred_val = _extract_yes_no(predict_str, search_from_end=True)

    valid_gt, gt_val = _to_bool(ground_truth)
    if not valid_gt:
        return float(_normalize(predict_str) == _normalize(ground_truth))

    if not valid_pred:
        return -(_W_NO if gt_val else _W_YES)

    if pred_val == gt_val:
        return 1.0
    return -(_W_NO if gt_val else _W_YES)


def compute_points_score(predict_str: str, ground_truth: str, point_evaluation_method: str = "convex_hull", *, point_clip_one: bool=False) -> float:
    """Evaluate point predictions using the specified method.
    
    Args:
        predict_str: Model prediction string
        ground_truth: Ground truth string containing points
        point_evaluation_method: Method to use for evaluation:
            - "convex_hull": Original method - 1.0 if point is within convex hull, 0.0 otherwise
            - "negative_distance_to_centroid": Score in [0,1] based on distance to centroid (1.0 = exact match)
            - "signed_distance_to_hull": Score in [0,1] where >0.5 means inside hull, <0.5 means outside
            - "area_change": Score in [0,1] where 1.0 means no area increase (point inside hull)
    
    Returns:
        Score based on the evaluation method
    """
    gt_points = _parse_points(ground_truth)
    
    # FIXED: Extract final answer first, just like compute_yesno_score does
    final_lines = re.findall(r"####\s*([^\n\r]*)", predict_str, flags=re.IGNORECASE)
    if final_lines:
        final_answer = final_lines[-1]
        # Handle <answer> tags if present
        if final_answer.strip() == '<answer>':
            # Extract content between <answer> and </answer> tags
            answer_match = re.search(r'####\s*<answer>\s*(.*?)\s*</answer>', predict_str, flags=re.IGNORECASE | re.DOTALL)
            if answer_match:
                final_answer = answer_match.group(1)
        pred_points = _parse_points(final_answer)
    else:
        pred_points = _parse_points(predict_str)

    if not gt_points or not pred_points:
        # Cannot score if either side failed to provide points — treat as zero.
        return 0.0

    if point_clip_one:
        hull=_convex_hull(gt_points)
        p=pred_points[0]
        if _is_point_in_convex_polygon(p,hull):
            return 1.0
        # Otherwise continue with chosen method

    # Choose evaluation method
    if point_evaluation_method == "convex_hull":
        hull = _convex_hull(gt_points)
        p = pred_points[0]  # only check the first point
        if not _is_point_in_convex_polygon(p, hull):
            return 0.0
        return 1.0
    elif point_evaluation_method == "negative_distance_to_centroid":
        return _compute_negative_distance_to_centroid(pred_points, gt_points)
    elif point_evaluation_method == "signed_distance_to_hull":
        return _compute_signed_distance_to_hull(pred_points, gt_points)
    elif point_evaluation_method == "area_change":
        return _compute_area_change(pred_points, gt_points)
    else:
        raise ValueError(f"Unknown point evaluation method: {point_evaluation_method}")


def compute_bounding_box_score(
    predict_str: str,
    ground_truth: str,
    *,
    predict_minmax: bool = False,
    predict_chw: bool = False,
    mse_mode: bool = False,
    convert_rectangle: bool = False,
) -> float:
    """Score bounding boxes using IoU or normalized MSE with CHW / MinMax."""

    # ---- 1. ground-truth --------------------------------------------------
    gt_raw = _parse_bounding_boxes(ground_truth)
    gt_boxes = [_rect_from_points(b) for b in gt_raw] if convert_rectangle else gt_raw

    # ---- 2. extract answer string ---------------------------------------
    m = re.search(r"####\s*<answer>\s*(.*?)\s*</answer>", predict_str, flags=re.I | re.S)
    if m:
        answer_str = m.group(1)
    else:
        lines = re.findall(r"####\s*([^\n\r]*)", predict_str, flags=re.I)
        answer_str = lines[-1] if lines else predict_str

    # ---- 3. parse prediction -------------------------------------------
    if predict_chw:
        pred_raw = _parse_chw_bounding_boxes(answer_str)
    elif predict_minmax:
        pred_raw = _parse_minmax_bounding_boxes(answer_str)
    else:
        pred_raw = _parse_bounding_boxes(answer_str)

    if not pred_raw or not gt_boxes:
        return 0.0

    # ---- 4. MSE mode -----------------------------------------------------
    if mse_mode:
        if predict_chw:
            pred_chw = [
                [
                    (b[0][0] + (b[1][0]-b[0][0])/2),
                    (b[0][1] + (b[2][1]-b[0][1])/2),
                    (b[2][1]-b[0][1]),
                    (b[1][0]-b[0][0])
                ] for b in pred_raw
            ]
            return _compute_bbox_mse_chw(pred_chw, gt_boxes)

        if predict_minmax:
            pred_mm = [
                [b[0][0], b[2][0], b[0][1], b[2][1]] if isinstance(b[0], tuple) else b[:4]
                for b in pred_raw
            ]
            return _compute_bbox_mse(pred_mm, gt_boxes)

        raise ValueError("mse_mode=True requires predict_minmax or predict_chw")

    # ---- 5. IoU path -----------------------------------------------------
    pred_boxes = (
        pred_raw if (predict_chw or predict_minmax or not convert_rectangle)
        else [_rect_from_points(b) for b in pred_raw]
    )

    total = 0.0
    for pb in pred_boxes:
        best = max(_calculate_iou(pb, gt) for gt in gt_boxes)
        total += best

    return total / len(pred_boxes)


def compute_score(predict_str: str, ground_truth: str, *, format_score: float = 0.0, question: str = "", point_evaluation_method: str = "convex_hull", PredictMinMax: bool = False, PredictCHW: bool=False, bbox_evaluation_mse: bool=False, bbox_convert_rectangle: bool=False, point_clip_one: bool=False) -> float:
    """Auto-detect task type from question and compute reward using appropriate method.
    
    Args:
        predict_str: Model prediction string
        ground_truth: Ground truth string
        format_score: Additional score for format compliance
        question: Question text for task type detection
        point_evaluation_method: Method for evaluating point predictions:
            - "convex_hull": Original method - 1.0 if point is within convex hull, 0.0 otherwise
            - "negative_distance_to_centroid": Score in [0,1] based on distance to centroid (1.0 = exact match)
            - "signed_distance_to_hull": Score in [0,1] where >0.5 means inside hull, <0.5 means outside
            - "area_change": Score in [0,1] where 1.0 means no area increase (point inside hull)
    
    Returns:
        Score based on task type and evaluation method
    """
    task_type = _detect_task_type(question)
    
    if task_type == "bounding_box":
        return compute_bounding_box_score(predict_str, ground_truth, predict_minmax=PredictMinMax, predict_chw=PredictCHW, mse_mode=bbox_evaluation_mse, convert_rectangle=bbox_convert_rectangle)
    elif task_type == "point":
        return compute_points_score(predict_str, ground_truth, point_evaluation_method, point_clip_one=point_clip_one)
    elif task_type == "yesno":
        return compute_yesno_score(predict_str, ground_truth)
    else:
        # Unknown task type – log warning and return 0.0.
        warnings.warn(f"[compute_score] Unknown task type for question: {question!r}. Returning 0.0.")
        print(f"[compute_score] Unknown task type for question: {question!r}. Returning 0.0.")
        return 0.0


__all__ = [
    "compute_score",
    "compute_yesno_score",
    "compute_points_score",
    "compute_bounding_box_score",
    "_parse_minmax_bounding_boxes",
] 