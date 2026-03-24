"""Strict reward scoring for RoboSpatial vision tasks, supporting both Yes/No
questions and point‐picking questions (list of normalised (x, y) tuples).

STRICT EVALUATION LOGIC:
1. Finds the last assistant response from the prediction string
2. Extracts solution from <answer></answer> tags - if no such block, returns 0
3. If answer block exists, evaluates correctness based on yes/no or point logic

For Yes/No questions: Returns 1.0 for correct answers, 0.0 otherwise.
For point‐picking questions: Returns 1.0 if **every** predicted point lies 
within (or on the boundary of) the convex hull of the ground‐truth points; 
otherwise returns 0.0.

For bounding box detection questions ("Find all instances of..."), we use IoU evaluation.

This version requires <answer></answer> tags for vision models - no fallback.
"""

from __future__ import annotations

import re
import os
import math
import warnings
from typing import List, Sequence, Tuple

# Debug flag to save first example
_DEBUG_SAVED = True
_DEBUG_FILE = "predict_str_debug_example.txt"

# ---------------------------------------------------------------------------
# Configuration flag: allow fallback to last_response when no <answer></answer>
# ---------------------------------------------------------------------------
_ALLOW_LAST_RESPONSE_FALLBACK = False


def set_allow_fallback(flag: bool) -> None:
    """Enable/disable the fallback behaviour when no <answer></answer> tag is found.

    When *flag* is True, :pyfunc:`extract_solution` will return the entire
    *last_response* string if no <answer> tag is present, instead of the
    empty string.  This is useful when training models that do not always
    emit explicit answer tags during early phases.
    """
    global _ALLOW_LAST_RESPONSE_FALLBACK
    _ALLOW_LAST_RESPONSE_FALLBACK = bool(flag)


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


# --- Answer extraction for vision models -----------------------------------

def _find_last_assistant_response(solution_str: str) -> str:
    """Extract the last assistant response from the solution string."""
    # Look for common assistant markers
    assistant_patterns = [
        # Bare 'assistant' on its own line (no colon). Capture until next role marker or EOS.
        r"(?:^|\n)assistant\s*\n(.*?)(?=\n(?:assistant|user|human|system|Assistant|User|Human|System|$))",
        # Standard roles with colon (e.g. 'assistant:')
        r"(?:^|\n)(?:Assistant|assistant):\s*(.*?)(?=\n(?:Human|User|human|user):|$)",
        r"<\|im_start\|>assistant\s*(.*?)(?=<\|im_end\|>|$)",
        r"<\|assistant\|>\s*(.*?)(?=<\|.*?\|>|$)"
    ]
    
    for pattern in assistant_patterns:
        matches = list(re.finditer(pattern, solution_str, re.DOTALL | re.IGNORECASE))
        if matches:
            # Return the last assistant response
            return matches[-1].group(1).strip()
    
    # If no assistant markers found, return the full string
    return solution_str


def extract_solution(solution_str):
    """Extract the answer from <answer></answer> tags in the last assistant response.
    
    Returns None if no <answer></answer> tags are found.
    """
    # First, find the last assistant response
    last_response = _find_last_assistant_response(solution_str)
    
    # Extract answer from <answer></answer> tags
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, last_response, re.DOTALL)
    matches = list(match)

    # If there are 0 matches, optionally fall back to the full last response
    if len(matches) < 1:
        if _ALLOW_LAST_RESPONSE_FALLBACK:
            return last_response.strip()
        return ''

    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()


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
_NUMBER_PATTERN_MINMAX = _NUMBER_PATTERN  # reuse pattern for numeric extraction

def _parse_minmax_bounding_boxes(text: str) -> List[List[Tuple[float, float]]]:
    """Parse bounding boxes expressed as [x_min, x_max, y_min, y_max].

    The function is tolerant to the following variations:
        • Single bbox: [x_min, x_max, y_min, y_max]
        • Multiple bboxes: [[x_min, x_max, y_min, y_max], [...], ...]
        • Use of tuples instead of lists.

    It returns a list where each bounding box is represented by 4 corner
    points in clockwise order starting from (x_min, y_min), matching the
    output format of `_parse_bounding_boxes` so that downstream IoU
    computation stays unchanged.
    """

    import ast,re
    boxes: List[List[Tuple[float, float]]] = []

    # ------------------------------------------------------------------
    # Quick rejection: if the string contains "(x, y)" style tuples that
    # likely represent corner points instead of CHW lists, return [] early so
    # that the caller can fall back to the appropriate corner/min-max parser.
    # This prevents false positives where an 8-number corner list is mis-read
    # as two CHW boxes of 4 numbers each.
    # ------------------------------------------------------------------
    if re.search(r"\(\s*[-+]?\d*\.?\d+\s*,\s*[-+]?\d*\.?\d+\s*\)", text):
        return []

    def _to_corners(b: Sequence[float]) -> List[Tuple[float, float]]:
        if len(b) < 4:
            return []
        x_min, x_max, y_min, y_max = map(float, b[:4])
        # ensure correct ordering
        x1, x2 = sorted([x_min, x_max])
        y1, y2 = sorted([y_min, y_max])
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    # 1) Fast path: try literal_eval first
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, (list, tuple)):
            # Case A: single bbox list of 4 numbers
            if len(obj) >= 4 and all(not isinstance(v, (list, tuple)) for v in obj[:4]):
                corners = _to_corners(obj)
                if corners:
                    boxes.append(corners)
            else:
                # Case B: list of lists/tuples
                for el in obj:
                    if isinstance(el, (list, tuple)) and len(el) >= 4:
                        corners = _to_corners(el)
                        if corners:
                            boxes.append(corners)
    except Exception:
        # Fallback to regex if literal_eval fails
        pass

    if boxes:
        return boxes

    # 2) Regex fallback – extract numbers and group every 4 values
    nums = [float(n) for n in re.findall(_NUMBER_PATTERN_MINMAX, text)]
    for i in range(0, len(nums) - 3, 4):
        corners = _to_corners(nums[i : i + 4])
        if corners:
            boxes.append(corners)

    return boxes


def _parse_bounding_boxes(text: str) -> List[List[Tuple[float, float]]]:
    """Parse bounding boxes from text format like [[(x1,y1), (x2,y2), (x3,y3), (x4,y4)], ...]
    
    Returns a list of bounding boxes, where each bounding box is a list of 4 corner points.
    """
    # Pattern to match nested lists of coordinate pairs
    box_pattern = r'\[\s*(?:\(\s*[+-]?(?:\d*\.\d+|\d+\.?)\s*,\s*[+-]?(?:\d*\.\d+|\d+\.?)\s*\)\s*,?\s*){4}\s*\]'
    boxes = []
    
    for match in re.finditer(box_pattern, text):
        box_text = match.group(0)
        points = _parse_points(box_text)
        if len(points) == 4:  # Valid bounding box has exactly 4 corners
            boxes.append(points)
    
    return boxes


def _polygon_area(points: List[Tuple[float, float]]) -> float:
    """Calculate the area of a polygon.
    
    For bounding boxes (4 points), we normalize to rectangle for consistency.
    For other polygons, we use the shoelace formula.
    """
    if len(points) < 3:
        return 0.0
    
    # For bounding boxes, use rectangle area calculation for consistency
    if len(points) == 4:
        x_min, y_min, x_max, y_max = _normalize_bbox_to_rectangle(points)
        return _rectangle_area(x_min, y_min, x_max, y_max)
    
    # Use shoelace formula for general polygons
    # Use epsilon for numerical stability
    EPS = 1e-6
    area = 0.0
    n = len(points)
    
    for i in range(n):
        j = (i + 1) % n
        # Check for potential overflow in coordinate products
        try:
            cross_product = points[i][0] * points[j][1] - points[j][0] * points[i][1]
            area += cross_product
        except OverflowError:
            # Handle overflow by clamping to reasonable bounds
            return float('inf') if area > 0 else 0.0
    
    area = abs(area) / 2.0
    # Return 0 for very small areas to avoid precision issues
    return area if area > EPS else 0.0


def _normalize_bbox_to_rectangle(points: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    """Convert 4 corner points to normalized rectangle (x_min, y_min, x_max, y_max).
    
    This ensures consistent handling regardless of point ordering.
    """
    if len(points) != 4:
        return (0.0, 0.0, 0.0, 0.0)
    
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    
    return (min(x_coords), min(y_coords), max(x_coords), max(y_coords))


def _rectangle_area(x_min: float, y_min: float, x_max: float, y_max: float) -> float:
    """Calculate area of a rectangle given min/max coordinates."""
    if x_max <= x_min or y_max <= y_min:
        return 0.0
    return (x_max - x_min) * (y_max - y_min)


def _rectangle_intersection_area(rect1: Tuple[float, float, float, float], 
                                rect2: Tuple[float, float, float, float]) -> float:
    """Calculate intersection area between two rectangles."""
    x1_min, y1_min, x1_max, y1_max = rect1
    x2_min, y2_min, x2_max, y2_max = rect2
    
    # Calculate intersection rectangle with precision handling
    x_overlap = min(x1_max, x2_max) - max(x1_min, x2_min)
    y_overlap = min(y1_max, y2_max) - max(y1_min, y2_min)
    
    # Use epsilon to handle floating point precision issues
    EPS = 1e-6
    x_intersection = max(0.0, x_overlap) if x_overlap > EPS else 0.0
    y_intersection = max(0.0, y_overlap) if y_overlap > EPS else 0.0
    
    intersection_area = x_intersection * y_intersection
    # Handle potential overflow in area calculation
    if intersection_area > 1e30:  # Arbitrarily large threshold
        return 0.0
    
    return intersection_area



# --- Convex polygon intersection utility ------------------------------------

def _convex_polygon_intersection(poly1: List[Tuple[float, float]], poly2: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Compute the intersection polygon (if any) between two convex polygons using
    the Sutherland–Hodgman algorithm.

    Args:
        poly1: First convex polygon given as a list of points in counter-clockwise order.
        poly2: Second convex polygon given as a list of points in counter-clockwise order.

    Returns:
        A list of points representing the intersection polygon in counter-clockwise
        order. Returns an empty list when the polygons do not overlap.
    """
    if not poly1 or not poly2:
        return []

    # Helper functions --------------------------------------------------------
    def _is_inside(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        # Returns True if point p is on the left of the directed edge a->b
        return _cross(a, b, p) >= 0.0

    def _compute_intersection(s: Tuple[float, float], e: Tuple[float, float],
                              a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
        # Line segment s->e with line a->b
        x1, y1 = s
        x2, y2 = e
        x3, y3 = a
        x4, y4 = b
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-12:
            # Lines are (almost) parallel – return end-point to avoid numerical issues
            return e
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
        return (px, py)

    # Start clipping ----------------------------------------------------------
    output = poly1[:]
    for i in range(len(poly2)):
        clip_start = poly2[i]
        clip_end = poly2[(i + 1) % len(poly2)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if _is_inside(e, clip_start, clip_end):
                if not _is_inside(s, clip_start, clip_end):
                    output.append(_compute_intersection(s, e, clip_start, clip_end))
                output.append(e)
            elif _is_inside(s, clip_start, clip_end):
                output.append(_compute_intersection(s, e, clip_start, clip_end))
            s = e
    return output


def _calculate_iou(box1: List[Tuple[float, float]], box2: List[Tuple[float, float]]) -> float:
    """Calculate IoU (Intersection over Union) between two bounding boxes.

    The bounding boxes are provided as four points but their ordering and exact
    shape are not assumed to form an axis-aligned rectangle. We:
        1. Take the convex hull of each set of points (so ordering does not matter)
        2. Compute the polygon areas
        3. Compute the area of the intersection polygon via Sutherland–Hodgman
        4. Return IoU = intersection / union

    The result is clamped to [0, 1]."""
    EPS = 1e-6

    # Need at least 3 points to form a polygon with area
    if len(box1) < 3 or len(box2) < 3:
        return 0.0

    hull1 = _convex_hull(box1)
    hull2 = _convex_hull(box2)

    area1 = _polygon_area(hull1)
    area2 = _polygon_area(hull2)

    if area1 < EPS or area2 < EPS:
        return 0.0

    inter_poly = _convex_polygon_intersection(hull1, hull2)
    intersection = _polygon_area(inter_poly)

    if intersection < EPS:
        return 0.0

    union = area1 + area2 - intersection
    if union < EPS:
        return 0.0

    iou = intersection / union
    # Clamp IoU to valid range [0, 1]
    return max(0.0, min(1.0, iou))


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


# --- Point evaluation utilities --------------------------------------------

def _compute_centroid(points: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Compute the centroid of a list of points."""
    if not points:
        return (0.0, 0.0)
    
    x_sum = sum(p[0] for p in points)
    y_sum = sum(p[1] for p in points)
    n = len(points)
    
    return (x_sum / n, y_sum / n)


def _euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Compute Euclidean distance between two points."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def _point_to_line_distance(point: Tuple[float, float], line_start: Tuple[float, float], line_end: Tuple[float, float]) -> float:
    """Compute the perpendicular distance from a point to a line segment."""
    x0, y0 = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    # If line segment is actually a point
    if x1 == x2 and y1 == y2:
        return _euclidean_distance(point, line_start)
    
    # Calculate distance using the formula for point-to-line distance
    numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
    denominator = math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
    
    return numerator / denominator if denominator > 0 else 0.0


def _signed_distance_to_polygon(point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> float:
    """Compute signed distance from point to polygon boundary.
    
    Returns positive distance if point is outside the polygon,
    negative distance if point is inside the polygon.
    """
    if not polygon:
        return float('inf')
    
    if len(polygon) == 1:
        return _euclidean_distance(point, polygon[0])
    
    # Check if point is inside the polygon
    is_inside = _is_point_in_convex_polygon(point, polygon)
    
    # Find minimum distance to any edge
    min_distance = float('inf')
    n = len(polygon)
    
    for i in range(n):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % n]
        distance = _point_to_line_distance(point, p1, p2)
        min_distance = min(min_distance, distance)
    
    # Return negative distance if inside, positive if outside
    return -min_distance if is_inside else min_distance


def _compute_negative_distance_to_centroid(pred_points: List[Tuple[float, float]], gt_points: List[Tuple[float, float]]) -> float:
    """Compute normalized distance to centroid score.
    
    Returns a score in [0, 1] where 1.0 means the predicted point is exactly at the centroid,
    and the score decreases exponentially with distance from the centroid.
    """
    if not pred_points or not gt_points:
        return 0.0
    
    centroid = _compute_centroid(gt_points)
    pred_point = pred_points[0]
    
    distance = _euclidean_distance(pred_point, centroid)

    max_dist = math.sqrt(2)
    alpha = 5.0
    score = (math.exp(-alpha * distance) - math.exp(-alpha * max_dist)) / (1 - math.exp(-alpha * max_dist))
    score = max(0.0, min(1.0, score))
    return score
    
    # Use exponential decay to map distance to [0, 1]
    # Score = exp(-distance), so distance=0 gives score=1, larger distances approach 0
    # return math.exp(-distance)


def _compute_signed_distance_to_hull(pred_points: List[Tuple[float, float]], gt_points: List[Tuple[float, float]]) -> float:
    """Compute normalized signed distance to convex hull score.
    
    Returns a score in [0, 1] where:
    - 1.0 for points inside the convex hull (closer to center is better)
    - (0, 1) for points outside the hull, decreasing exponentially with distance
    """
    if not pred_points or not gt_points:
        return 0.0
    
    hull = _convex_hull(gt_points)
    pred_point = pred_points[0]
    
    signed_distance = _signed_distance_to_polygon(pred_point, hull)
    
    if signed_distance <= 0:  # Point is inside or on the boundary
        # Inside points get score in (0.5, 1.0] based on how close to center they are
        # Distance is negative for inside points, so -signed_distance is positive
        distance_from_boundary = -signed_distance
        # Use exponential decay for inside points to keep scores in upper range
        return 0.5 + 0.5 * math.exp(-distance_from_boundary)
    else:  # Point is outside
        # Outside points get score in [0, 0.5) based on distance from boundary
        return 0.5 * math.exp(-signed_distance)


def _compute_area_change(pred_points: List[Tuple[float, float]], gt_points: List[Tuple[float, float]]) -> float:
    """Compute normalized area change score.
    
    Returns a score in [0, 1] where:
    - 1.0 for points that don't increase the convex hull area (i.e., points inside)
    - (0, 1) for points that do increase the area, with smaller increases getting higher scores
    """
    if not pred_points or not gt_points:
        return 0.0
    
    pred_point = pred_points[0]
    
    # Compute area of original convex hull
    original_hull = _convex_hull(gt_points)
    original_area = _polygon_area(original_hull)
    
    # Compute area of convex hull with predicted point added
    combined_points = gt_points + [pred_point]
    new_hull = _convex_hull(combined_points)
    new_area = _polygon_area(new_hull)
    
    area_change = new_area - original_area
    
    # If no area change (point is inside original hull), return perfect score
    if area_change <= 1e-10:  # Use small epsilon for numerical stability
        return 1.0
    
    # Handle case where original area is zero (degenerate ground truth points)
    if original_area <= 1e-10:
        # For degenerate ground truth (single point or collinear points),
        # score based on distance to nearest ground truth point
        min_distance = min(math.sqrt((pred_point[0] - gt_pt[0])**2 + (pred_point[1] - gt_pt[1])**2) 
                          for gt_pt in gt_points)
        # Convert distance to score: closer = higher score
        return math.exp(-min_distance)
    
    relative_change = area_change / original_area
    return math.exp(-relative_change)


def _bbox_to_minmax(box):
    """Convert list of 4 corner points -> (x_min,x_max,y_min,y_max)."""
    return _normalize_bbox_to_rectangle(box)

def _rect_from_points(points):
    """Return rectangle corner list [(x_min,y_min),(x_max,y_min),(x_max,y_max),(x_min,y_max)] from arbitrary point set."""
    x_min, y_min, x_max, y_max = _normalize_bbox_to_rectangle(points)
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]

def _parse_chw_bounding_boxes(text: str) -> List[List[Tuple[float, float]]]:
    """Parse bounding boxes expressed in centre/height/width format.

    Expected input variants:
        • Single bbox: `[c_x, c_y, h, w]`
        • Multiple bboxes: `[[c_x, c_y, h, w], [...], ...]`
        • Use of tuples instead of lists is tolerated.

    The coordinates are assumed to be **normalised** to \[0,1]. The function
    converts each CHW tuple into the four rectangle corners in clockwise order
    starting at the top-left (x_min, y_min) so that downstream IoU computation
    remains unchanged.
    """

    import ast
    import re
    boxes: List[List[Tuple[float, float]]] = []

    # ------------------------------------------------------------------
    # Quick rejection: if the string contains "(x, y)" style tuples that
    # likely represent corner points instead of CHW lists, return [] early so
    # that the caller can fall back to the appropriate corner/min-max parser.
    # This prevents false positives where an 8-number corner list is mis-read
    # as two CHW boxes of 4 numbers each.
    # ------------------------------------------------------------------
    if re.search(r"\(\s*[-+]?\d*\.?\d+\s*,\s*[-+]?\d*\.?\d+\s*\)", text):
        return []

    def _to_corners(b: Sequence[float]) -> List[Tuple[float, float]]:
        """Convert (c_x, c_y, h, w) → 4-corner list."""
        if len(b) < 4:
            return []
        c_x, c_y, h, w = map(float, b[:4])
        # Derive min/max coords
        x_min = c_x - w / 2.0
        x_max = c_x + w / 2.0
        y_min = c_y - h / 2.0
        y_max = c_y + h / 2.0
        return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]

    # 1) Fast path: try literal_eval first
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, (list, tuple)):
            # Case A: single bbox list of 4 numbers
            if len(obj) >= 4 and all(not isinstance(v, (list, tuple)) for v in obj[:4]):
                corners = _to_corners(obj)
                if corners:
                    boxes.append(corners)
            else:
                # Case B: list of lists/tuples
                for el in obj:
                    if isinstance(el, (list, tuple)) and len(el) >= 4:
                        corners = _to_corners(el)
                        if corners:
                            boxes.append(corners)
    except Exception:
        # Fallback to regex if literal_eval fails
        pass

    if boxes:
        return boxes

    # 2) Regex fallback – extract numbers and group every 4 values
    nums = [float(n) for n in re.findall(_NUMBER_PATTERN_MINMAX, text)]
    for i in range(0, len(nums) - 3, 4):
        corners = _to_corners(nums[i : i + 4])
        if corners:
            boxes.append(corners)

    return boxes


def _compute_bbox_mse(pred_minmax_list, gt_boxes):
    """Return negative mean-squared error where each predicted bbox is matched
    to *the closest* ground-truth bbox.

    For `P` predictions and `G` ground-truth boxes we compute:

        mse_i = min_j  MSE(pred_i, gt_j)

    Reward = - mean_i mse_i.
    """
    if not pred_minmax_list or not gt_boxes:
        return 0.0

    # Pre-compute gt min/max tuples
    gt_minmax = [_bbox_to_minmax(b) for b in gt_boxes]

    def _mse(p, g):
        return ( (p[0]-g[0])**2 + (p[1]-g[2])**2 + (p[2]-g[1])**2 + (p[3]-g[3])**2 ) / 4.0

    total = 0.0
    for p in pred_minmax_list:
        px = list(map(float, p))
        best = min(_mse(px, g) for g in gt_minmax)
        total += best

    avg_mse = total / len(pred_minmax_list)
    # Each coordinate difference is in [0,1], so avg_mse \in [0,1].
    # Convert to reward: 1.0 for perfect match, 0.0 for worst.
    score = 1.0 - avg_mse
    return max(0.0, score)

def _compute_bbox_mse_chw(pred_chw_list, gt_boxes):
    """Negative MSE on (c_x,c_y,h,w) vs GT converted to same format."""
    if not pred_chw_list or not gt_boxes:
        return 0.0
    gt_chw=[_bbox_to_chw(b) for b in gt_boxes]
    def _mse(p,g):
        return sum((p[i]-g[i])**2 for i in range(4))/4.0
    total=0.0
    for p in pred_chw_list:
        best=min(_mse(p,g) for g in gt_chw)
        total+=best
    avg=total/len(pred_chw_list)
    return max(0.0,1.0-avg)

def _bbox_to_chw(box):
    x_min,y_min,x_max,y_max=_normalize_bbox_to_rectangle(box)
    cx=(x_min+x_max)/2
    cy=(y_min+y_max)/2
    h=y_max-y_min
    w=x_max-x_min
    return (cx,cy,h,w)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _save_debug_example(predict_str: str, ground_truth: str) -> None:
    """Save the first predict_str example for debugging purposes."""
    global _DEBUG_SAVED
    if not _DEBUG_SAVED:
        try:
            with open(_DEBUG_FILE, "w", encoding="utf-8") as f:
                f.write("=== DEBUG: PREDICT_STR EXAMPLE ===\n")
                f.write(f"Ground Truth: {ground_truth}\n")
                f.write("=" * 50 + "\n")
                f.write(predict_str)
                f.write("\n" + "=" * 50 + "\n")
                f.write("=== END DEBUG EXAMPLE ===\n")
            print(f"Debug: Saved predict_str example to {_DEBUG_FILE}")
            _DEBUG_SAVED = True
        except Exception as e:
            print(f"Debug: Failed to save example: {e}")


def reset_debug() -> None:
    """Reset debug flag to allow saving another example."""
    global _DEBUG_SAVED
    _DEBUG_SAVED = False
    print("Debug: Reset flag - will save next predict_str example")


def get_debug_status() -> bool:
    """Check if debug example has been saved."""
    return _DEBUG_SAVED


def compute_yesno_score(predict_str: str, ground_truth: str) -> float:
    """Score Yes/No predictions using strict <answer> tag extraction for vision models.
    
    Returns 0 if no <answer></answer> tags are found in the last assistant response.
    """
    # Extract answer from <answer></answer> tags - strict requirement
    extracted_answer = extract_solution(predict_str)
    if extracted_answer is None:
        # No <answer></answer> tags found - return 0 reward
        return 0.0
    
    valid_pred, pred_val = _extract_yes_no(extracted_answer, search_from_end=True)
    valid_gt, gt_val = _to_bool(ground_truth)
    
    if not valid_gt:
        # Ground truth is not a valid yes/no - fallback to exact string match
        return float(_normalize(extracted_answer) == _normalize(ground_truth))

    if not valid_pred:
        # Could not extract valid yes/no from the answer - return 0
        return 0.0

    if pred_val == gt_val:
        return 1.0
    return 0.0  # Wrong answer gets 0 reward (instead of negative penalty)


def compute_points_score(
    predict_str: str,
    ground_truth: str,
    point_evaluation_method: str = "convex_hull",
    *,
    point_clip_one: bool = False,
    strict_point_format: bool = False,
) -> float:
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
        Score based on the evaluation method. Returns 0 if no <answer></answer> tags found.
    """
    gt_points = _parse_points(ground_truth)
    
    # Extract answer from <answer></answer> tags - strict requirement
    extracted_answer = extract_solution(predict_str)
    if extracted_answer is None:
        # No <answer></answer> tags found - return 0 reward
        return 0.0
    
    # ------------------------------------------------------------------
    # Strict format check (optional)
    #   Accept only a single point specified either as "(x, y)" or
    #   as a one-element list "[(x, y)]".
    #   Reject nested lists like "[[(x1,y1), ...]]".
    # ------------------------------------------------------------------
    penalty_scale = 1.0
    pred_points = _parse_points(extracted_answer)
    if strict_point_format:
        # Quick reject when nested brackets are present
        if "[[" in extracted_answer.replace(" ", ""):
            penalty_scale = penalty_scale*0.9
        # Require exactly one point only
        if len(pred_points) != 1:
            penalty_scale = penalty_scale*0.9

    if not gt_points or not pred_points:
        # Cannot score if either side failed to provide points — treat as zero.
        return 0.0

    # If clip-one mode: treat as convex-hull 1/0 based on first point
    if point_clip_one:
        hull = _convex_hull(gt_points)
        p = pred_points[0]
        if _is_point_in_convex_polygon(p, hull):
            return 1.0*penalty_scale  # Perfect reward when inside hull
        # Else fall through to normal evaluation for partial reward

    # Choose evaluation method
    if point_evaluation_method == "convex_hull":
        hull = _convex_hull(gt_points)
        p = pred_points[0]  # only check the first point
        if not _is_point_in_convex_polygon(p, hull):
            return 0.0
        return 1.0*penalty_scale
    elif point_evaluation_method == "negative_distance_to_centroid":
        return _compute_negative_distance_to_centroid(pred_points, gt_points)*penalty_scale
    elif point_evaluation_method == "signed_distance_to_hull":
        return _compute_signed_distance_to_hull(pred_points, gt_points)*penalty_scale
    elif point_evaluation_method == "area_change":
        return _compute_area_change(pred_points, gt_points)*penalty_scale
    else:
        raise ValueError(f"Unknown point evaluation method: {point_evaluation_method}")


def compute_bounding_box_score(predict_str: str, ground_truth: str, *, predict_minmax: bool = False, predict_chw: bool=False, mse_mode: bool = False, convert_rectangle: bool = False) -> float:
    """Score bounding box predictions using IoU evaluation.

    Args:
        predict_str: Model prediction string
        ground_truth: Ground truth string (always 4-corner format)
        predict_minmax: If True, interpret the *predicted* boxes as `[x_min, x_max, y_min, y_max]`; 
            otherwise expect 4-corner lists. The ground-truth format is **not** changed.
    """
    # Optionally wrap to axis-aligned rectangles
    gt_boxes_raw = _parse_bounding_boxes(ground_truth)
    gt_boxes = [_rect_from_points(b) for b in gt_boxes_raw] if convert_rectangle else gt_boxes_raw
    
    # Extract answer from <answer></answer> tags - strict requirement
    extracted_answer = extract_solution(predict_str)
    if extracted_answer is None:
        # No <answer></answer> tags found - return 0 reward
        return 0.0

    if mse_mode:
        if predict_minmax:
            raw = _parse_minmax_bounding_boxes(extracted_answer)
            pred_minmax_list=[[p[0][0],p[2][0],p[0][1],p[2][1]] if isinstance(p[0],tuple) else p[:4] for p in raw]
        elif predict_chw:
            raw = _parse_chw_bounding_boxes(extracted_answer)
            pred_chw_list=[[b[0][0]+(b[1][0]-b[0][0])/2, b[0][1]+(b[2][1]-b[0][1])/2, (b[2][1]-b[0][1]), (b[1][0]-b[0][0])] for b in raw]
        else:
            raise ValueError("mse_mode=True requires predict_minmax or predict_chw True")
    else:
        if predict_minmax:
            temp_boxes = _parse_minmax_bounding_boxes(extracted_answer)
            pred_boxes = temp_boxes if convert_rectangle else temp_boxes
        elif predict_chw:
            temp_boxes=_parse_chw_bounding_boxes(extracted_answer)
            pred_boxes = temp_boxes if convert_rectangle else temp_boxes
        else:
            temp_boxes = _parse_bounding_boxes(extracted_answer)
            pred_boxes = [_rect_from_points(b) for b in temp_boxes] if convert_rectangle else temp_boxes

    if (not gt_boxes) or ( (not pred_minmax_list) if mse_mode else (not pred_boxes) ):
        # Cannot score if either side failed to provide boxes — treat as zero.
        return 0.0

    if mse_mode:
        if predict_chw and not predict_minmax:
            return _compute_bbox_mse_chw(pred_chw_list, gt_boxes)
        return _compute_bbox_mse(pred_minmax_list, gt_boxes)

    # For each predicted box, find the best IoU with any ground truth box
    # Then average the IoUs (this handles multiple predictions)
    total_iou = 0.0
    for pred_box in pred_boxes:
        best_iou = 0.0
        for gt_box in gt_boxes:
            iou = _calculate_iou(pred_box, gt_box)
            best_iou = max(best_iou, iou)
        total_iou += best_iou
    
    return total_iou / len(pred_boxes)


# (Global flag removed – handled explicitly via function arguments)


def _check_format_criteria(predict_str: str) -> bool:
    """Check if the prediction meets format criteria:
    1. For every <tool_call></tool_call> block, there is an immediately preceding <think></think> block (only whitespace may separate them)
    2. The <answer></answer> block must be immediately preceded by a <think></think> block (only whitespace may separate them)
    3. There must be exactly ONE <answer></answer> block and it must be the final block in the string (only trailing whitespace allowed after it)

    Returns True if all criteria are met, False otherwise.
    """
    # Regex patterns for blocks
    think_pattern = r"<think>(.*?)</think>"
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    answer_pattern = r"<answer>(.*?)</answer>"

    # Quick check for unpaired tags: counts of open and close must match and equal paired matches
    for tag in ["think", "tool_call", "answer"]:
        open_tag = f"<{tag}>"
        close_tag = f"</{tag}>"
        if predict_str.count(open_tag) != predict_str.count(close_tag):
            return False
    # Note: for answer we will still enforce exactly one paired block later

    # Find all blocks with their spans
    think_matches = list(re.finditer(think_pattern, predict_str, re.DOTALL))
    tool_call_matches = list(re.finditer(tool_call_pattern, predict_str, re.DOTALL))
    answer_matches = list(re.finditer(answer_pattern, predict_str, re.DOTALL))

    # Ensure inner content of each block is non-empty (not just whitespace/newlines)
    for m in think_matches + tool_call_matches + answer_matches:
        if m.group(1).strip() == "":
            return False

    # Must have at least one think block
    if not think_matches:
        return False

    # Must have at least one tool_call block
    if not tool_call_matches:
        return False

    # There must be exactly one answer block
    if len(answer_matches) != 1:
        return False
    answer_match = answer_matches[0]

    # Ensure no non-whitespace content exists after the answer block
    if predict_str[answer_match.end():].strip() != "":
        return False

    # Helper: ensure immediate precedence (only whitespace) between end1 and start2
    def _only_whitespace_between(end_idx: int, start_idx: int) -> bool:
        return predict_str[end_idx:start_idx].strip() == ""

    # 1) Every tool_call must be immediately preceded by a think block
    for tc_match in tool_call_matches:
        # find last think whose start is before tool_call
        preceding_thinks = [tm for tm in think_matches if tm.end() <= tc_match.start()]
        if not preceding_thinks:
            return False  # no preceding think
        last_think = preceding_thinks[-1]
        if not _only_whitespace_between(last_think.end(), tc_match.start()):
            return False  # non-whitespace content between think and tool_call

    # 2) Ensure answer block is immediately preceded by a think block (already have answer_match)
    preceding_thinks_ans = [tm for tm in think_matches if tm.end() <= answer_match.start()]
    if not preceding_thinks_ans:
        return False
    last_think_ans = preceding_thinks_ans[-1]
    if not _only_whitespace_between(last_think_ans.end(), answer_match.start()):
        return False

    # 3) Ensure the gap between any two consecutive blocks is <= 10 characters (incl. whitespace/newlines)
    all_blocks = (
        [(m.start(), m.end()) for m in think_matches]
        + [(m.start(), m.end()) for m in tool_call_matches]
        + [(answer_match.start(), answer_match.end())]
    )
    # sort by start position
    all_blocks.sort(key=lambda x: x[0])
    for (s1, e1), (s2, _) in zip(all_blocks, all_blocks[1:]):
        gap = predict_str[e1:s2]
        if len(gap) > 10 or gap.strip() != "":
            return False

    # All criteria satisfied
    return True


def compute_score(
    predict_str: str,
    ground_truth: str,
    *,
    format_score: float = 0.0,
    question: str = "",
    point_evaluation_method: str = "convex_hull",
    PredictMinMax: bool = False,
    PredictCHW: bool = False,
    bbox_evaluation_mse: bool = False,
    bbox_convert_rectangle: bool = False,
    point_clip_one: bool = False,
    strict_point_format: bool = False,
    collapse_penalty: bool = False,
) -> float:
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
    # Save debug example (only saves the first one)
    _save_debug_example(predict_str, ground_truth)
    
    # Check format criteria and add format score if met
    format_multiplier = 1.0 if _check_format_criteria(predict_str) else 0.0
    
    task_type = _detect_task_type(question)
    
    if task_type == "bounding_box":
        if bbox_evaluation_mse and not PredictMinMax:
            raise ValueError("bbox_evaluation_mse=True requires PredictMinMax data")
        content_score = compute_bounding_box_score(predict_str, ground_truth, predict_minmax=PredictMinMax, predict_chw=PredictCHW, mse_mode=bbox_evaluation_mse, convert_rectangle=bbox_convert_rectangle)
    elif task_type == "point":
        content_score = compute_points_score(
            predict_str,
            ground_truth,
            point_evaluation_method,
            point_clip_one=point_clip_one,
            strict_point_format=strict_point_format,
        )
    elif task_type == "yesno":
        content_score = compute_yesno_score(predict_str, ground_truth)
    else:
        warnings.warn(f"[compute_score] Unknown task type for question: {question!r}. Returning 0.0.")
        print(f"[compute_score] Unknown task type for question: {question!r}. Returning 0.0.")
        content_score = 0.0
    
    format_reward = format_score * format_multiplier
    total_score = content_score + format_reward
    # Apply penalty for long sequences of newlines if enabled
    if collapse_penalty and re.search(r"(?:\n\s*){5,}", predict_str):
        total_score = total_score - 0.3

    # Return detailed breakdown for logging
    return {
        "score": total_score,
        "acc": content_score,
        "fmt": format_reward,
    }


__all__ = [
    "compute_score",
    "compute_yesno_score", 
    "compute_points_score",
    "compute_bounding_box_score",
    "extract_solution",
    "reset_debug",
    "get_debug_status",
    "_parse_minmax_bounding_boxes",
] 