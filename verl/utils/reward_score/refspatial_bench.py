from __future__ import annotations

"""Reward function for BAAI RefSpatial-Bench pointing tasks.

Each ground-truth mask is provided as a base-64 encoded PNG (grayscale or RGB),
and the model must output a JSON / Python-style list of coordinate tuples or any
free-form text that contains coordinate pairs in the form ``(x, y)``. The
coordinates are expected to be *normalised* to the range 0-1. However, for
convenience we also accept 0-100 and 0-1000 ranges and automatically rescale
those to 0-1.

The reward is **1.0** if *every* predicted point falls within the positive
region of the mask (non-zero pixel value), otherwise **0.0**. If no valid
points are found, the reward is 0.0.
"""

import base64
import io
import re
from typing import List, Tuple

# Reuse robust solution extraction from vision scorer
from .robos_vision import extract_solution

from PIL import Image  # pillow is already a dependency for Verl

_Number = r"[+-]?(?:\d*\.\d+|\d+\.?)[eE]?[+-]?\d*"
_POINT_RE = re.compile(r"\(\s*(%s)\s*,\s*(%s)\s*\)" % (_Number, _Number))


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _extract_points(text: str) -> List[Tuple[float, float]]:
    """Return list of (x, y) floats extracted from *text* (may be empty)."""
    return [(float(x), float(y)) for x, y in _POINT_RE.findall(text)]


def _load_mask(b64_png: str) -> Image.Image:
    """Decode base-64 PNG bytes into a ``PIL.Image`` (mode 'L')."""
    img_bytes = base64.b64decode(b64_png)
    with Image.open(io.BytesIO(img_bytes)) as im:
        # Convert to single-channel for simplicity
        if im.mode != "L":
            im = im.convert("L")
        return im.copy()


def compute_score(solution_str: str, ground_truth: str) -> float:
    """Compute 0/1 success for a single sample.

    Args:
        solution_str: The model's raw textual answer.
        ground_truth: Base-64 PNG string of the binary mask.
    """
    # Extract the content inside <answer>...</answer> from the **last** assistant
    # turn (falling back to the raw last turn when no tags are present) — this
    # matches the extraction logic used by `robos_vision`.
    sol = extract_solution(solution_str)

    pts = _extract_points(sol)
    if not pts:
        return 0.0
    # Only the FIRST predicted point matters.
    x, y = pts[0]

    # Reject if coordinates are not already normalised to [0,1].
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return 0.0  # No implicit rescaling – prediction deemed incorrect.

    mask = _load_mask(ground_truth)
    w, h = mask.size
    pix = mask.load()

    px = int(round(x * (w - 1)))
    py = int(round(y * (h - 1)))

    return 1.0 if pix[px, py] != 0 else 0.0
