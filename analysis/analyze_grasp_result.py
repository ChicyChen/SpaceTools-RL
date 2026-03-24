#!/usr/bin/env python3
"""
Analyze grasp prediction JSONL outputs and compute the *centre-distance & finger-angle* metric
(“centre-angle score”) introduced in `verl.utils.reward_score.bop_ask_bench.compute_grasp_centerangle`.

Example usage
-------------
    # Directory – analyze all *.jsonl files
    python analysis/analyze_grasp_result.py eval/outputs/alltasks_graspfulltools-2-best/toolsft_bopgrasp_alltasks_graspfulltools/

    # Single file
    python analysis/analyze_grasp_result.py eval/outputs/…/0.jsonl

Behaviour
---------
• Accepts one or more *paths* (files or directories).  Directories are scanned
  non-recursively for *.jsonl files.
• Computes a centre-angle score for every JSON object that contains both a
  predicted answer and a ground-truth answer.
• Prints per-file statistics (mean / min / max / std) and an overall average.
• Optionally writes an augmented JSONL file alongside the original with the
  extra key "centerangle_score".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, List

# -----------------------------------------------------------------------------
# Re-use helper functions from existing reward modules.
# We import directly from the source files to avoid pulling in verl.__init__
# (which depends on ray and other heavy packages that may not be available).
# -----------------------------------------------------------------------------

import importlib.util as _ilu
import types as _types

_REPO_ROOT = Path(__file__).resolve().parent.parent
_REWARD_DIR = _REPO_ROOT / "verl" / "utils" / "reward_score"


def _load_reward_modules():
    """Load bop_ask_bench and robos_vision without importing verl.__init__
    (which pulls in ray and other heavy dependencies).

    We create a minimal fake package hierarchy in sys.modules so that the
    relative import ``from .robos_vision import ...`` inside bop_ask_bench
    resolves correctly.
    """
    # 1. Load robos_vision as a standalone module (stdlib-only deps).
    spec_rv = _ilu.spec_from_file_location(
        "_robos_vision_standalone", str(_REWARD_DIR / "robos_vision.py")
    )
    if spec_rv is None or spec_rv.loader is None:
        raise ImportError(f"Cannot load {_REWARD_DIR / 'robos_vision.py'}")
    robos_mod = _ilu.module_from_spec(spec_rv)
    spec_rv.loader.exec_module(robos_mod)

    # 2. Create fake package hierarchy so relative imports resolve.
    for pkg in ("verl", "verl.utils", "verl.utils.reward_score"):
        if pkg not in sys.modules:
            fake = _types.ModuleType(pkg)
            fake.__path__ = []  # type: ignore[attr-defined]
            sys.modules[pkg] = fake

    sys.modules["verl.utils.reward_score.robos_vision"] = robos_mod
    sys.modules["verl.utils.reward_score"].robos_vision = robos_mod  # type: ignore[attr-defined]

    # 3. Load bop_ask_bench with the proper package context.
    spec_bop = _ilu.spec_from_file_location(
        "verl.utils.reward_score.bop_ask_bench",
        str(_REWARD_DIR / "bop_ask_bench.py"),
        submodule_search_locations=[],
    )
    if spec_bop is None or spec_bop.loader is None:
        raise ImportError(f"Cannot load {_REWARD_DIR / 'bop_ask_bench.py'}")
    bop_mod = _ilu.module_from_spec(spec_bop)
    bop_mod.__package__ = "verl.utils.reward_score"
    spec_bop.loader.exec_module(bop_mod)

    return bop_mod._extract_grasp_points, robos_mod.extract_solution


try:
    _extract_grasp_points, extract_solution = _load_reward_modules()
except Exception:
    # Fallback: if verl is properly installed (ray available), use package imports
    try:
        from verl.utils.reward_score.bop_ask_bench import _extract_grasp_points  # type: ignore
        from verl.utils.reward_score.robos_vision import extract_solution  # type: ignore
    except ImportError:
        print("[ERR] Cannot import _extract_grasp_points – verify PYTHONPATH", file=sys.stderr)
        sys.exit(1)

# -----------------------------------------------------------------------------
# Metric implementation (adapted verbatim from user prompt)
# -----------------------------------------------------------------------------

def compute_grasp_centerangle(answers: List[dict[str, Any]]) -> None:
    """Grasp *centre–angle* metric on a 0–100 scale.

    Per answer we compute two sub-scores:
    • centre_score  – based on normalised centre distance (0 → far, 100 → perfect).
    • angle_score   – mean cosine similarity of four vectors (mapped from [−1,1] to [0,100]).

    final_score = (centre_score + angle_score) / 2  → range [0, 100].
    The function writes the field ``centerangle_score`` into every answer dict.
    """

    import math

    def _cos(u, v):
        ux, uy = u
        vx, vy = v
        nu = math.hypot(ux, uy)
        nv = math.hypot(vx, vy)
        if nu == 0.0 or nv == 0.0:
            return -1.0  # worst similarity
        return (ux * vx + uy * vy) / (nu * nv)

    worst_case = 0.0  # minimum on 0–100 scale
    scores: list[float] = []

    for ans in answers:
        pred_pts = _extract_grasp_points(ans.get("text", ""))
        gt_pts = _extract_grasp_points(ans.get("gt_answer", ""))

        def _score(pred_pts_local):
            # Require all five points
            if len(pred_pts_local) != 5 or len(gt_pts) != 5:
                return worst_case

            # Gripper width
            w = math.hypot(gt_pts[1][0] - gt_pts[2][0], gt_pts[1][1] - gt_pts[2][1])
            if w == 0.0:
                return worst_case

            # ---------------- Centre score (0–100) ----------------
            centre_dist = math.hypot(
                pred_pts_local[0][0] - gt_pts[0][0],
                pred_pts_local[0][1] - gt_pts[0][1],
            )
            d_hat = min(centre_dist / w, 1.0)
            centre_score = (1.0 - d_hat) * 100.0

            # Finger vectors: base → tip
            p_l = (
                pred_pts_local[3][0] - pred_pts_local[1][0],
                pred_pts_local[3][1] - pred_pts_local[1][1],
            )
            p_r = (
                pred_pts_local[4][0] - pred_pts_local[2][0],
                pred_pts_local[4][1] - pred_pts_local[2][1],
            )
            g_l = (
                gt_pts[3][0] - gt_pts[1][0],
                gt_pts[3][1] - gt_pts[1][1],
            )
            g_r = (
                gt_pts[4][0] - gt_pts[2][0],
                gt_pts[4][1] - gt_pts[2][1],
            )

            # Centre → base vectors
            c_lb_pred = (
                pred_pts_local[1][0] - pred_pts_local[0][0],
                pred_pts_local[1][1] - pred_pts_local[0][1],
            )
            c_rb_pred = (
                pred_pts_local[2][0] - pred_pts_local[0][0],
                pred_pts_local[2][1] - pred_pts_local[0][1],
            )
            c_lb_gt = (
                gt_pts[1][0] - gt_pts[0][0],
                gt_pts[1][1] - gt_pts[0][1],
            )
            c_rb_gt = (
                gt_pts[2][0] - gt_pts[0][0],
                gt_pts[2][1] - gt_pts[0][1],
            )

            cosines = [
                _cos(p_l, g_l),
                _cos(p_r, g_r),
                _cos(c_lb_pred, c_lb_gt),
                _cos(c_rb_pred, c_rb_gt),
            ]
            mean_cos = sum(cosines) / 4.0
            angle_score = (mean_cos + 1.0) / 2.0 * 100.0

            return (centre_score + angle_score) / 2.0

        # Evaluate original & flipped finger assignment
        pred_pts_flip: list[tuple[float, float]] = []
        if len(pred_pts) == 5:
            pred_pts_flip = [pred_pts[0], pred_pts[2], pred_pts[1], pred_pts[4], pred_pts[3]]

        best_score = max(_score(pred_pts), _score(pred_pts_flip) if pred_pts_flip else worst_case)
        ans["centerangle_score"] = best_score
        scores.append(best_score)


# -----------------------------------------------------------------------------
# JSONL helpers
# -----------------------------------------------------------------------------

def _yield_json_lines(path: Path) -> Iterable[dict[str, Any]]:
    """Yield parsed JSON objects from *path* handling errors gracefully."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Invalid JSON in {path.name} line {ln}")


def _determine_pred_text(obj: dict[str, Any]) -> str:
    """Heuristic to find the model-predicted answer in *obj*."""
    # Use *only* the 'output' field from JSON objects
    val = obj.get("output", "")
    if isinstance(val, str):
        if "<answer>" in val:
            extracted = extract_solution(val)
            return extracted or val
        return val
    return ""


def process_file(file_path: Path, *, augment: bool = False) -> list[dict[str, Any]]:
    """Load JSONL at *file_path* and return list of dicts ready for scoring."""
    answers: list[dict[str, Any]] = []
    original_objs: list[dict[str, Any]] = []

    for obj in _yield_json_lines(file_path):
        pred_text = _determine_pred_text(obj)
        gt_text = obj.get("answer", "")

        answers.append({
            "text": pred_text,
            "gt_answer": gt_text,
            "has_error": "Error: RuntimeError: No collision-free grasps found." in (obj.get("output", "") or ""),
        })
        original_objs.append(obj)

    if not answers:
        print(f"[WARN] No valid entries found in {file_path.name}")
        return []

    compute_grasp_centerangle(answers)

    if augment:
        # Write *_scored.jsonl next to original
        scored_path = file_path.with_stem(file_path.stem + "_scored")
        with scored_path.open("w", encoding="utf-8") as fw:
            for ans in answers:
                fw.write(json.dumps(ans, ensure_ascii=False) + "\n")
        print(f"Augmented file saved to {scored_path}")
        
        # Write failure cases (score <= 40) to *_error.jsonl, only save "image" and "index" fields
        failure_images = [
            {"image": original_objs[i].get("image", ""), "index": original_objs[i].get("index", "")}
            for i, ans in enumerate(answers)
            if ans.get("centerangle_score", 0.0) <= 40.0
        ]
        if failure_images:
            error_path = file_path.with_stem(file_path.stem + "_error")
            with error_path.open("w", encoding="utf-8") as fw:
                for obj in failure_images:
                    fw.write(json.dumps(obj, ensure_ascii=False) + "\n")
            print(f"Failure cases (score <= 40) saved to {error_path} ({len(failure_images)} samples)")

    return answers


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Compute grasp centre-angle scores from JSONL outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="JSONL file(s) or directory(ies) to process")
    p.add_argument("--augment", action="store_true", help="Write *_scored.jsonl files with scores appended")

    args = p.parse_args()

    # Expand directories → files
    files: list[Path] = []
    for pth in map(Path, args.paths):
        if pth.is_dir():
            files.extend(sorted(pth.glob("*.jsonl")))
        else:
            files.append(pth)

    if not files:
        print("[ERR] No JSONL files found for given path(s)")
        sys.exit(1)

    overall_scores: list[float] = []
    overall_scores_error: list[float] = []
    overall_scores_ok: list[float] = []
    for fp in files:
        print("=" * 60)
        print(f"FILE: {fp}")
        processed = process_file(fp, augment=args.augment)
        overall_scores.extend(a.get("centerangle_score", 0.0) for a in processed)
        overall_scores_error.extend(a.get("centerangle_score", 0.0) for a in processed if a.get("has_error"))
        overall_scores_ok.extend(a.get("centerangle_score", 0.0) for a in processed if not a.get("has_error"))

    if overall_scores:
        mean_all = sum(overall_scores) / len(overall_scores)
        pct_all = sum(s > 40.0 for s in overall_scores) / len(overall_scores) * 100.0
        # Grouped statistics
        if overall_scores_ok:
            mean_ok = sum(overall_scores_ok) / len(overall_scores_ok)
            pct_ok = sum(s > 40.0 for s in overall_scores_ok) / len(overall_scores_ok) * 100.0
        else:
            mean_ok = pct_ok = 0.0

        if overall_scores_error:
            mean_err = sum(overall_scores_error) / len(overall_scores_error)
            pct_err = sum(s > 40.0 for s in overall_scores_error) / len(overall_scores_error) * 100.0
        else:
            mean_err = pct_err = 0.0

        print("=" * 60)
        print(
            f"Overall mean centre-angle score: {mean_all:.4f} over {len(overall_scores)} samples\n"
            f"Overall > 40 ratio: {pct_all:.2f}%"
        )

        print("\nGrouped statistics:")
        print(f"  Non-error samples: {len(overall_scores_ok)} | mean: {mean_ok:.4f} | >40 ratio: {pct_ok:.2f}%")
        print(f"  Error samples    : {len(overall_scores_error)} | mean: {mean_err:.4f} | >40 ratio: {pct_err:.2f}%")


if __name__ == "__main__":
    main()
