"""Reward computation for single-turn *tool-RL* data.

The dataset stores *extra_info* with:
    turn_type      – "tool" | "answer" | "other"
    question_type  – "point" | "yesno" | "bounding_box" | etc.
    ground_truth   – final answer string (only needed for answer turns)

Reward rules implemented here follow the user’s custom spec:

Tool-call turn
--------------
1. +0.5 if the function *name* inside ``<tool_call>`` exactly matches GT.
2. +0.5 if the decoded *arguments* dict matches GT (order-insensitive).
3. If there is **not exactly one** ``<think> … </think>`` block *before* the first ``<tool_call>``, subtract 0.3.

Answer turn
----------
Dispatch to RoboSpatial scorers:
    question_type == "yesno"      → compute_yesno_score
    question_type == "point"   → compute_points_score
    question_type == "bounding_box"    → compute_bounding_box_score
Else fallback to exact string equality (case-insensitive).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from verl.utils.reward_score.robos_vision import (
    compute_yesno_score,
    compute_points_score,
    compute_bounding_box_score,
)

# ------------------------- regex helpers -------------------------

# Matches each <tool_call>...</tool_call>
_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


# -------------------- helpers --------------------

def _parse_json(payload: str) -> Optional[dict[str, Any]]:
    try:
        return json.loads(payload)
    except Exception:
        return None


# Return list of (name, args) tuples in order
def _extract_tools(content: str) -> list[tuple[Optional[str], Optional[dict[str, Any]]]]:
    res: list[tuple[Optional[str], Optional[dict[str, Any]]]] = []
    for m in _TOOL_RE.finditer(content):
        obj = _parse_json(m.group(1).strip())
        if isinstance(obj, dict):
            res.append((obj.get("name"), obj.get("arguments")))
    return res


def _extract_answer(content: str) -> str:
    m = _ANS_RE.search(content)
    return m.group(1).strip() if m else content.strip()


# ------------------------------ core -----------------------------


def compute_score(
    solution_str: str,
    ground_truth: str,
    *,
    turn_type: str,
    question_type: Optional[str] = None,
    final_answer: Optional[str] = None,
    point_evaluation_method: str = "convex_hull",
    point_clip_one: bool = False,
    strict_point_format: bool = False,
) -> float:
    """Compute reward for one single-turn prediction.

    Parameters
    ----------
    solution_str : str
        Model output for the turn.
    ground_truth : str
        Reference assistant message stored in the parquet (tool call or answer text).
    extra_info : dict, optional
        Must contain at least `turn_type`, `question_type`, `ground_truth` (final answer).
    """

    # `turn_type` must be one of tool / answer / other
    if turn_type == "tool":
        gt_tools = _extract_tools(ground_truth)
        pred_tools = _extract_tools(solution_str)

        reward = 0.0

        if pred_tools:
            call_rewards = []
            for p_name, p_args in pred_tools:
                sub = 0.0
                if any(p_name == n for n, _ in gt_tools if n is not None):
                    sub += 0.5
                if any(p_args == a for _, a in gt_tools if a is not None):
                    sub += 0.5
                call_rewards.append(sub)

            # Average over all predicted calls
            reward += sum(call_rewards) / len(call_rewards)

        # 3) think-block count before tool_call
        prefix = solution_str.split("<tool_call>")[0]
        think_count = len(_THINK_RE.findall(prefix))
        if think_count != 1:
            reward -= 0.3

        return reward

    # ------------------------------------------------------------------
    # Answer turn
    # ------------------------------------------------------------------
    if turn_type == "answer":
        gt_final = (final_answer or "").strip()

        # ------------------- base reward by question type -------------------
        if question_type == "yesno":
            reward = float(compute_yesno_score(solution_str, gt_final))

        elif question_type == "point":
            reward = float(
                compute_points_score(
                    solution_str,
                    gt_final,
                    point_evaluation_method=point_evaluation_method,
                    point_clip_one=point_clip_one,
                    strict_point_format=strict_point_format,
                )
            )

        elif question_type == "bounding_box":
            reward = float(compute_bounding_box_score(solution_str, gt_final))

        else:
            # Unknown question_type: cannot evaluate
            reward = 0.0

        # ------------------- structural penalty -------------------
        # Must contain exactly one <think> block preceding exactly one <answer> block
        prefix = solution_str.split("<answer>")[0]
        think_count = len(_THINK_RE.findall(prefix))
        answer_count = len(_ANS_RE.findall(solution_str))
        if think_count != 1 or answer_count != 1:
            reward -= 0.3

        return reward

    # Fallback – unknown turn type → zero reward
    return 0.0


__all__ = ["compute_score"]
