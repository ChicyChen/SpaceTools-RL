"""Reward computation for single-turn Tool-RL data derived from BOP-ASK.

The parquet records embed *extra_info* with at least:
    turn_type      – "tool" | "answer" | "other"
    question_type  – "pose" | ...   (future types)
    ground_truth   – final answer string (for answer turns)

This scorer mirrors `robos_tool_singleturn.compute_score` but re-uses the
BOP-ASK Bench evaluation helpers for pose questions.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .bop_ask_bench import compute_score as _bop_compute

# ------------------------- regex helpers -------------------------

_TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)

# -------------------- helpers --------------------

def _parse_json(payload: str) -> Optional[dict[str, Any]]:
    try:
        return json.loads(payload)
    except Exception:
        return None


def _extract_tools(content: str) -> list[tuple[Optional[str], Optional[dict[str, Any]]]]:
    """Return list of (name, args) pairs in appearance order."""
    res: list[tuple[Optional[str], Optional[dict[str, Any]]]] = []
    for m in _TOOL_RE.finditer(content):
        obj = _parse_json(m.group(1).strip())
        if isinstance(obj, dict):
            res.append((obj.get("name"), obj.get("arguments")))
    return res


def _extract_answer(content: str) -> str:
    m = _ANS_RE.search(content)
    return m.group(1).strip() if m else content.strip()

# ------------------------------ public -----------------------------

def compute_score(
    solution_str: str,
    ground_truth: str,
    *,
    turn_type: str,
    question_type: Optional[str] = None,
    final_answer: Optional[str] = None,
) -> float:
    """Compute reward for BOP-ASK single-turn data.

    For *tool* turns: identical rule set as RoboSpatial.
    For *answer* turns:
        • If question_type == "pose": use BOP-ASK Bench scorer (IoU on 8 pts)
        • Otherwise: fallback to 0.0 (unimplemented)"""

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
            reward += sum(call_rewards) / len(call_rewards)

        # structural penalty: must have exactly one think before first tool
        prefix = solution_str.split("<tool_call>")[0]
        think_count = len(_THINK_RE.findall(prefix))
        if think_count != 1:
            reward -= 0.3
        return reward

    if turn_type == "answer":
        gt_final = (final_answer or "").strip()
        q_type = (question_type or "").lower()
        if q_type == "pose":
            # delegate to official BOP-ASK scorer
            res = _bop_compute(solution_str, gt_final, question_type="pose")
            # bop_ask_bench returns dict
            reward = float(res["score"]) if isinstance(res, dict) else float(res)
        # TODO: more question types as BOP-ASK expands

        # structural penalty: must have exactly one <answer> block
        answer_count = len(_ANS_RE.findall(solution_str))
        if answer_count != 1:
            reward -= 0.3

        return reward

    # other turn types unscored
    return 0.0


__all__ = ["compute_score"]
