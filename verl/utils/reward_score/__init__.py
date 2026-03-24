# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# from . import gsm8k, math, prime_math, prime_code

from verl.utils.import_utils import deprecated


def default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    training_args=None,
    **kwargs,
):
    """Compute the score for a given solution based on the data source.

    Args:
        data_source (str): The source dataset identifier which determines the scoring method.
        solution_str (str): The solution string to be evaluated.
        ground_truth (str): The ground truth answer for comparison.
        extra_info (dict, optional): Additional information that might be needed for scoring. Defaults to None.
        training_args (dict, optional): Training configuration and arguments. Defaults to None.

    Returns:
        float: The computed score as a floating point number. If the result is a dictionary,
               it returns the dictionary instead.

    Raises:
        NotImplementedError: If the reward function is not implemented for the given data source.
    """

    # ------------------------------------------------------------------
    # Detect PredictMinMax variant (for RoboSpatial bbox tasks)
    # ------------------------------------------------------------------
    predict_minmax = False
    predict_chw = False
    base_data_source = data_source
    if data_source.endswith("PredictCHW"):
        predict_chw = True
        base_data_source = data_source[: -len("PredictCHW")]
        if base_data_source.endswith("_"):
            base_data_source = base_data_source[:-1]
    elif data_source.endswith("PredictMinMax"):
        predict_minmax = True
        base_data_source = data_source[: -len("PredictMinMax")]
        if base_data_source.endswith("_"):
            base_data_source = base_data_source[:-1]

    # ------------------------------------------------------------------
    # Routing based on (possibly stripped) data_source
    # ------------------------------------------------------------------
    if base_data_source == "openai/gsm8k":
        from . import gsm8k

        res = gsm8k.compute_score(solution_str, ground_truth)
    elif base_data_source in ["lighteval/MATH", "DigitalLearningGmbH/MATH-lighteval", "HuggingFaceH4/MATH-500"]:
        from . import math_reward

        res = math_reward.compute_score(solution_str, ground_truth)
        # [Optional] Math-Verify Integration
        # For enhanced accuracy, consider utilizing Math-Verify (https://github.com/huggingface/Math-Verify).
        # Note: Math-Verify needs to be manually installed via pip: `pip install math-verify`.
        # To use it, override the `compute_score` function with the following implementation:

        # from . import math_verify
        # res = math_verify.compute_score(solution_str, ground_truth)
    elif base_data_source in ["math_dapo", "math", "math_dapo_reasoning"] or base_data_source.startswith("aime"):
        from . import math_dapo

        res = math_dapo.compute_score(solution_str, ground_truth)
    elif base_data_source in [
        "numina_aops_forum",
        "numina_synthetic_math",
        "numina_amc_aime",
        "numina_synthetic_amc",
        "numina_cn_k12",
        "numina_olympiads",
    ]:
        from . import prime_math

        res = prime_math.compute_score(solution_str, ground_truth)
    elif base_data_source in [
        "codecontests",
        "apps",
        "codeforces",
        "taco",
    ]:
        # Use the passed sandbox_fusion_url if available
        if sandbox_fusion_url:
            from . import sandbox_fusion

            # Pass the URL directly, ground_truth likely contains test cases here
            res = sandbox_fusion.compute_score(
                sandbox_fusion_url, concurrent_semaphore, memory_limit_mb, solution_str, ground_truth, continuous=True
            )
        else:
            # If no sandbox URL is provided, fall back to prime_code or raise error
            from . import prime_code

            # Assuming prime_code doesn't need the URL
            res = prime_code.compute_score(solution_str, ground_truth, continuous=True)
    elif base_data_source in ["hiyouga/geometry3k"]:
        from . import geo3k

        res = geo3k.compute_score(solution_str, ground_truth)
    elif base_data_source in [
        "searchR1_nq",
        "searchR1_triviaqa",
        "searchR1_popqa",
        "searchR1_hotpotqa",
        "searchR1_2wikimultihopqa",
        "searchR1_musique",
        "searchR1_bamboogle",
    ]:
        from . import search_r1_like_qa_em

        res = search_r1_like_qa_em.compute_score(solution_str, ground_truth)

    # ------------------------------------------------------------------
    # RoboSpatial datasets without vision tool support 
    # ------------------------------------------------------------------
    elif base_data_source in [
        "RoboSpatial/LLaVA",
        "RoboSpatial/Home",
    ]: # no tool or dummy tool support
        from . import robos_all

        # Extract question from extra_info if available
        question = ""
        if extra_info and isinstance(extra_info, dict) and "question" in extra_info:
            question = extra_info["question"]
        else:
            # Assert that question should be present for RoboSpatial datasets
            assert extra_info is not None, f"extra_info is None for {data_source}, but question is required for task type detection"
            assert isinstance(extra_info, dict), f"extra_info is not a dict for {data_source}: {type(extra_info)}"
            assert "question" in extra_info, f"'question' field missing in extra_info for {data_source}. Available keys: {list(extra_info.keys())}"
        # Training-time hyper-parameters
        point_evaluation_method = "convex_hull"
        bbox_eval_mse = False
        bbox_convert_rectangle = False
        point_clip_one = False
        if training_args and hasattr(training_args, 'trainer'):
            tr = training_args.trainer
            if hasattr(tr, 'point_evaluation_method'):
                point_evaluation_method = tr.point_evaluation_method
            if hasattr(tr, 'bbox_evaluation_mse'):
                bbox_eval_mse = tr.bbox_evaluation_mse
            if hasattr(tr,'bbox_convert_rectangle'):
                bbox_convert_rectangle = tr.bbox_convert_rectangle
            if hasattr(tr,'point_clip_one'):
                point_clip_one = tr.point_clip_one
            else:
                bbox_convert_rectangle = False
        else:
            point_clip_one=False

        # Always convert rectangles for non-train split
        if extra_info and isinstance(extra_info, dict):
            split_tag = extra_info.get('split','').lower()
            if split_tag and split_tag != 'train':
                bbox_eval_mse = False
                bbox_convert_rectangle = True
                point_clip_one = True  # always clip for val/test
                point_evaluation_method = "convex_hull" # always use convex hull for val/test

        if bbox_eval_mse and not (predict_minmax or predict_chw):
            raise ValueError("bbox_evaluation_mse=True requires PredictMinMax data_source")

        res = robos_all.compute_score(
            solution_str,
            ground_truth,
            question=question,
            point_evaluation_method=point_evaluation_method,
            PredictMinMax=predict_minmax,
            PredictCHW=predict_chw,
            bbox_evaluation_mse=bbox_eval_mse,
            bbox_convert_rectangle=bbox_convert_rectangle,
            point_clip_one=point_clip_one,
        )

    # ------------------------------------------------------------------
    # RoboSpatial datasets with vision tool support
    # ------------------------------------------------------------------
    elif base_data_source in [
        "RoboSpatial/LLaVA-Vision",
        "RoboSpatial/Home-Vision",
        "BLINK/Spatial_Relation", # BLINK spatial relation dataset, all yes/no questions
    ]: # real vision tool support
        from . import robos_vision

        # Extract question from extra_info if available
        question = ""
        if extra_info and isinstance(extra_info, dict) and "question" in extra_info:
            question = extra_info["question"]
        else:
            # Assert that question should be present for RoboSpatial datasets
            assert extra_info is not None, f"extra_info is None for {data_source}, but question is required for task type detection"
            assert isinstance(extra_info, dict), f"extra_info is not a dict for {data_source}: {type(extra_info)}"
            assert "question" in extra_info, f"'question' field missing in extra_info for {data_source}. Available keys: {list(extra_info.keys())}"
        point_evaluation_method = "convex_hull"
        bbox_eval_mse = False
        bbox_convert_rectangle = False
        point_clip_one = False
        strict_point_format = False
        collapse_penalty = False
        if training_args and hasattr(training_args, 'trainer'):
            tr = training_args.trainer
            if hasattr(tr, 'point_evaluation_method'):
                point_evaluation_method = tr.point_evaluation_method
            if hasattr(tr, 'bbox_evaluation_mse'):
                bbox_eval_mse = tr.bbox_evaluation_mse
            if hasattr(tr,'point_clip_one'):
                point_clip_one = tr.point_clip_one
            if hasattr(tr,'strict_point_format'):
                strict_point_format = tr.strict_point_format
            if hasattr(tr,'collapse_penalty'):
                collapse_penalty = tr.collapse_penalty
            # NEW: format_score extraction
            if hasattr(tr, 'format_score'):
                format_score_val = float(getattr(tr, 'format_score'))
            else:
                format_score_val = 0.0
            # Hook: allow_last_response_fallback
            if hasattr(tr, 'allow_last_response_fallback'):
                from . import robos_vision as _rv
                _rv.set_allow_fallback(bool(getattr(tr, 'allow_last_response_fallback')))
            else:
                from . import robos_vision as _rv
                if base_data_source == "BLINK/Relative_Depth":
                    _rv.set_allow_fallback(True)
                else:
                    _rv.set_allow_fallback(False)

        # Override rectangle conversion for non-train split
        if extra_info and isinstance(extra_info, dict):
            split_tag = extra_info.get('split','').lower()
            if split_tag and split_tag != 'train':
                bbox_eval_mse = False
                bbox_convert_rectangle = True
                point_clip_one = True
                point_evaluation_method = "convex_hull" # always use convex hull for val/test
                strict_point_format = False

        if bbox_eval_mse and not (predict_minmax or predict_chw):
            raise ValueError("bbox_evaluation_mse=True requires PredictMinMax data_source")

        res = robos_vision.compute_score(
            solution_str,
            ground_truth,
            format_score=format_score_val,
            question=question,
            point_evaluation_method=point_evaluation_method,
            PredictMinMax=predict_minmax,
            PredictCHW=predict_chw,
            bbox_evaluation_mse=bbox_eval_mse,
            bbox_convert_rectangle=bbox_convert_rectangle,
            point_clip_one=point_clip_one,
            strict_point_format=strict_point_format,
            collapse_penalty=collapse_penalty,
        )

    elif base_data_source == "RefSpatial/LLaVA-Vision":
        from . import refspatial
        from . import robos_vision as _rv
        # Respect trainer.allow_last_response_fallback if available
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(False)

        q_type = extra_info.get('qa_type', '')
        if q_type == '':
            raise ValueError("qa_type is required for RefSpatial/LLaVA-Vision")

        res = refspatial.compute_score(solution_str, ground_truth, qa_type=q_type)

    # ------------------------------------------------------------------
    # RefSpatial-Bench datasets
    # ------------------------------------------------------------------
    elif base_data_source.startswith("RefSpatial-Bench"):
        from . import refspatial_bench
        from . import robos_vision as _rv
        # Respect trainer.allow_last_response_fallback if available
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)

        res = refspatial_bench.compute_score(solution_str, ground_truth)

    # ------------------------------------------------------------------
    # BOP-ASK-Bench datasets
    # ------------------------------------------------------------------
    elif base_data_source.startswith("BOP-ASK-Bench"):
        from . import bop_ask_bench
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(False)

        # Derive question type from data_source suffix: e.g. BOP-ASK-Bench-pose -> pose
        if "-" in base_data_source:
            q_type = base_data_source.split("-")[-1]
        else:
            raise ValueError("Unable to parse question_type from data_source; expected 'BOP-ASK-Bench-<type>'")
        collapse_penalty = False
        if training_args and hasattr(training_args,'trainer') and hasattr(training_args.trainer,'collapse_penalty'):
            collapse_penalty = bool(getattr(training_args.trainer,'collapse_penalty'))
        res = bop_ask_bench.compute_score(solution_str, ground_truth, question_type=q_type, collapse_penalty=collapse_penalty)

    elif base_data_source == "BLINK/Relative_Depth":
        from . import blink_relative_depth
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)

        res = blink_relative_depth.compute_score(solution_str, ground_truth)

    elif base_data_source == "CV-Bench/3D_Depth":
        from . import cvbench_3d_depth
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)

        res = cvbench_3d_depth.compute_score(solution_str, ground_truth)

    elif base_data_source == "CV-Bench/2D_Relation":
        from . import cvbench_2d_relation
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)

        res = cvbench_2d_relation.compute_score(solution_str, ground_truth)

    elif base_data_source == "SpatialBench/positional":
        from . import spatialbench_positional
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)

        res = spatialbench_positional.compute_score(solution_str, ground_truth)

    elif base_data_source.startswith("ERQA/"):
        from . import erqa_choice
        from . import robos_vision as _rv
        if training_args and hasattr(training_args, 'trainer') and hasattr(training_args.trainer, 'allow_last_response_fallback'):
            _rv.set_allow_fallback(bool(getattr(training_args.trainer, 'allow_last_response_fallback')))
        else:
            _rv.set_allow_fallback(True)
            
        res = erqa_choice.compute_score(solution_str, ground_truth)

    # ------------------------------------------------------------------
    # Single-turn tool-call RL datasets
    # ------------------------------------------------------------------
    elif base_data_source == "Tool-SingleTurn/RoboSpatial":
        from . import robos_tool_singleturn as _ts

        # Validate presence of required fields
        missing: list[str] = []
        if extra_info is None or not isinstance(extra_info, dict):
            missing.extend(["turn_type", "question_type", "ground_truth"])
        else:
            for k in ("turn_type", "question_type", "ground_truth"):
                if k not in extra_info:
                    missing.append(k)

        if missing:
            import sys, json

            sys.stderr.write(
                "[Tool-SingleTurn scorer] Missing required extra_info field(s): "
                + ", ".join(missing)
                + "\n  Provided extra_info: "
                + json.dumps(extra_info, default=str)[:400]
                + "\n"
            )
            sys.exit(1)

        # optional point-evaluation hyper-parameters
        pem = "convex_hull"
        pclip = False
        spf = False
        if training_args and hasattr(training_args, 'trainer'):
            tr = training_args.trainer
            if hasattr(tr, 'point_evaluation_method'):
                pem = tr.point_evaluation_method
            if hasattr(tr, 'point_clip_one'):
                pclip = tr.point_clip_one
            if hasattr(tr, 'strict_point_format'):
                spf = tr.strict_point_format

        # Override evaluation settings for validation / test split similar to vision datasets
        if extra_info and isinstance(extra_info, dict):
            split_tag = extra_info.get('split', '').lower()
            if split_tag and split_tag != 'train':
                pclip = True
                pem = "convex_hull"  # always use convex hull for non-train splits
                spf = False

        res = _ts.compute_score(
            solution_str,
            ground_truth,
            turn_type=extra_info["turn_type"],
            question_type=extra_info.get("question_type"),
            final_answer=extra_info.get("ground_truth"),
            point_evaluation_method=pem,
            point_clip_one=pclip,
            strict_point_format=spf,
        )

    elif base_data_source == "Tool-SingleTurn/BOPAsk":
        from . import bopask_tool_singleturn as _bt

        # Validate presence of required fields
        missing: list[str] = []
        if extra_info is None or not isinstance(extra_info, dict):
            missing.extend(["turn_type", "question_type", "ground_truth"])
        else:
            for k in ("turn_type", "question_type", "ground_truth"):
                if k not in extra_info:
                    missing.append(k)

        if missing:
            import sys, json

            sys.stderr.write(
                "[Tool-SingleTurn scorer] Missing required extra_info field(s): "
                + ", ".join(missing)
                + "\n  Provided extra_info: "
                + json.dumps(extra_info, default=str)[:400]
                + "\n"
            )
            sys.exit(1)
            
        res = _bt.compute_score(
            solution_str,
            ground_truth,
            turn_type=extra_info.get("turn_type","other"),
            question_type=extra_info.get("question_type"),
            final_answer=extra_info.get("ground_truth"),
        )

    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")

    if isinstance(res, dict):
        return res
    elif isinstance(res, int | float | bool):
        return float(res)
    else:
        return float(res[0])


@deprecated("verl.utils.reward_score.default_compute_score")
def _default_compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    memory_limit_mb=None,
    training_args=None,
):
    """
    Legacy function API to be deprecated. Please use `default_compute_score` instead.
    """
    return default_compute_score(
        data_source, solution_str, ground_truth, extra_info, sandbox_fusion_url, concurrent_semaphore, memory_limit_mb, training_args
    )


__all__ = ["default_compute_score"]
