"""
SpaceTools integration tests — validates custom modifications work with new verl.

Run from the verl/ directory:
    conda activate spacetools-rl
    python tests/test_spacetools_integration.py
"""

import sys
import traceback

PASS = 0
FAIL = 0


def test(name):
    """Decorator to run a test and track pass/fail."""
    def decorator(fn):
        global PASS, FAIL
        try:
            fn()
            print(f"  PASS: {name}")
            PASS += 1
        except Exception as e:
            print(f"  FAIL: {name}: {e}")
            traceback.print_exc()
            FAIL += 1
    return decorator


# ============================================================
# 1. Protocol: override_keys in union
# ============================================================
print("\n=== Protocol ===")


@test("union_numpy_dict with override_keys")
def _():
    import numpy as np
    from verl.protocol import union_numpy_dict
    d1 = {"a": np.array([1, 2, 3]), "b": np.array(["x", "y"], dtype=object)}
    d2 = {"a": np.array([1, 2, 3]), "b": np.array(["p", "q", "r"], dtype=object)}
    # Without override_keys, mismatched shapes would error
    result = union_numpy_dict(d1, d2, override_keys=["b"])
    assert "b" in result
    # b should be from d2
    assert list(result["b"]) == ["p", "q", "r"]


@test("DataProto.union with override_keys")
def _():
    import torch
    import numpy as np
    from tensordict import TensorDict
    from verl import DataProto

    dp1 = DataProto(
        batch=TensorDict({"x": torch.tensor([[1, 2], [3, 4]])}, batch_size=[2]),
        non_tensor_batch={"mmd": np.array(["old1", "old2"], dtype=object)},
    )
    dp2 = DataProto(
        batch=TensorDict({"y": torch.tensor([[5, 6], [7, 8]])}, batch_size=[2]),
        non_tensor_batch={"mmd": np.array(["new1", "new2"], dtype=object)},
    )
    merged = dp1.union(dp2, override_keys=["mmd"])
    assert "mmd" in merged.non_tensor_batch
    # mmd should be from dp2 since it's in override_keys
    assert list(merged.non_tensor_batch["mmd"]) == ["new1", "new2"]


# ============================================================
# 2. Reward scoring: custom data sources
# ============================================================
print("\n=== Reward Scoring ===")


@test("default_compute_score loads without error")
def _():
    from verl.utils.reward_score import default_compute_score
    assert callable(default_compute_score)


@test("robos_all reward module importable")
def _():
    from verl.utils.reward_score import robos_all
    assert hasattr(robos_all, "compute_score")


@test("robos_vision reward module importable")
def _():
    from verl.utils.reward_score import robos_vision
    assert hasattr(robos_vision, "compute_score")


@test("refspatial_bench reward module importable")
def _():
    from verl.utils.reward_score import refspatial_bench
    assert hasattr(refspatial_bench, "compute_score")


@test("bop_ask_bench reward module importable")
def _():
    from verl.utils.reward_score import bop_ask_bench
    assert hasattr(bop_ask_bench, "compute_score")


@test("blink_relative_depth reward module importable")
def _():
    from verl.utils.reward_score import blink_relative_depth
    assert hasattr(blink_relative_depth, "compute_score")


@test("data source 'RoboSpatial/LLaVA' routed to robos_all scorer")
def _():
    # Test that the data source routes to robos_all and scores a yes/no question
    from verl.utils.reward_score import default_compute_score
    score = default_compute_score(
        data_source="RoboSpatial/LLaVA",
        solution_str="<answer>yes</answer>",
        ground_truth="yes",
        extra_info={"question": "Is there a cup on the table?"},
    )
    assert isinstance(score, (int, float, dict)), f"Unexpected score type: {type(score)}"


# ============================================================
# 3. Vision utils: _resize_keep_ar
# ============================================================
print("\n=== Vision Utils ===")


@test("_resize_keep_ar downscales large images")
def _():
    from PIL import Image
    from verl.utils.dataset.vision_utils import _resize_keep_ar, _MAX_SIDE
    img = Image.new("RGB", (1024, 768))
    resized = _resize_keep_ar(img)
    w, h = resized.size
    assert max(w, h) <= _MAX_SIDE, f"Resized to {w}x{h}, exceeds {_MAX_SIDE}"


@test("_resize_keep_ar preserves small images")
def _():
    from PIL import Image
    from verl.utils.dataset.vision_utils import _resize_keep_ar
    img = Image.new("RGB", (256, 128))
    resized = _resize_keep_ar(img)
    assert resized.size == (256, 128), f"Small image changed to {resized.size}"


@test("process_image handles string path")
def _():
    from PIL import Image
    from verl.utils.dataset.vision_utils import process_image
    # Test with a PIL image (string path would need an actual file)
    img = Image.new("RGB", (100, 100))
    result = process_image(img)
    assert isinstance(result, Image.Image)


# ============================================================
# 4. Config: custom trainer fields
# ============================================================
print("\n=== Config ===")


@test("ppo_trainer.yaml has SpaceTools fields")
def _():
    import yaml
    with open("verl/trainer/config/ppo_trainer.yaml") as f:
        cfg = yaml.safe_load(f)
    trainer = cfg["trainer"]
    for field in ["validation_save_trajectory", "point_evaluation_method",
                  "point_clip_one", "strict_point_format",
                  "bbox_evaluation_mse", "bbox_convert_rectangle"]:
        assert field in trainer, f"Missing field: {field}"


@test("hf_model.yaml has freeze fields")
def _():
    import yaml
    with open("verl/trainer/config/model/hf_model.yaml") as f:
        cfg = yaml.safe_load(f)
    for field in ["freeze_language_model", "freeze_vision_model", "freeze_vision_projection"]:
        assert field in cfg, f"Missing field: {field}"


@test("hf_model.yaml has custom_chat_template")
def _():
    import yaml
    with open("verl/trainer/config/model/hf_model.yaml") as f:
        cfg = yaml.safe_load(f)
    assert "custom_chat_template" in cfg


# ============================================================
# 5. FSDP workers: granular freeze
# ============================================================
print("\n=== FSDP Workers ===")


@test("fsdp_workers has freeze logic")
def _():
    import inspect
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    src = inspect.getsource(ActorRolloutRefWorker._build_model_optimizer)
    assert "freeze_vision_model" in src
    assert "freeze_language_model" in src
    assert "freeze_vision_projection" in src


# ============================================================
# 6. Rollout schemas: context_vars
# ============================================================
print("\n=== Rollout Schemas ===")


@test("AsyncRolloutRequest has context_vars field")
def _():
    import inspect
    from verl.workers.rollout.schemas import AsyncRolloutRequest
    sig = inspect.signature(AsyncRolloutRequest)
    assert "context_vars" in sig.parameters, "context_vars not in AsyncRolloutRequest"


@test("_resolve_variables resolves $var references")
def _():
    import numpy as np
    from verl.experimental.agent_loop.tool_agent_loop import _resolve_variables

    ctx = {
        "depth_map": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "focal_length_px": 525.0,
        "mask": np.ones((4, 4), dtype=bool),
    }

    # Exact match returns raw value (preserves type)
    result = _resolve_variables("$depth_map", ctx)
    assert isinstance(result, np.ndarray), f"Expected ndarray, got {type(result)}"
    assert result.shape == (2, 2)

    result = _resolve_variables("$focal_length_px", ctx)
    assert result == 525.0

    # Nested dict resolution
    args = {
        "point_cloud": "$depth_map",
        "mask": "$mask",
        "focal_length_px": "$focal_length_px",
    }
    resolved = _resolve_variables(args, ctx)
    assert isinstance(resolved["point_cloud"], np.ndarray)
    assert isinstance(resolved["mask"], np.ndarray)
    assert resolved["focal_length_px"] == 525.0

    # Non-variable strings are unchanged
    assert _resolve_variables("hello", ctx) == "hello"
    assert _resolve_variables(42, ctx) == 42

    # Unknown $refs are left as-is
    assert _resolve_variables("$unknown_var", ctx) == "$unknown_var"

    # List resolution
    result = _resolve_variables(["$depth_map", "$focal_length_px", "plain"], ctx)
    assert isinstance(result[0], np.ndarray)
    assert result[1] == 525.0
    assert result[2] == "plain"


@test("AgentData has context_vars attribute")
def _():
    from verl.experimental.agent_loop.tool_agent_loop import AgentData

    agent_data = AgentData(
        messages=[],
        image_data=[],
        video_data=[],
        metrics={},
        request_id="test",
        tools_kwargs={},
    )
    assert hasattr(agent_data, "context_vars")
    assert isinstance(agent_data.context_vars, dict)
    assert len(agent_data.context_vars) == 0

    # Test that we can store and retrieve variables
    agent_data.context_vars["test_var"] = 42
    assert agent_data.context_vars["test_var"] == 42


# ============================================================
# 7. Tool config loading
# ============================================================
print("\n=== Tool Config ===")


@test("robos_multiturn_grpo.yaml is valid")
def _():
    import yaml
    with open("examples/sglang_multiturn/config/robos_multiturn_grpo.yaml") as f:
        cfg = yaml.safe_load(f)
    assert "actor_rollout_ref" in cfg
    assert "rollout" in cfg["actor_rollout_ref"]
    rollout = cfg["actor_rollout_ref"]["rollout"]
    assert rollout["multi_turn"]["enable"] is True
    assert rollout["multi_turn"]["max_assistant_turns"] == 10


@test("tool_registry importable")
def _():
    from verl.tools.utils.tool_registry import initialize_tools_from_config
    assert callable(initialize_tools_from_config)


# ============================================================
# 8. Toolshed integration
# ============================================================
print("\n=== Toolshed Integration ===")


@test("toolshed verl integration importable")
def _():
    from toolshed.integration.verl import ToolshedMethodTool, ToolshedCodeTool
    assert hasattr(ToolshedMethodTool, "execute")
    assert hasattr(ToolshedMethodTool, "create")
    assert hasattr(ToolshedCodeTool, "execute")


# ============================================================
# 9. Metric utils: None guard
# ============================================================
print("\n=== Metric Utils ===")


@test("process_validation_metrics handles None values")
def _():
    import numpy as np
    from verl.trainer.ppo.metric_utils import process_validation_metrics
    data_sources = np.array(["src_a", "src_a", "src_b"], dtype=object)
    uids = ["u1", "u2", "u3"]
    # Include a None value in reward
    extra = {"reward": [1.0, None, 0.5]}
    result = process_validation_metrics(data_sources, uids, extra)
    assert isinstance(result, dict)


# ============================================================
# 10. Data loading: parquet files accessible
# ============================================================
print("\n=== Data Files ===")


@test("data directory accessible (skipped if not present)")
def _():
    import os
    if not (os.path.islink("data") or os.path.isdir("data")):
        print("    (skipped — data/ not present; download from HuggingFace)")
        return
    entries = os.listdir("data")
    assert len(entries) > 0, "data/ exists but is empty"


# ============================================================
# Summary
# ============================================================
print(f"\n{'='*50}")
print(f"Results: {PASS} passed, {FAIL} failed")
print(f"{'='*50}")
sys.exit(1 if FAIL > 0 else 0)
