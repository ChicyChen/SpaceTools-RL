#!/bin/bash
# =============================================================================
# SpaceTools RL Training (GRPO with multi-turn tool interaction)
#
# Takes an SFT checkpoint and trains with live Toolshed tool execution.
# Data is downloaded automatically from HuggingFace.
#
# Versions:
#   v1  — 7 tool types (no robot): roborefer, vlm, sam2, depth_estimator,
#          bounding_box, vision_ops, grasp_generator
#   v2  — 8 tool types (V1 + mock_robot)
#
# Required environment variables:
#   SFT_CHECKPOINT    — path to SFT checkpoint directory
#   ROBOREFER_MODEL   — path to RoboRefer-8B-SFT model
#   DEPTH_CHECKPOINT  — path to depth_pro.pt checkpoint
#
# Optional environment variables:
#   VERSION           — v1 or v2 (default: v1)
#   OUTPUT_DIR        — experiment output dir
#   NUM_GPUS          — total GPUs available (default: 8)
#   TRAIN_GPUS        — GPUs for training (default: 6, rest used by tools)
#
# Usage:
#   SFT_CHECKPOINT=/path/to/sft_checkpoint \
#   ROBOREFER_MODEL=/path/to/RoboRefer-8B-SFT \
#   DEPTH_CHECKPOINT=/path/to/depth_pro.pt \
#       bash examples/toolshed/run_rl.sh
# =============================================================================

set -euxo pipefail

: "${SFT_CHECKPOINT:?Set SFT_CHECKPOINT to path of SFT checkpoint directory}"
: "${ROBOREFER_MODEL:?Set ROBOREFER_MODEL to path of RoboRefer-8B-SFT model}"
: "${DEPTH_CHECKPOINT:?Set DEPTH_CHECKPOINT to path of depth_pro.pt}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_DIR="$(cd "$VERL_DIR/.." && pwd)"

VERSION="${VERSION:-v1}"
NUM_GPUS="${NUM_GPUS:-8}"
TRAIN_GPUS="${TRAIN_GPUS:-6}"

if [[ "$VERSION" == "v1" ]]; then
    TOOL_CONFIG="$SCRIPT_DIR/toolshed_v1_config.yaml"
    HF_RL_DATASET="siyich/spacetools-rlfulltools"
elif [[ "$VERSION" == "v2" ]]; then
    TOOL_CONFIG="$SCRIPT_DIR/toolshed_v2_config.yaml"
    HF_RL_DATASET="siyich/spacetools-rlfulltools"
else
    echo "Unknown VERSION: $VERSION (use v1 or v2)"; exit 1
fi

EXPERIMENT_DIR="${OUTPUT_DIR:-$REPO_DIR/experiments/rl_${VERSION}_$(date +%Y%m%d_%H%M%S)}"
RL_OUTPUT_DIR="$EXPERIMENT_DIR/rl_output"
VAL_OUTPUT_DIR="$EXPERIMENT_DIR/val_outputs"
HF_CACHE_DIR="$EXPERIMENT_DIR/hf_cache"

set +u; conda activate spacetools-rl; set -u

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:${CONDA_PREFIX}/lib/python3.11/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export HYDRA_FULL_ERROR=1

TOOLSHED_PID=""
cleanup() {
    echo "Cleaning up..."
    [ -n "$TOOLSHED_PID" ] && kill $TOOLSHED_PID 2>/dev/null && wait $TOOLSHED_PID 2>/dev/null
    ray stop --force 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM EXIT

mkdir -p "$EXPERIMENT_DIR" "$RL_OUTPUT_DIR" "$VAL_OUTPUT_DIR" "$HF_CACHE_DIR"
echo "=== SpaceTools RL Training ==="
echo "Version:        $VERSION"
echo "SFT checkpoint: $SFT_CHECKPOINT"
echo "Output:         $EXPERIMENT_DIR"

cp "$TOOL_CONFIG" "$EXPERIMENT_DIR/tool_config.yaml"

# =============================================================================
# Start Ray + Toolshed
# =============================================================================
echo "=== Starting Ray + Toolshed ==="

ray stop --force 2>/dev/null || true; sleep 5
ray start --head --num-gpus="$NUM_GPUS" --port=6379 2>&1 | tail -3
export RAY_ADDRESS="127.0.0.1:6379"

if [[ "$VERSION" == "v1" ]]; then
    # V1: 7 tool types (no robot)
    python3 - "$ROBOREFER_MODEL" "$DEPTH_CHECKPOINT" <<'TOOLSHED_PY' &
import ray, time, sys
ray.init(address="auto")
from toolshed import start_toolkit
roborefer_model, depth_checkpoint = sys.argv[1], sys.argv[2]
TOOL_CONFIGS = {
    'roborefer': {'num_actors': 1, 'resources': {'num_gpus': 0.6}, 'conda_env': 'spacetools-tool-roborefer', 'timeout': 600,
        'args': {'model_path': roborefer_model, 'no_output_image': True, 'no_output_vars': False, 'exclude_methods': ['general_query'], 'exclude_behavior': 'error'}},
    'vlm': {'num_actors': 1, 'resources': {'num_gpus': 0.6}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False, 'model_name': 'allenai/Molmo-7B-D-0924', 'dtype': 'float16', 'exclude_methods': ['general_query'], 'exclude_behavior': 'error'}},
    'sam2': {'num_actors': 1, 'resources': {'num_gpus': 0.2}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
    'depth_estimator': {'num_actors': 1, 'resources': {'num_gpus': 0.2}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'checkpoint_path': depth_checkpoint, 'no_output_image': True, 'no_output_vars': False}},
    'bounding_box': {'num_actors': 1, 'resources': {'num_gpus': 0.1}, 'conda_env': 'spacetools-tool-bbox', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
    'vision_ops': {'num_actors': 1, 'resources': {'num_gpus': 0}, 'conda_env': 'spacetools-tool-bbox', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False, 'exclude_methods': ['mask_crop', 'point_crop', 'project_2d_points_to_3d', 'project_3d_points_to_2d', 'draw_polygon'], 'exclude_behavior': 'error'}},
    'grasp_generator': {'num_actors': 1, 'resources': {'num_gpus': 0.1}, 'conda_env': 'spacetools-tool-graspgen', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
}
print(f"Launching {len(TOOL_CONFIGS)} tool types (V1, no robot)...", flush=True)
router = start_toolkit(TOOL_CONFIGS, detached=False, dashboard=False)
while True: time.sleep(60)
TOOLSHED_PY
else
    # V2: 8 tool types (V1 + mock_robot)
    python3 - "$ROBOREFER_MODEL" "$DEPTH_CHECKPOINT" <<'TOOLSHED_PY' &
import ray, time, sys
ray.init(address="auto")
from toolshed import start_toolkit
roborefer_model, depth_checkpoint = sys.argv[1], sys.argv[2]
TOOL_CONFIGS = {
    'roborefer': {'num_actors': 1, 'resources': {'num_gpus': 0.6}, 'conda_env': 'spacetools-tool-roborefer', 'timeout': 600,
        'args': {'model_path': roborefer_model, 'no_output_image': True, 'no_output_vars': False, 'exclude_methods': ['general_query'], 'exclude_behavior': 'error'}},
    'vlm': {'num_actors': 1, 'resources': {'num_gpus': 0.6}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False, 'model_name': 'allenai/Molmo-7B-D-0924', 'dtype': 'float16', 'exclude_methods': ['general_query'], 'exclude_behavior': 'error'}},
    'sam2': {'num_actors': 1, 'resources': {'num_gpus': 0.2}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
    'depth_estimator': {'num_actors': 1, 'resources': {'num_gpus': 0.2}, 'conda_env': 'spacetools-tool-vlm', 'timeout': 600,
        'args': {'checkpoint_path': depth_checkpoint, 'no_output_image': True, 'no_output_vars': False}},
    'bounding_box': {'num_actors': 1, 'resources': {'num_gpus': 0.1}, 'conda_env': 'spacetools-tool-bbox', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
    'vision_ops': {'num_actors': 1, 'resources': {'num_gpus': 0}, 'conda_env': 'spacetools-tool-bbox', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False, 'exclude_methods': ['mask_crop', 'point_crop', 'project_2d_points_to_3d', 'project_3d_points_to_2d', 'draw_polygon'], 'exclude_behavior': 'error'}},
    'grasp_generator': {'num_actors': 1, 'resources': {'num_gpus': 0.1}, 'conda_env': 'spacetools-tool-graspgen', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
    'mock_robot': {'num_actors': 1, 'resources': {'num_gpus': 0}, 'conda_env': 'spacetools-tool-bbox', 'timeout': 600,
        'args': {'no_output_image': True, 'no_output_vars': False}},
}
print(f"Launching {len(TOOL_CONFIGS)} tool types (V2, with mock_robot)...", flush=True)
router = start_toolkit(TOOL_CONFIGS, detached=False, dashboard=False)
while True: time.sleep(60)
TOOLSHED_PY
fi

TOOLSHED_PID=$!
echo "Toolshed PID: $TOOLSHED_PID"
sleep 120

RL_TOOL_YAML="$EXPERIMENT_DIR/rl_toolshed_config.yaml"
python "$SCRIPT_DIR/generate_toolshed_config.py" \
    --output "$RL_TOOL_YAML" \
    --use-image-by-index

# =============================================================================
# Download data from HuggingFace
# =============================================================================
echo "=== Downloading RL + eval data ==="

python3 - "$HF_CACHE_DIR" "$EXPERIMENT_DIR" "$HF_RL_DATASET" <<'DL_PY'
import sys, os
from huggingface_hub import snapshot_download
cache_dir, exp_dir, rl_dataset = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(rl_dataset, repo_type="dataset",
    cache_dir=cache_dir, local_dir=os.path.join(exp_dir, "rl_data"))
snapshot_download("siyich/spacetools-eval-benchmarks", repo_type="dataset",
    cache_dir=cache_dir, local_dir=os.path.join(exp_dir, "eval_data"))
print("Downloaded RL + eval data")
DL_PY

RL_PARQUET="$EXPERIMENT_DIR/rl_data/data/train.parquet"
VAL_PARQ="$EXPERIMENT_DIR/eval_data/robospatial_home_multiturn/test.parquet"
CONFIG_PATH="$VERL_DIR/examples/sglang_multiturn/config"

# =============================================================================
# RL training
# =============================================================================
echo "=== Starting RL training ==="
cd "$VERL_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" \
    --config-name='robos_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.freeze_vision_model=true \
    actor_rollout_ref.model.path="$SFT_CHECKPOINT" \
    +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
    data.train_batch_size=12 \
    data.max_prompt_length=8192 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=False \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=12 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=8 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$RL_TOOL_YAML" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name="spacetools_rl_${VERSION}" \
    trainer.experiment_name="rl_${VERSION}" \
    trainer.n_gpus_per_node="$TRAIN_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=1 \
    trainer.allow_last_response_fallback=true \
    trainer.default_local_dir="$RL_OUTPUT_DIR" \
    trainer.validation_data_dir="$VAL_OUTPUT_DIR" \
    data.train_files="[$RL_PARQUET]" \
    data.val_files="$VAL_PARQ" \
    "$@"

echo ""
echo "=== RL TRAINING COMPLETE ==="
echo "Output:         $RL_OUTPUT_DIR"
echo "Val outputs:    $VAL_OUTPUT_DIR"
echo ""
echo "Next step: evaluate with:"
echo "  bash examples/toolshed/run_eval.sh $RL_OUTPUT_DIR/global_step_XXX"
