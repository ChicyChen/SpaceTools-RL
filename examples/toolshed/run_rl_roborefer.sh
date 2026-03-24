#!/bin/bash
# =============================================================================
# Roborefer-only RL training (resumable)
#
# Trains with roborefer detect_one only on refspatial + robospatial data.
# Uses base Qwen model (not SFT checkpoint).
# Automatically resumes from latest checkpoint if OUTPUT_DIR has existing steps.
#
# Required environment variables:
#   ROBOREFER_MODEL   — path to RoboRefer-8B-SFT model
#
# Optional environment variables:
#   BASE_MODEL        — base VLM (default: Qwen/Qwen2.5-VL-3B-Instruct)
#   OUTPUT_DIR        — checkpoint output dir (default: experiments/rl_roborefer_output)
#   VAL_DIR           — validation output dir (default: experiments/rl_roborefer_val)
#   NUM_GPUS          — total GPUs (default: 8)
#   TRAIN_GPUS        — GPUs for training (default: 4)
#   TOTAL_EPOCHS      — training epochs (default: 15)
#
# Usage:
#   bash run_rl_roborefer_only.sh
# =============================================================================

set -euxo pipefail
ulimit -n 65535

: "${ROBOREFER_MODEL:?Set ROBOREFER_MODEL to path of RoboRefer-8B-SFT model}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_DIR="$(cd "$VERL_DIR/.." && pwd)"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}"
NUM_GPUS="${NUM_GPUS:-8}"
TRAIN_GPUS="${TRAIN_GPUS:-4}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-15}"

RL_OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/experiments/rl_roborefer_output}"
VAL_OUTPUT_DIR="${VAL_DIR:-$REPO_DIR/experiments/rl_roborefer_val}"

set +u; conda activate spacetools-rl; set -u

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:${CONDA_PREFIX}/lib/python3.11/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export HYDRA_FULL_ERROR=1
export HF_HUB_HTTP_TIMEOUT=60

TOOLSHED_PID=""
cleanup() {
    echo "Cleaning up..."
    [ -n "$TOOLSHED_PID" ] && kill $TOOLSHED_PID 2>/dev/null && wait $TOOLSHED_PID 2>/dev/null
    ray stop --force 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM EXIT

mkdir -p "$RL_OUTPUT_DIR" "$VAL_OUTPUT_DIR"

if ls "$RL_OUTPUT_DIR"/global_step_* 1>/dev/null 2>&1; then
    LATEST=$(ls -d "$RL_OUTPUT_DIR"/global_step_* | sort -t_ -k3 -n | tail -1)
    STEP=$(echo "$LATEST" | grep -oP 'global_step_\K\d+')
    echo "=== RESUMING from step $STEP ==="
else
    echo "=== STARTING FROM SCRATCH ==="
fi

# Download RL data from HuggingFace
DATA_DIR="$RL_OUTPUT_DIR/data"
if [[ ! -d "$DATA_DIR" ]]; then
    python3 - "$RL_OUTPUT_DIR" <<'DL_PY'
import sys, os
from huggingface_hub import snapshot_download
exp_dir = sys.argv[1]
snapshot_download("siyich/spacetools-rlpointtools", repo_type="dataset",
    cache_dir=os.path.join(exp_dir, "hf_cache"), local_dir=os.path.join(exp_dir, "data"))
snapshot_download("siyich/spacetools-eval-benchmarks", repo_type="dataset",
    cache_dir=os.path.join(exp_dir, "hf_cache"), local_dir=os.path.join(exp_dir, "eval_data"))
print("Downloaded RL + eval data")
DL_PY
fi

TRAIN_PARQ="$DATA_DIR/data/train.parquet"
VAL_PARQ="$RL_OUTPUT_DIR/eval_data/robospatial_home_multiturn/test.parquet"

# Start Ray + Toolshed (roborefer only)
ray stop --force 2>/dev/null || true; sleep 5
ray start --head --num-gpus="$NUM_GPUS" --port=6379 2>&1 | tail -3
export RAY_ADDRESS="127.0.0.1:6379"

python3 - "$ROBOREFER_MODEL" <<'TOOLSHED_PY' &
import ray, time, sys
ray.init(address="auto")
from toolshed import start_toolkit
TOOL_CONFIGS = {
    'roborefer': {
        'num_actors': 4, 'resources': {'num_gpus': 1.0},
        'conda_env': 'spacetools-tool-roborefer', 'timeout': 600,
        'args': {
            'model_path': sys.argv[1],
            'no_output_image': True, 'no_output_vars': False,
            'exclude_methods': ['general_query', 'detect_multiple'],
            'exclude_behavior': 'error',
        },
    },
}
print("Launching roborefer-only toolshed...", flush=True)
router = start_toolkit(TOOL_CONFIGS, detached=False, dashboard=False)
while True: time.sleep(60)
TOOLSHED_PY
TOOLSHED_PID=$!; sleep 90

TOOL_YAML="$RL_OUTPUT_DIR/toolshed_config.yaml"
python "$SCRIPT_DIR/generate_toolshed_config.py" --output "$TOOL_YAML" --use-image-by-index

CONFIG_PATH="$VERL_DIR/examples/sglang_multiturn/config"
cd "$VERL_DIR"

python3 -m verl.trainer.main_ppo \
    --config-path="$CONFIG_PATH" --config-name='robos_multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.freeze_vision_model=true \
    actor_rollout_ref.model.path="$BASE_MODEL" \
    +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2 \
    data.train_batch_size=32 data.max_prompt_length=8192 data.max_response_length=4096 \
    data.filter_overlong_prompts=False data.truncation='error' data.return_raw_chat=True \
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=1e-3 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=8 actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_YAML" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False trainer.critic_warmup=0 trainer.logger='["console"]' \
    trainer.project_name="rl_roborefer_only" trainer.experiment_name="roborefer" \
    trainer.n_gpus_per_node="$TRAIN_GPUS" trainer.nnodes=1 \
    trainer.save_freq=5 trainer.test_freq=5 trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.allow_last_response_fallback=true \
    trainer.default_local_dir="$RL_OUTPUT_DIR" trainer.validation_data_dir="$VAL_OUTPUT_DIR" \
    data.train_files="[$TRAIN_PARQ]" data.val_files="$VAL_PARQ" "$@"

echo "=== RL ROBOREFER TRAINING COMPLETE ==="
