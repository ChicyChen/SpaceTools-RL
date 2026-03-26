# Toolshed Integration with verl

This directory contains scripts and configs for integrating Toolshed tools with verl RL training.

## SpaceTools Scripts

| Script | Description |
|---|---|
| `run_rl.sh` | GRPO RL training with live tool execution (V1 or V2) |
| `run_rl_roborefer.sh` | Roborefer-only RL training (standalone, resumable) |
| `run_eval.sh` | Evaluation on paper benchmarks (9 benchmarks) |
| `generate_toolshed_config.py` | Auto-generate tool config from live Toolshed actors |

## Tool Configs

| Config | Tools | Description |
|---|---|---|
| `toolshed_v1_config.yaml` | 11 | Reasoning only (no robot tools) |
| `toolshed_v2_config.yaml` | 17 | Full pipeline (includes robot tools) |

See the [repo README](../../README.md) for full documentation on RL training and evaluation.

## How It Works

### Tool Config Generation

At runtime, `generate_toolshed_config.py` queries live Toolshed actors via Ray to produce a YAML config with current routing info and tool schemas:

```bash
python examples/toolshed/generate_toolshed_config.py \
    --output config.yaml --use-image-by-index
```

### Integration Approaches

**1. Dynamic Config Generation (Recommended)**

Start Toolshed, generate config from live actors, pass to training:

```python
from toolshed import start_toolkit
tool_configs = {
    'calculator': {'num_actors': 2, 'conda_env': None, 'resources': {}},
}
start_toolkit(tool_configs, router_name='toolshed_router', namespace='toolshed')
```

```bash
python examples/toolshed/generate_toolshed_config.py \
    --output tool_config.yaml

python3 -m verl.trainer.main_ppo \
    --config-path=examples/sglang_multiturn/config \
    --config-name=robos_multiturn_grpo \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=tool_config.yaml
```

**2. Direct Tool Access**

Query running Toolshed tools programmatically:

```python
import ray
from toolshed import get_toolkit

toolkit = get_toolkit(router_name="toolshed_router", namespace="toolshed")
result = toolkit.calculator.add(a=5, b=3)
```

## SLURM Wall-Time Resubmission

RL training with full tools typically takes 8-12 hours (~86 steps at ~5-7 min/step), which often exceeds SLURM wall-time limits. The script supports automatic resume: resubmit the same job and it picks up from the latest checkpoint in `OUTPUT_DIR`.

**Setup:** Create a SLURM wrapper script (e.g., `my_job.sh`):

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=04:00:00

eval "$(conda shell.bash hook)"
conda activate spacetools-rl
cd /path/to/SpaceTools-RL

export VERSION=v2
export OUTPUT_DIR=/path/to/experiment_dir
export SFT_CHECKPOINT=/path/to/sft_checkpoint
export ROBOREFER_MODEL=/path/to/RoboRefer-8B-SFT
export DEPTH_CHECKPOINT=/path/to/depth_pro.pt

source examples/toolshed/run_rl.sh
```

**Key points:**
- `run_rl.sh` auto-resumes from the latest checkpoint in `OUTPUT_DIR` — no manual step tracking needed
- Set `SAVE_FREQ` (default 5) to control checkpoint frequency. More frequent saves reduce wasted work on wall-time kills but increase I/O
- Resubmit the same wrapper script after a wall-time kill to continue training

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   verl Training │    │   Router Actor   │    │   Tool Actors   │
│                 │    │                  │    │                 │
│  ┌─────────────┐│    │  Cached schemas  │    │  RoboRefer      │
│  │     LLM     ││    │  Route calls     │    │  VLM (Molmo)    │
│  │  Tool Calls ││◄───┤  Load balance    │◄───┤  SAM2, Depth    │
│  └─────────────┘│    │                  │    │  BBox, GraspGen  │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```
