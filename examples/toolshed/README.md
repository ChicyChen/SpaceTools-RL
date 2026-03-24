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
