#!/usr/bin/env bash
# Fair direct-RL baseline: full-parameter GRPO without SFT or guide.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export LORA_RANK=0
export ACTOR_USE_KL_LOSS=False
export ROLLOUT_CALCULATE_LOG_PROBS=True
export RL_EXPERIMENT_NAME=${RL_EXPERIMENT_NAME:-math-grpo-full}

exec bash "$script_dir/run_qwen3_8b_math_grpo_lora.sh" "$@"
