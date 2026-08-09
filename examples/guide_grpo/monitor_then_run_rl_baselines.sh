#!/usr/bin/env bash
# Wait for an existing verl PPO process, then run direct GRPO followed by
# continued GRPO from an exported SFT LoRA adapter.

set -euo pipefail

WORKSPACE_ROOT=${WORKSPACE_ROOT:-/workspace}
WATCH_PID=${WATCH_PID:-870170}
POLL_SECONDS=${POLL_SECONDS:-600}
DEVICES_PER_NODE=${DEVICES_PER_NODE:-4}
DIRECT_OUTPUT_ROOT=${DIRECT_OUTPUT_ROOT:-$WORKSPACE_ROOT/checkpoints/grpo_direct}
SFTRL_OUTPUT_ROOT=${SFTRL_OUTPUT_ROOT:-$WORKSPACE_ROOT/checkpoints/sftrl}
SFT_ADAPTER_PATH=${SFT_ADAPTER_PATH:-$WORKSPACE_ROOT/checkpoints/sft_export/lora_adapter}

: "${WANDB_API_KEY:?Export WANDB_API_KEY before starting this script}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export LORA_TARGETS=${LORA_TARGETS:-'["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]'}

mkdir -p "$WORKSPACE_ROOT/logs"
cd "$WORKSPACE_ROOT"

while kill -0 "$WATCH_PID" 2>/dev/null; do
    if [ -r "/proc/$WATCH_PID/cmdline" ]; then
        watched_command=$(tr '\0' ' ' < "/proc/$WATCH_PID/cmdline")
        if [[ "$watched_command" != *"verl.trainer.main_ppo"* ]]; then
            echo "PID $WATCH_PID no longer belongs to verl.trainer.main_ppo; continuing."
            break
        fi
    fi
    echo "Waiting for PID $WATCH_PID to finish..."
    sleep "$POLL_SECONDS"
done

echo "Starting direct GRPO."
if bash examples/guide_grpo/run_qwen3_8b_math_grpo_lora.sh \
    "$DEVICES_PER_NODE" "$DIRECT_OUTPUT_ROOT" \
    > "$WORKSPACE_ROOT/logs/trainRL.log" 2>&1; then
    direct_status=0
else
    direct_status=$?
    echo "Direct GRPO exited abnormally with status $direct_status; continuing to SFT-RL." >&2
fi

if [ ! -f "$SFT_ADAPTER_PATH/adapter_config.json" ] || \
   [ ! -f "$SFT_ADAPTER_PATH/adapter_model.safetensors" ]; then
    echo "SFT LoRA adapter is incomplete: $SFT_ADAPTER_PATH" >&2
    exit 1
fi

echo "Direct GRPO finished with status $direct_status; starting RL from SFT adapter $SFT_ADAPTER_PATH."
export SFT_ADAPTER_PATH
bash examples/guide_grpo/run_qwen3_8b_math_sft_then_grpo_lora.sh \
    "$DEVICES_PER_NODE" "$SFTRL_OUTPUT_ROOT" \
    > "$WORKSPACE_ROOT/logs/trainsftrl.log" 2>&1

echo "All queued training jobs finished."
