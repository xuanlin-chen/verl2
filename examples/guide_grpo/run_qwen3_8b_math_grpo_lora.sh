#!/usr/bin/env bash
# Direct MATH GRPO | LoRA | FSDP
#
# Trains a fresh LoRA adapter directly with GRPO on MATH.
#
# Usage:
#   bash examples/guide_grpo/run_qwen3_8b_math_grpo_lora.sh 8 /tmp/qwen3-math-grpo

set -xeuo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <devices_per_node> <output_root>" >&2
    exit 1
fi

devices_per_node=$1
output_root=$2

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
MATH_TRAIN_FILE=${MATH_TRAIN_FILE:-$HOME/data/math/train.parquet}
MATH_TEST_FILE=${MATH_TEST_FILE:-$HOME/data/math/test.parquet}

if [ ! -f "$MATH_TRAIN_FILE" ] || [ ! -f "$MATH_TEST_FILE" ]; then
    echo "MATH parquet files are missing. Run examples/data_preprocess/math_dataset.py first." >&2
    exit 1
fi

DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
case "$INFER_BACKEND" in
    vllm | sglang) ;;
    *)
        echo "Direct GRPO rollout supports INFER_BACKEND=vllm or sglang." >&2
        exit 1
        ;;
esac

############################ LoRA ###################################
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-16}
LORA_TARGETS=${LORA_TARGETS:-all-linear}

############################ RL stage ################################
NNODES=${NNODES:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-256}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}

ACTOR_LR=${ACTOR_LR:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.001}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}
ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-True}
ROLLOUT_CALCULATE_LOG_PROBS=${ROLLOUT_CALCULATE_LOG_PROBS:-False}

ROLLOUT_TP=${ROLLOUT_TP:-}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-}
ROLLOUT_N=${ROLLOUT_N:-4}
VAL_N=${VAL_N:-1}
VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-500}
SP_SIZE=${SP_SIZE:-1}

RL_EPOCHS=${RL_EPOCHS:-15}
RL_TOTAL_STEPS=${RL_TOTAL_STEPS:-100}
RL_MAX_CKPTS=${RL_MAX_CKPTS:-2}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-10}
RL_PROJECT_NAME=${RL_PROJECT_NAME:-guide}
RL_EXPERIMENT_NAME=${RL_EXPERIMENT_NAME:-math-grpo-lora}
RL_CKPT_DIR="$output_root/rl"

EXTRA=()
case "$DEVICE" in
    gpu)
        actor_param_offload=False
        actor_optimizer_offload=False
        ROLLOUT_TP=${ROLLOUT_TP:-2}
        ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}
        ;;
    npu)
        export HCCL_CONNECT_TIMEOUT=1500
        export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
        export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
        export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
        actor_param_offload=True
        actor_optimizer_offload=True
        ROLLOUT_TP=${ROLLOUT_TP:-4}
        ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.3}
        EXTRA+=(
            actor_rollout_ref.actor.use_torch_compile=False
            "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$SP_SIZE"
            "actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=$SP_SIZE"
            actor_rollout_ref.rollout.enable_chunked_prefill=False
            actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
        )
        ;;
    *)
        echo "DEVICE must be gpu or npu, got: $DEVICE" >&2
        exit 1
        ;;
esac

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$MATH_TRAIN_FILE"
    data.val_files="$MATH_TEST_FILE"
    data.val_max_samples="$VAL_MAX_SAMPLES"
    data.seed=42
    data.validation_shuffle=False
    data.train_batch_size="$TRAIN_BATCH_SIZE"
    data.max_prompt_length="$MAX_PROMPT_LENGTH"
    data.max_response_length="$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.truncation=error
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.lora_rank="$LORA_RANK"
    actor_rollout_ref.model.lora_alpha="$LORA_ALPHA"
    actor_rollout_ref.model.target_modules="$LORA_TARGETS"
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr="$ACTOR_LR"
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU"
    actor_rollout_ref.actor.use_kl_loss="$ACTOR_USE_KL_LOSS"
    actor_rollout_ref.actor.kl_loss_coef="$KL_LOSS_COEF"
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff="$ENTROPY_COEFF"
    actor_rollout_ref.actor.fsdp_config.param_offload="$actor_param_offload"
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$actor_optimizer_offload"
)

ROLLOUT=(
    actor_rollout_ref.rollout.name="$INFER_BACKEND"
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP"
    actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEM_UTIL"
    actor_rollout_ref.rollout.n="$ROLLOUT_N"
    actor_rollout_ref.rollout.calculate_log_probs="$ROLLOUT_CALCULATE_LOG_PROBS"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU"
    actor_rollout_ref.rollout.val_kwargs.n="$VAL_N"
    actor_rollout_ref.rollout.val_kwargs.do_sample=False
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0
)

REF=(
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN_PER_GPU"
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console","wandb"]'
    trainer.project_name="$RL_PROJECT_NAME"
    trainer.experiment_name="$RL_EXPERIMENT_NAME"
    trainer.default_local_dir="$RL_CKPT_DIR"
    trainer.n_gpus_per_node="$devices_per_node"
    trainer.nnodes="$NNODES"
    trainer.save_freq="$SAVE_FREQ"
    trainer.test_freq="$TEST_FREQ"
    trainer.val_before_train=True
    trainer.total_epochs="$RL_EPOCHS"
    trainer.total_training_steps="$RL_TOTAL_STEPS"
    trainer.max_actor_ckpt_to_keep="$RL_MAX_CKPTS"
    trainer.max_critic_ckpt_to_keep="$RL_MAX_CKPTS"
)

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}"
