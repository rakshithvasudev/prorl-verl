#!/usr/bin/env bash
set -xeuo pipefail

# ProRL (Prolonged Reinforcement Learning) Training Script
# Based on the paper: "ProRL: Prolonged Reinforcement Learning"
# Target: Nemotron-Research-Reasoning-Qwen-1.5B equivalent

project_name='ProRL-verl'
exp_name='ProRL-Qwen-1.5B-Multi-Domain'

# Model and data paths
MODEL_PATH=${MODEL_PATH:-"${HOME}/models/deepseek-r1-distill-qwen-1.5b"}
DATA_HOME=${DATA_HOME:-"${HOME}/data/prorl"}

# Training datasets (ProRL multi-domain)
MATH_TRAIN="${DATA_HOME}/math/deepscaler-40k.parquet"
CODE_TRAIN="${DATA_HOME}/code/eurus-24k.parquet" 
STEM_TRAIN="${DATA_HOME}/stem/scp-25k.parquet"
LOGIC_TRAIN="${DATA_HOME}/logic/reasoning-gym-37k.parquet"
INSTRUCT_TRAIN="${DATA_HOME}/instruct/llama-nemotron-10k.parquet"

# Validation datasets
MATH_VAL="${DATA_HOME}/math/aime-2024.parquet"
CODE_VAL="${DATA_HOME}/code/codeforces.parquet"
STEM_VAL="${DATA_HOME}/stem/gpqa-diamond.parquet"
LOGIC_VAL="${DATA_HOME}/logic/reasoning-gym-val.parquet"
INSTRUCT_VAL="${DATA_HOME}/instruct/ifeval.parquet"

train_files="['${MATH_TRAIN}', '${CODE_TRAIN}', '${STEM_TRAIN}', '${LOGIC_TRAIN}', '${INSTRUCT_TRAIN}']"
val_files="['${MATH_VAL}', '${CODE_VAL}', '${STEM_VAL}', '${LOGIC_VAL}', '${INSTRUCT_VAL}']"

# ProRL hyperparameters (exact from paper)
max_prompt_length=2048
max_response_length=8096  # Exact paper value, will be increased to 16k in final ~200 steps
train_batch_size=256
gen_batch_size=768
mini_batch_size=64
n_resp_per_prompt=16  # Will be increased to 32 during training

# ProRL-specific settings
temperature=1.2  # High temperature for exploration
clip_ratio_low=0.2
clip_ratio_high=0.4  # Higher for clip-higher
ref_reset_freq=500
validation_freq=50
kl_coef=0.001
lr=2e-6

# Ray configuration
RAY_ADDRESS=${RAY_ADDRESS:-"auto"}
NNODES=${NNODES:-4}  # 4x8 H100 nodes like paper
GPUS_PER_NODE=${GPUS_PER_NODE:-8}

# Checkpointing
CKPTS_DIR=${CKPTS_DIR:-"${HOME}/checkpoints/prorl/${exp_name}"}
mkdir -p "${CKPTS_DIR}"

echo "=================================================="
echo "ProRL Training Configuration"
echo "=================================================="
echo "Project: ${project_name}"
echo "Experiment: ${exp_name}"
echo "Model: ${MODEL_PATH}"
echo "Nodes: ${NNODES}x${GPUS_PER_NODE} GPUs"
echo "Batch size: ${train_batch_size} (gen: ${gen_batch_size})"
echo "Response length: ${max_response_length} -> 16384"
echo "Temperature: ${temperature}"
echo "Reference reset freq: ${ref_reset_freq}"
echo "Validation freq: ${validation_freq}"
echo "Checkpoints: ${CKPTS_DIR}"
echo "=================================================="

# Run ProRL training
python3 -m recipe.prolonged_grpo.main_prolonged_grpo \
    --config-path=./config \
    --config-name=prolonged_grpo_trainer \
    data.train_files="${train_files}" \
    data.val_files="${val_files}" \
    data.prompt_key=prompt \
    data.reward_fn_key=data_source \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_batch_size} \
    data.gen_batch_size=${gen_batch_size} \
    data.truncation='left' \
    data.historical_tracking=True \
    data.filter_accuracy=True \
    data.accuracy_lower_bound=0.0 \
    data.accuracy_upper_bound=1.0 \
    \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=acc \
    algorithm.filter_groups.max_num_gen_batches=10 \
    algorithm.prolonged_training.enable=True \
    algorithm.prolonged_training.ref_reset_freq=${ref_reset_freq} \
    algorithm.prolonged_training.validation_freq=${validation_freq} \
    algorithm.prolonged_training.context_window_schedule.initial=8096 \
    algorithm.prolonged_training.context_window_schedule.final=16384 \
    algorithm.prolonged_training.context_window_schedule.switch_at_step=1800 \
    algorithm.prolonged_training.rollout_schedule.initial_n=16 \
    algorithm.prolonged_training.rollout_schedule.max_n=32 \
    algorithm.prolonged_training.rollout_schedule.increase_at_step=1000 \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=3.0 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${kl_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.loss_agg_mode="token-mean" \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.optim.optimizer=adamw \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.prolonged_training.enable_ref_reset=True \
    actor_rollout_ref.actor.prolonged_training.reset_optimizer_on_ref_reset=True \
    \
    actor_rollout_ref.ref.strategy=fsdp \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.response_length=${max_response_length} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.disable_log_stats=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.logger="['console', 'wandb']" \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.total_epochs=2000 \
    trainer.save_freq=100 \
    trainer.test_freq=50 \
    trainer.prolonged_validation.enable=True \
    trainer.prolonged_validation.blend_datasets=True \
    trainer.prolonged_validation.early_stopping_patience=200 \
    trainer.prolonged_validation.ref_reset_on_plateau=True \
    \
    hydra.run.dir="${CKPTS_DIR}" \
    $@

echo "ProRL training completed!"
echo "Checkpoints saved to: ${CKPTS_DIR}" 