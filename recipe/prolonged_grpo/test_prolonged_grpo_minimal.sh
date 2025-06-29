#!/usr/bin/env bash
set -xeuo pipefail

# ProRL Minimal Test Script
# For testing ProRL functionality on smaller setups

NUM_GPUS=${NUM_GPUS:-2}
MODEL_ID=${MODEL_ID:-"Qwen/Qwen2.5-0.5B-Instruct"}
MODEL_PATH=${MODEL_PATH:-"${HOME}/models/${MODEL_ID}"}

# Download model if needed
if [ ! -d "${MODEL_PATH}" ]; then
    echo "Downloading model ${MODEL_ID}..."
    huggingface-cli download "${MODEL_ID}" --local-dir "${MODEL_PATH}"
fi

# ProRL test hyperparameters (smaller scale)
max_prompt_length=512
max_response_length=1024
train_batch_size=8
gen_batch_size=16
mini_batch_size=4
n_resp_per_prompt=4

# ProRL settings
temperature=1.2
clip_ratio_low=0.2
clip_ratio_high=0.4
ref_reset_freq=20  # More frequent for testing
validation_freq=10
kl_coef=0.001
lr=2e-6

exp_name="prorl-minimal-test"

echo "=================================================="
echo "ProRL Minimal Test Configuration"
echo "=================================================="
echo "Model: ${MODEL_PATH}"
echo "GPUs: ${NUM_GPUS}"
echo "Batch size: ${train_batch_size}"
echo "Reference reset freq: ${ref_reset_freq}"
echo "Validation freq: ${validation_freq}"
echo "=================================================="

# Run ProRL test
python3 -m recipe.prolonged_grpo.main_prolonged_grpo \
    --config-path=./config \
    --config-name=prolonged_grpo_trainer \
    data.train_files="['${HOME}/data/gsm8k/train.parquet']" \
    data.val_files="['${HOME}/data/gsm8k/test.parquet']" \
    data.prompt_key=prompt \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_batch_size} \
    data.gen_batch_size=${gen_batch_size} \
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
    algorithm.filter_groups.max_num_gen_batches=5 \
    algorithm.prolonged_training.enable=True \
    algorithm.prolonged_training.ref_reset_freq=${ref_reset_freq} \
    algorithm.prolonged_training.validation_freq=${validation_freq} \
    algorithm.prolonged_training.context_window_schedule.initial=1024 \
    algorithm.prolonged_training.context_window_schedule.final=2048 \
    algorithm.prolonged_training.context_window_schedule.switch_at_step=50 \
    algorithm.prolonged_training.rollout_schedule.initial_n=4 \
    algorithm.prolonged_training.rollout_schedule.max_n=8 \
    algorithm.prolonged_training.rollout_schedule.increase_at_step=30 \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${kl_coef} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.loss_agg_mode="token-mean" \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.response_length=${max_response_length} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    \
    trainer.project_name="prorl-minimal-test" \
    trainer.experiment_name="${exp_name}" \
    trainer.logger="['console']" \
    trainer.n_gpus_per_node=${NUM_GPUS} \
    trainer.nnodes=1 \
    trainer.total_epochs=100 \
    trainer.save_freq=25 \
    trainer.test_freq=10 \
    trainer.prolonged_validation.enable=True \
    trainer.prolonged_validation.early_stopping_patience=50 \
    $@

echo "ProRL minimal test completed!" 