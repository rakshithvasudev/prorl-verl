# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
import hydra
from omegaconf import DictConfig
from verl.utils.hdfs_io import copy_local_path_from_hdfs, copy_to_local

from .prolonged_grpo_ray_trainer import RayProRLTrainer


def make_rm_config(config):
    """Create reward model configuration for ProRL multi-domain training"""
    # ProRL uses diverse reward functions for different domains
    reward_config = config.reward_model.copy()
    
    # Set up multi-domain reward functions
    if 'math' in str(config.data.train_files):
        reward_config.reward_fn = 'math_reward'
    elif 'code' in str(config.data.train_files):
        reward_config.reward_fn = 'code_reward'
    elif 'logic' in str(config.data.train_files):
        reward_config.reward_fn = 'logic_reward'
    else:
        reward_config.reward_fn = 'generic_reward'
    
    return reward_config


@hydra.main(config_path="config", config_name="prolonged_grpo_trainer", version_base=None)
def main(config: DictConfig) -> None:
    """Main entry point for ProRL training"""
    
    print("=" * 80)
    print("ProRL (Prolonged Reinforcement Learning) Training")
    print("=" * 80)
    print(f"Model: {config.actor_rollout_ref.model.path}")
    print(f"Training files: {config.data.train_files}")
    print(f"Validation files: {config.data.val_files}")
    print(f"Reference reset frequency: {config.algorithm.prolonged_training.ref_reset_freq}")
    print(f"Validation frequency: {config.algorithm.prolonged_training.validation_freq}")
    print(f"Context window schedule: {config.algorithm.prolonged_training.context_window_schedule}")
    print(f"Rollout schedule: {config.algorithm.prolonged_training.rollout_schedule}")
    print("=" * 80)
    
    # Copy model to local if needed
    if config.actor_rollout_ref.model.path.startswith('hdfs://'):
        local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    else:
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
    config.actor_rollout_ref.model.path = local_path
    
    # Setup reward model configuration
    config.reward_model = make_rm_config(config)
    
    # Log ProRL-specific settings
    print(f"ProRL Configuration:")
    print(f"  - Historical tracking: {config.data.get('historical_tracking', False)}")
    print(f"  - Accuracy bounds: [{config.data.get('accuracy_lower_bound', 0.0)}, {config.data.get('accuracy_upper_bound', 1.0)}]")
    print(f"  - KL regularization: {config.algorithm.use_kl_in_reward}")
    print(f"  - KL coefficient: {config.algorithm.kl_ctrl.kl_coef}")
    print(f"  - DAPO clipping: low={config.actor_rollout_ref.actor.clip_ratio_low}, high={config.actor_rollout_ref.actor.clip_ratio_high}")
    print(f"  - Temperature: {config.actor_rollout_ref.rollout.temperature}")
    print(f"  - Total epochs: {config.trainer.total_epochs}")
    
    # Initialize and run ProRL trainer
    trainer = RayProRLTrainer(config)
    trainer.init_workers()
    
    print("Starting ProRL training...")
    trainer.fit()
    
    print("ProRL training completed successfully!")


if __name__ == "__main__":
    main() 