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

import copy
import logging
import time
from collections import defaultdict, deque
from typing import Dict, Any

import numpy as np
import torch
from omegaconf import DictConfig

from verl.protocol import DataProto
from verl.trainer.ppo import RayPPOTrainer
from verl.trainer.ppo.core_algos import AdvantageEstimator
from verl.utils.model import compute_response_mask
from verl.utils.py_functional import marked_timer


logger = logging.getLogger(__name__)


class ProRLHistoricalTracker:
    """Tracks prompt performance over time for ProRL dynamic sampling"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.prompt_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.prompt_stats: Dict[str, Dict[str, float]] = defaultdict(dict)
    
    def update(self, prompt_ids: list, accuracies: list):
        """Update historical tracking for prompts"""
        for prompt_id, acc in zip(prompt_ids, accuracies):
            self.prompt_history[prompt_id].append(acc)
            self._update_stats(prompt_id)
    
    def _update_stats(self, prompt_id: str):
        """Calculate statistics for a prompt"""
        history = list(self.prompt_history[prompt_id])
        if len(history) > 0:
            self.prompt_stats[prompt_id] = {
                'mean_acc': np.mean(history),
                'std_acc': np.std(history),
                'count': len(history)
            }
    
    def filter_prompts(self, prompt_ids: list, lower_bound: float = 0.0, upper_bound: float = 1.0, min_samples: int = 5) -> list:
        """Filter prompts based on historical performance"""
        filtered_ids = []
        for prompt_id in prompt_ids:
            stats = self.prompt_stats.get(prompt_id, {})
            if stats.get('count', 0) < min_samples:
                # Keep prompts with insufficient history
                filtered_ids.append(prompt_id)
            else:
                mean_acc = stats.get('mean_acc', 0.5)
                if lower_bound <= mean_acc <= upper_bound:
                    filtered_ids.append(prompt_id)
        return filtered_ids


class RayProRLTrainer(RayPPOTrainer):
    """ProRL (Prolonged Reinforcement Learning) trainer extending RayPPOTrainer"""
    
    def __init__(self, config: DictConfig):
        super().__init__(config)
        
        # ProRL-specific initialization
        self.prolonged_config = config.algorithm.get('prolonged_training', {})
        self.ref_reset_freq = self.prolonged_config.get('ref_reset_freq', 500)
        self.validation_freq = self.prolonged_config.get('validation_freq', 50)
        
        # Historical tracking for dynamic sampling
        if config.data.get('historical_tracking', False):
            self.historical_tracker = ProRLHistoricalTracker()
        else:
            self.historical_tracker = None
        
        # Training state
        self.last_ref_reset_step = 0
        self.validation_scores = deque(maxlen=20)  # Track recent validation scores
        self.best_validation_score = -float('inf')
        self.steps_without_improvement = 0
        
        # Context window and rollout scheduling
        self.context_schedule = self.prolonged_config.get('context_window_schedule', {})
        self.rollout_schedule = self.prolonged_config.get('rollout_schedule', {})
        
        logger.info(f"ProRL Trainer initialized with ref_reset_freq={self.ref_reset_freq}")
    
    def _should_reset_reference_policy(self) -> bool:
        """Determine if reference policy should be reset"""
        # Reset based on frequency
        if (self.global_steps - self.last_ref_reset_step) >= self.ref_reset_freq:
            return True
        
        # Reset on validation plateau (if enabled)
        if self.config.trainer.get('prolonged_validation', {}).get('ref_reset_on_plateau', False):
            patience = self.config.trainer.get('prolonged_validation', {}).get('early_stopping_patience', 200)
            if self.steps_without_improvement >= patience:
                logger.info(f"Resetting reference policy due to plateau (no improvement for {self.steps_without_improvement} steps)")
                return True
        
        return False
    
    def _reset_reference_policy(self):
        """Reset reference policy to current actor policy"""
        logger.info(f"[Step {self.global_steps}] Resetting reference policy")
        
        # Save current actor state dict
        actor_state_dict = self.actor_rollout_wg.get_state_dict()
        
        # Load actor weights into reference model
        if hasattr(self, 'ref_policy_wg') and self.ref_policy_wg is not None:
            self.ref_policy_wg.set_state_dict(actor_state_dict)
            logger.info(f"[Step {self.global_steps}] Reference policy weights updated")
        
        # Reset optimizer if configured
        if self.prolonged_config.get('reset_optimizer_on_ref_reset', True):
            self.actor_rollout_wg.reset_optimizer()
            logger.info(f"[Step {self.global_steps}] Optimizer state reset")
        
        self.last_ref_reset_step = self.global_steps
        self.steps_without_improvement = 0
    
    def _update_training_schedule(self):
        """Update context window and rollout parameters based on training progress"""
        # Update context window (8096 -> 16k in final ~200 steps as per paper)
        if self.context_schedule:
            switch_step = self.context_schedule.get('switch_at_step', 1800)
            if self.global_steps >= switch_step:
                new_context = self.context_schedule.get('final', 16384)
                current_context = self.config.data.max_response_length
                if current_context != new_context:
                    logger.info(f"[Step {self.global_steps}] Updating context window from {current_context} to {new_context} (final stage)")
                    self.config.data.max_response_length = new_context
                    # Update rollout worker configuration
                    self.actor_rollout_wg.update_rollout_config({'response_length': new_context})
                    # Also reduce rollout count back to 16 as per paper's final stage
                    if self.config.actor_rollout_ref.rollout.n == 32:
                        logger.info(f"[Step {self.global_steps}] Reducing rollout count back to 16 for final context expansion stage")
                        self.config.actor_rollout_ref.rollout.n = 16
                        self.actor_rollout_wg.update_rollout_config({'n': 16})
        
        # Update rollout count (16 -> 32 in middle stages as per paper)
        if self.rollout_schedule and self.global_steps < self.context_schedule.get('switch_at_step', 1800):
            increase_step = self.rollout_schedule.get('increase_at_step', 1000)
            if self.global_steps >= increase_step:
                new_n = self.rollout_schedule.get('max_n', 32)
                current_n = self.config.actor_rollout_ref.rollout.n
                if current_n != new_n:
                    logger.info(f"[Step {self.global_steps}] Updating rollout count from {current_n} to {new_n}")
                    self.config.actor_rollout_ref.rollout.n = new_n
                    # Update rollout worker configuration
                    self.actor_rollout_wg.update_rollout_config({'n': new_n})
    
    def _apply_historical_filtering(self, batch: DataProto) -> DataProto:
        """Apply ProRL historical dynamic sampling"""
        if self.historical_tracker is None:
            return batch
        
        # Extract prompt identifiers (assuming they exist in non_tensor_batch)
        if 'prompt_id' not in batch.non_tensor_batch:
            # Generate prompt IDs from prompts if not available
            prompts = batch.non_tensor_batch.get('prompts', [])
            prompt_ids = [f"prompt_{hash(prompt) % 1000000}" for prompt in prompts]
            batch.non_tensor_batch['prompt_id'] = np.array(prompt_ids, dtype=object)
        
        prompt_ids = batch.non_tensor_batch['prompt_id'].tolist()
        
        # Get current accuracies for updating history
        if 'token_level_rewards' in batch.batch:
            accuracies = batch.batch['token_level_rewards'].sum(dim=-1).numpy()
            # Update historical tracking
            self.historical_tracker.update(prompt_ids, accuracies)
        
        # Filter based on historical performance
        lower_bound = self.config.data.get('accuracy_lower_bound', 0.0)
        upper_bound = self.config.data.get('accuracy_upper_bound', 1.0)
        filtered_ids = self.historical_tracker.filter_prompts(prompt_ids, lower_bound, upper_bound)
        
        # Create mask for filtered prompts
        keep_mask = [pid in filtered_ids for pid in prompt_ids]
        filtered_indices = [i for i, keep in enumerate(keep_mask) if keep]
        
        if len(filtered_indices) < len(batch):
            logger.info(f"Historical filtering: kept {len(filtered_indices)}/{len(batch)} samples")
            batch = batch.select_idxs(filtered_indices)
        
        return batch
    
    def _apply_reward_shaping(self, batch: DataProto, rewards: torch.Tensor) -> torch.Tensor:
        """Apply reward shaping for proper termination as mentioned in paper"""
        # Penalize responses that don't terminate correctly (Runs 4-5 in paper)
        if 'responses' in batch.non_tensor_batch:
            responses = batch.non_tensor_batch['responses']
            penalty = -0.1  # Small penalty for improper termination
            
            for i, response in enumerate(responses):
                if isinstance(response, str):
                    # Check if response doesn't end with proper tokens or keeps repeating
                    if not response.strip().endswith(('</s>', '<|endoftext|>', '<|im_end|>')):
                        # Check for repetitive patterns (model failing to terminate)
                        words = response.split()
                        if len(words) > 10:
                            last_10_words = words[-10:]
                            if len(set(last_10_words)) < 3:  # Too repetitive
                                rewards[i] += penalty
                                
                    # Additional check for excessive length without proper ending
                    if len(response) > 7000 and not any(marker in response[-100:] for marker in ['</answer>', '\\boxed{', '<answer>']):
                        rewards[i] += penalty
        
        return rewards
    
    def _prolonged_validation(self) -> Dict[str, float]:
        """Perform validation for ProRL monitoring"""
        if self.val_reward_fn is None:
            return {}
        
        logger.info(f"[Step {self.global_steps}] Running prolonged validation")
        val_metrics = self._validate()
        
        # Track validation score for plateau detection
        if 'val_reward' in val_metrics:
            current_score = val_metrics['val_reward']
            self.validation_scores.append(current_score)
            
            if current_score > self.best_validation_score:
                self.best_validation_score = current_score
                self.steps_without_improvement = 0
                logger.info(f"[Step {self.global_steps}] New best validation score: {current_score:.4f}")
            else:
                self.steps_without_improvement += self.validation_freq
        
        return val_metrics
    
    def fit(self):
        """Main training loop with ProRL enhancements"""
        metrics = {}
        timing_raw = {}
        
        # Initialize data loader
        gen_batch = self._make_experience_batch(self.config.data.train_batch_size)
        
        for epoch in range(self.start_epoch, self.config.trainer.total_epochs):
            if self.global_steps >= self.total_training_steps:
                break
            
            with marked_timer("step", timing_raw):
                # Update training schedule (context window, rollout count)
                self._update_training_schedule()
                
                # Generate sequences
                with marked_timer("gen", timing_raw, "red"):
                    gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                    timing_raw.update(gen_batch_output.meta_info["timing"])
                    gen_batch_output.meta_info.pop("timing", None)
                
                # Create training batch
                new_batch = gen_batch.copy()
                new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                new_batch = new_batch.union(gen_batch_output)
                
                # Compute rewards
                with marked_timer("reward", timing_raw, "blue"):
                    rewards = self.reward_fn(new_batch)
                    # Apply reward shaping for proper termination (as per paper)
                    rewards = self._apply_reward_shaping(new_batch, rewards)
                    new_batch.batch["token_level_rewards"] = rewards
                
                # Apply DAPO group filtering (existing)
                if self.config.algorithm.filter_groups.get('enable', False):
                    new_batch = self._apply_dapo_filtering(new_batch)
                
                # Apply ProRL historical filtering
                new_batch = self._apply_historical_filtering(new_batch)
                
                # Compute advantages
                new_batch.batch["response_mask"] = compute_response_mask(new_batch)
                
                with marked_timer("adv", timing_raw, "green"):
                    advantages, returns = self._compute_advantages(new_batch)
                    new_batch.batch["advantages"] = advantages
                    new_batch.batch["returns"] = returns
                
                # Update policy
                with marked_timer("update", timing_raw, "yellow"):
                    update_metrics = self._update_policy(new_batch)
                    metrics.update(update_metrics)
                
                # Check for reference policy reset
                if self._should_reset_reference_policy():
                    self._reset_reference_policy()
                
                # Prolonged validation
                if self.global_steps % self.validation_freq == 0:
                    val_metrics = self._prolonged_validation()
                    metrics.update(val_metrics)
                
                # Logging and checkpointing
                if self.global_steps % self.config.trainer.test_freq == 0:
                    logger.info(f"[Step {self.global_steps}] Metrics: {metrics}")
                
                if self.global_steps % self.config.trainer.save_freq == 0:
                    self._save_checkpoint()
                
                self.global_steps += 1
        
        logger.info("ProRL training completed")
    
    def _apply_dapo_filtering(self, batch: DataProto) -> DataProto:
        """Apply DAPO group-based filtering (existing functionality)"""
        # This replicates the DAPO filtering logic from dapo_ray_trainer.py
        metric_name = self.config.algorithm.filter_groups.get('metric', 'acc')
        
        if metric_name == "seq_final_reward":
            batch.non_tensor_batch["seq_final_reward"] = batch.batch["token_level_rewards"].sum(dim=-1).numpy()
        elif metric_name == "seq_reward":
            batch.non_tensor_batch["seq_reward"] = batch.batch.get("token_level_scores", 
                                                                   batch.batch["token_level_rewards"]).sum(dim=-1).numpy()
        elif metric_name == "acc":
            # Assume binary rewards for accuracy
            batch.non_tensor_batch["acc"] = (batch.batch["token_level_rewards"].sum(dim=-1) > 0).float().numpy()
        
        # Group by prompt and filter based on variance
        prompt_uid2metric_vals = defaultdict(list)
        n_samples = self.config.actor_rollout_ref.rollout.n
        
        for i in range(0, len(batch), n_samples):
            group_metrics = batch.non_tensor_batch[metric_name][i:i+n_samples]
            prompt_uid = f"prompt_{i // n_samples}"
            prompt_uid2metric_vals[prompt_uid] = group_metrics.tolist()
        
        # Keep groups with variance > 0
        kept_indices = []
        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
            if len(set(metric_vals)) > 1:  # Has variance
                start_idx = int(prompt_uid.split('_')[1]) * n_samples
                kept_indices.extend(range(start_idx, start_idx + n_samples))
        
        if len(kept_indices) < len(batch):
            logger.info(f"DAPO filtering: kept {len(kept_indices)}/{len(batch)} samples")
            batch = batch.select_idxs(kept_indices)
        
        return batch 