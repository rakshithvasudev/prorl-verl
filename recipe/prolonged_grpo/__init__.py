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

"""
ProRL (Prolonged Reinforcement Learning) Recipe for verl

This package implements the ProRL methodology for training reasoning models 
with extended RL training periods, incorporating:

- Reference policy reset mechanisms
- Historical dynamic sampling
- KL divergence control
- Context window and rollout scheduling
- Multi-domain training support

Main components:
- RayProRLTrainer: Main training class extending RayPPOTrainer
- ProRLHistoricalTracker: Historical performance tracking for dynamic sampling
"""

from .prolonged_grpo_ray_trainer import RayProRLTrainer, ProRLHistoricalTracker

__all__ = ["RayProRLTrainer", "ProRLHistoricalTracker"]

__version__ = "1.0.0"
__author__ = "verl team"
__description__ = "ProRL (Prolonged Reinforcement Learning) implementation for verl" 