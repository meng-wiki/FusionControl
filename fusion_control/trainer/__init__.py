# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: shiguoyang@enn.cn
#
"""Trainer module for FusionControl framework.

训练器模块 - FusionControl框架的强化学习训练组件

This module provides reinforcement learning trainer implementations for training
control policies. It supports multiple backends including Stable Baselines3 (SB3)
and Ray RLlib, enabling both single-machine and distributed training workflows.

本模块提供用于训练控制策略的强化学习训练器实现。支持多种后端，包括Stable Baselines3
(SB3)和Ray RLlib，可实现单机和分布式训练工作流。


Example:
    Basic usage with Stable Baselines3:

    .. code-block:: python

        from fusion_control.trainer import TrainerRLSB3
        from fusion_control.system import UnitSystem
        from stable_baselines3 import PPO

        # Create system with environment
        system = UnitSystem(name='MySystem', simulator=my_simulator)

        # Configure trainer
        config = ml_collections.ConfigDict()
        config.algorithm = 'PPO'
        config.total_timesteps = 100000
        config.learning_rate = 3e-4
        config.save_path = './results/ppo_model'

        # Train controller
        trainer = TrainerRLSB3(
            name='ppo_trainer',
            algorithm=PPO,
            system=system,
            config=config
        )
        model = trainer.train()

"""

# Base trainer class
from ._base import TrainerBase

# Reinforcement learning trainers
from .trainer_rl_sb3 import TrainerRLSB3
from .trainer_rl_ray import TrainerRLRay

__all__ = [
    # Base trainer interface
    "TrainerBase",
    # RL trainer implementations
    "TrainerRLSB3",
    "TrainerRLRay",
]
