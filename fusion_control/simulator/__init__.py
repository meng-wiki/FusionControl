# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: wangyiting@enn.cn
"""Simulator module for FusionControl framework.

仿真器模块 - FusionControl 框架中的通用仿真环境

This module provides Gymnasium-compatible simulation environments used for
control system interaction. It offers unified simulator interfaces that can
wrap Gym environments or predictor-based models.

本模块提供与 Gymnasium 兼容的仿真环境，用于控制系统的交互。它提供统一的仿真器接口，
可以包装 Gym 环境或基于预测器的模型。

Key concepts:
    - Simulator: Simulates real environment behavior and provides standard
      ``step`` / ``reset`` interfaces compatible with Gymnasium API.
    - Predictor: Predicts future system states for look-ahead computations
      inside control algorithms.
    - Reward Function: Provides unified reward/cost calculation for both
      Reinforcement Learning (maximize reward) and MPC/optimization (minimize cost).

关键概念：
    - Simulator：模拟真实环境行为，提供与 Gymnasium API 兼容的标准 ``step`` / ``reset`` 接口。
    - Predictor：预测系统未来状态，用于控制算法中的前瞻计算。
    - Reward Function：提供统一的奖励/代价计算，同时用于强化学习（最大化奖励）和
      MPC/优化（最小化代价）。

Key Features:
    - UniversalSimulator: General-purpose simulator that can wrap Gymnasium
      environments or predictor-based models
    - SimpleReward: Configurable reward/cost function with operator pipelines
    - History tracking: Automatic recording of observations, actions, and rewards
    - Operator pipelines: Flexible preprocessing for observations and actions
    - Gymnasium compatibility: Full support for Gymnasium API standards

主要特性：
    - UniversalSimulator：通用仿真器，可包装 Gymnasium 环境或基于预测器的模型
    - SimpleReward：具有操作符管道的可配置奖励/代价函数
    - 历史跟踪：自动记录观测、动作和奖励
    - 操作符管道：灵活的观测和动作预处理
    - Gymnasium 兼容性：完全支持 Gymnasium API 标准

Exports:
    - UniversalSimulator: General-purpose simulator wrapper supporting both
      Gymnasium environments and predictor-based models.
    - SimpleReward: Configurable reward/cost function for RL/MPC with operator
      pipeline support.

导出对象：
    - UniversalSimulator：通用仿真器封装器，支持 Gymnasium 环境和基于预测器的模型。
    - SimpleReward：具有操作符管道支持的可配置奖励/代价函数，用于 RL/MPC。

Example:
    Creating a simulator from a Gymnasium environment:

    .. code-block:: python
    
        from fusion_control.simulator import UniversalSimulator
        
        sim = UniversalSimulator(
            name="pendulum_sim",
            config={
                'engine': 'Pendulum-v1',
                'max_steps': 200
            }
        )
        
    Creating a simulator from a predictor:
    
    .. code-block:: python
    

        from fusion_control.predictor import StateSpacePredictor
        from fusion_control.simulator import UniversalSimulator
        
        predictor = StateSpacePredictor(name="my_predictor", config={...})
        sim = UniversalSimulator(
            name="predictor_sim",
            config={
                'engine': predictor,
                'max_steps': 1000
            }
        )
"""

from .base_simulator import UniversalSimulator
from .base_reward import SimpleReward
# from .models.high_order_delay import HighOrderDelaySimulator

__all__ = [
    'UniversalSimulator',
    'SimpleReward',
    # 'HighOrderDelaySimulator',
]
