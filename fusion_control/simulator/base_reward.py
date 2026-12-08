# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: wangyiting@enn.cn
"""Simple reward function implementation for FusionControl framework.

简单奖励函数实现 - 用于FusionControl框架的可配置奖励/代价函数

This module provides SimpleReward, a configurable reward/cost function implementation
that supports operator pipelines for flexible reward calculation. It is designed to
be compatible with both Reinforcement Learning (maximizing reward) and Model
Predictive Control (minimizing cost).

本模块提供SimpleReward，一个可配置的奖励/代价函数实现，支持用于灵活奖励计算的
操作符管道。它设计为同时兼容强化学习（最大化奖励）和模型预测控制（最小化代价）。

Key Features:
    - Operator pipeline support: Flexible reward calculation using configurable operators
    - Action penalty: Optional L2 norm penalty on control actions
    - Observation penalty: Optional L2 norm penalty on observations
    - Terminal reward: Configurable reward for episode termination
    - Reward scaling: Global scaling factor for reward values
    - Variable selection: Support for selecting specific variables from observations/actions

主要特性：
    - 操作符管道支持：使用可配置操作符进行灵活的奖励计算
    - 动作惩罚：对控制动作的可选L2范数惩罚
    - 观测惩罚：对观测的可选L2范数惩罚
    - 终端奖励：可配置的回合终止奖励
    - 奖励缩放：奖励值的全局缩放因子
    - 变量选择：支持从观测/动作中选择特定变量

Example:
    Basic usage with default squared error reward:

    .. code-block:: python

        from fusion_control.simulator import SimpleReward
        
        reward_fn = SimpleReward(config={
            'reward_operators': [{"name": "reward_squared", "params": {"scale": 1.0}}],
            'reward_scale': 1.0
        })
        
        reward = reward_fn(observation=obs, target=target, action=action)
        
    Usage with action penalty:

    .. code-block:: python

        reward_fn = SimpleReward(config={
            'reward_operators': [{"name": "reward_squared", "params": {"scale": 1.0}}],
            'action_penalty_flag': True,
            'action_penalty_weight': 0.01
        })

"""

from typing import Callable, Dict, Any, Optional, List, Tuple, Union
from collections import defaultdict
import numpy as np
import pandas as pd

from fusion_control.operator import build_operator_pipeline, VariablePenalty
from ._base import BaseReward

class SimpleReward(BaseReward):
    """Simple configurable reward function with operator pipeline support.
    
    简单可配置奖励函数 - 支持操作符管道
    
    This class provides a flexible reward function implementation that uses operator
    pipelines for reward calculation. It supports optional action and observation
    penalties, terminal rewards, and reward scaling.
    
    此类提供使用操作符管道进行奖励计算的灵活奖励函数实现。它支持可选的动作和观测
    惩罚、终端奖励和奖励缩放。
    
    Configuration example::
    
        配置示例:
        
        .. code-block:: python
    
            {
                'reward_operators': [{"name": "reward_squared", "params": {"scale": 1.0}}],
                'reward_scale': 1.0,
                'action_penalty_flag': False,
                'action_penalty_weight': 0.01,
                'observation_penalty_flag': False,
                'observation_penalty_weight': 0.01,
                'terminal_reward': 0.0,
                'action_names': None,
                'target_names': None,
                'reward_weights': None
            }
    
    Default behavior:
        - Default reward pipeline: reward_squared (squared error between observation and target)
        - Default action penalty: L2 norm (if enabled)
        - Default observation penalty: L2 norm (if enabled)
        - Default terminal reward: 0.0
    
    默认行为：
        - 默认奖励管道：reward_squared（观测与目标之间的平方误差）
        - 默认动作惩罚：L2范数（如果启用）
        - 默认观测惩罚：L2范数（如果启用）
        - 默认终端奖励：0.0
    
    Attributes:
        reward_pipline: Operator pipeline for reward calculation.
        action_penalty: VariablePenalty instance for action penalty (if enabled).
        observation_penalty: VariablePenalty instance for observation penalty (if enabled).
        reward_scale: Global scaling factor for reward values.
        terminal_reward: Reward value returned when episode terminates.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the simple reward function.
        
        初始化简单奖励函数
        
        Args:
            config: Configuration dictionary containing:

                - reward_operators: List of operator configurations for reward pipeline.
                  Defaults to [{"name": "reward_squared", "params": {"scale": 1.0}}].
                - reward_scale: Global scaling factor. Defaults to 1.0.
                - action_penalty_flag: Whether to apply action penalty. Defaults to False.
                - action_penalty_weight: Weight for action penalty. Defaults to None.
                - observation_penalty_flag: Whether to apply observation penalty. Defaults to False.
                - observation_penalty_weight: Weight for observation penalty. Defaults to None.
                - terminal_reward: Reward value for terminated episodes. Defaults to 0.0.
                - action_names: Names of action variables to extract (if dict/DataFrame).
                - target_names: Names of target variables to extract (if dict/DataFrame).
                - reward_weights: Weights for different reward components.

        """
        super().__init__(config)
        self.action_names = config.get('action_names', None)
        self.target_names = config.get('target_names', None)
        self.reward_weights = config.get('reward_weights', None)
        self.reward_scale = config.get('reward_scale', 1.0)
        self.action_penalty_flag = config.get('action_penalty_flag', False)
        self.observation_penalty_flag = config.get('observation_penalty_flag', False)
        self.action_penalty_weight = config.get('action_penalty_weight', None)
        self.observation_penalty_weight = config.get('observation_penalty_weight', None)
        self.terminal_reward = config.get('terminal_reward', 0.0)
        
        # default reward pipeline: reward_squared
        self.reward_pipline = build_operator_pipeline(config.get('reward_operators', [{"name": "reward_squared", "params": {"scale": 1.0}}]))
        self.action_penalty = VariablePenalty(weight=self.action_penalty_weight) if self.action_penalty_flag else None
        self.observation_penalty = VariablePenalty(weight=self.observation_penalty_weight) if self.observation_penalty_flag else None

    def get_reward(self, 
                   observation: np.ndarray, 
                   target: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None, 
                   action: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None, 
                   terminated: Optional[bool] = False,
                   truncated: Optional[bool] = False,
                   info: Optional[Dict[str, Any]] = None,
                   **kwargs) -> float:
        """Calculate the reward for the current transition.
        
        计算当前转换的奖励
        
        This method computes the reward by:
            1. Returning terminal reward if episode is terminated
            2. Applying the reward operator pipeline to compute base reward
            3. Adding optional action and observation penalties
            4. Scaling the final reward by reward_scale
        
        此方法通过以下步骤计算奖励：
            1. 如果回合终止，返回终端奖励
            2. 应用奖励操作符管道计算基础奖励
            3. 添加可选的动作和观测惩罚
            4. 通过reward_scale缩放最终奖励
        
        Args:
            observation: Current observation/state vector. Can be numpy array or
                dict/DataFrame if variable selection is enabled.
            target: Target state/observation for setpoint tracking. Can be numpy
                array or dict/DataFrame. Optional.
            action: Action taken in the current step. Can be numpy array or
                dict/DataFrame if variable selection is enabled. Optional.
            terminated: Whether the episode has terminated. If True, returns
                terminal_reward * reward_scale. Defaults to False.
            truncated: Whether the episode was truncated. Currently not used but
                kept for API compatibility. Defaults to False.
            info: Additional information dictionary that may be passed to reward
                operators. Optional.
            **kwargs: Other context arguments (e.g., time, dt) that may be used
                by reward operators.
            
        Returns:
            float: The scalar reward value. Higher values indicate better performance
                for RL training. The value is scaled by reward_scale.
        """
        if terminated:
            return float(self.terminal_reward * self.reward_scale)
        
        if self.target_names is not None and isinstance(target, Union[pd.DataFrame, dict]):
            observation = observation[self.target_names] # note
        if self.target_names is not None and isinstance(target, Union[pd.DataFrame, dict]):
            target = target[self.target_names]
        if self.action_names is not None and isinstance(action, Union[pd.DataFrame, dict]):
            action = action[self.action_names]

        if self.reward_pipline is not None:
            reward_array = self.reward_pipline(observation, context={'target': target, 'action': action, 'info': info})
            reward = float(np.sum(reward_array))
        else:
            reward = 0.0
        
        # Add penalties
        if self.action_penalty is not None and action is not None:
            action_penalty = self.action_penalty(action)
            reward += float(action_penalty)
        if self.observation_penalty is not None:
            observation_penalty = self.observation_penalty(observation)
            reward += float(observation_penalty)

        return float(reward * self.reward_scale)


