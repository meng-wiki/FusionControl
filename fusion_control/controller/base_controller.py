#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Gymnasium-compatible controller base class for FusionControl framework.

控制器基类（Gymnasium-Compatible）- FusionControl 框架中面向 Gymnasium 环境的控制器基类

This module defines `BaseController`, a controller base class designed to interact with
Gymnasium-compatible simulators/environments (e.g., FusionControl's `BaseSimulator`).
It standardizes:
    - Observation/target/action shapes and bounds via `gymnasium.spaces.Box`
    - A unified `step()` method that applies operator pipelines:
      observation -> policy -> action (with optional target pipeline)
    - Optional predictor injection for model-based controllers

本模块定义 `BaseController`：用于与 Gymnasium 兼容的仿真环境交互的控制器基类，统一了：
    - 观测/目标/动作的维度与边界（`gymnasium.spaces.Box`）
    - `step()` 的标准流程（pipeline 预处理观测/目标，调用 `policy()`，再后处理动作）
    - 可选 predictor 注入（用于 MPC 等基于模型的控制器）

Example:
    Implement a custom controller::

        class MyController(BaseController):
            def policy(self, observation: np.ndarray, target: np.ndarray, info=None) -> np.ndarray:
                return np.zeros(self.action_dim, dtype=self.dtype)

        ctrl = MyController("my", {"observation_dim": 4, "action_dim": 2, "action_low": -1, "action_high": 1})
        action = ctrl.step(observation=np.zeros(4), target=np.zeros(4))
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import gymnasium as gym
import pandas as pd

from ._base import ControllerBase
from ..core.datatypes import ComponentStatus
from ..predictor import PredictorBase
from ..utils.logger import init_logger
from ..operator import OperatorPipeline, build_operator_pipeline, Extract2numpyOperator

class BaseController(ControllerBase):
    """Gymnasium-compatible base controller.

    控制器基类，专为与 Gymnasium 兼容的环境（如 BaseSimulator）进行交互而设计。

    This base class defines the common interface and utilities for concrete controllers
    (PID/MPC/RL/etc.). The controller follows the Gymnasium paradigm: compute an action
    from an observation (and a target/reference).

    本基类定义了具体控制器（PID/MPC/RL 等）所需的通用接口与工具函数，遵循 Gymnasium 范式：
    根据环境“观测”与“目标/参考”计算“动作”。

    Key concepts:
        - `policy(observation, target, info)` is the core method implemented by subclasses.
        - `step(observation, target, info)` wraps policy with operator pipelines.
        - `action_space` / `observation_space` are `gymnasium.spaces.Box` and are derived
          from config (dims and bounds).

    Common config keys:
        - observation_dim (int), action_dim (int)
        - action_low, action_high: scalar or vector bounds for action space
        - observation_low, observation_high: scalar or vector bounds for observation space
        - dtype: numpy dtype (default comes from ComponentBase)
        - predictor: optional predictor instance (some controllers may ignore it)
        - observation_operators / target_operators / action_operators: operator pipeline definitions
        - observation_names / target_names / action_names: keys used by default Extract2numpy operator
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Optional[PredictorBase] = None):
        """Initialize the controller.

        初始化控制器。

        Args:
            name: Controller instance name (used for logging/identification).
            config: Controller configuration dictionary. Must include at least:
                - observation_dim, action_dim
                - action_low, action_high (or defaults will be used)
            predictor: Optional predictor instance for model-based controllers.

        Raises:
            RuntimeError: If initialization fails.
            ValueError: If observation/action dimensions are inconsistent with configured spaces.
        """
        # 初始化ControllerBase
        super().__init__(name, config)

        # predictor 设置
        self.predictor: Any = predictor
        if self.predictor is None:
            self.logger.debug(f"No predictor specified for controller '{self.name}'. don't use predictor.")
        else:
            self.logger.info(f"Controller '{self.name}' initialized with predictor={self.predictor}")

        # 初始化控制器
        self.initialize()
        
        # 检查配置
        self.check_config()

        # ComponentBase已经创建了logger，但我们可以覆盖它
        self.logger = init_logger(f"{self.__class__.__name__}.{self.name}")


    def initialize(self) -> bool:
        """Initialize controller resources (ComponentBase interface).

        初始化控制器（ComponentBase 接口实现）。

        This method:
            - aligns observation/action dimensions and builds gym spaces
            - builds and resets operator pipelines
            - sets component status to READY on success

        Returns:
            True if initialization succeeds.

        Raises:
            RuntimeError: If initialization fails.
        """
        try:
            self._allign_dimensions(self.config)
            self._build_operator_pipelines()
            self._reset_operator_pipelines()
            self.status = ComponentStatus.READY
            self.logger.info(f"Controller '{self.name}' initialized successfully")

            return True
        except Exception as e:
            self.status = ComponentStatus.ERROR
            self.logger.error(f"Failed to initialize controller '{self.name}': {str(e)}")
            raise RuntimeError(f"Controller '{self.name}' initialization failed: {str(e)}") from e

    def check_config(self) -> bool:
        """Validate configuration against built spaces.

        检查观测和动作维度是否与构建出的 Gymnasium spaces 匹配。

        Returns:
            True if configuration is valid.

        Raises:
            ValueError: If dimensions mismatch.
        """
        if self.observation_dim is None or self.action_dim is None:
            raise ValueError("Observation and action dimensions must be specified")
        if self.observation_dim != self.observation_space.low.shape[0]:
            raise ValueError(f"Observation dimension mismatch. Expected {self.observation_dim}, got {self.observation_space.low.shape[0]}")
        if self.action_dim != self.action_space.low.shape[0]:
            raise ValueError(f"Action dimension mismatch. Expected {self.action_dim}, got {self.action_space.shape[0]}")
    
    @abstractmethod
    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action from observation and target.

        根据当前观测与目标计算控制动作（子类必须实现的核心方法）。

        Args:
            observation: Current observation from environment, typically shape (observation_dim,).
            target: Target/reference signal, typically shape (observation_dim,) or controller-defined.
            info: Optional extra information from environment/context.

        Returns:
            action: Action to execute in environment, typically shape (action_dim,).
        """
        pass


    def step(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Execute one controller step (pipeline -> policy -> pipeline).

        执行控制器的一步操作（pipeline 预处理 -> policy -> pipeline 后处理）。

        Args:
            observation: Raw observation from environment.
            target: Raw target/reference input.
            info: Optional extra information.

        Returns:
            action: Final action after clipping and action pipeline processing.
        """
        
        observation = self._process_observation(observation)
        target = self._process_target(target)
        action = self.policy(observation, target, info)
        action = self._process_action(action)
        
        return action

    def reset(self):
        """Reset controller internal state.

        重置控制器内部状态。

        For stateful controllers (e.g., PID integral term, RL hidden states), this is
        typically called at the beginning of each episode to avoid state leakage.

        对于有状态控制器（例如带积分项的 PID 或有隐藏状态的 RL 模型），该方法通常在每个
        episode 开始时调用，以避免状态跨 episode 泄漏。
        """
        self._reset_operator_pipelines()
        self.logger.debug(f"Controller '{self.name}' reset.")
        
    
    def update_params(self, params: Dict[str, Any]):
        """Update controller parameters.

        更新控制器参数（默认仅记录日志；子类可重写实现实际更新逻辑）。
        """
        self.logger.info(f"Controller '{self.name}' parameters updated: {params}")
        pass
    
    def _build_operator_pipelines(self, action_operators: Any = [], observation_operators: Any = [], target_operators: Any = []):
        """Build operator pipelines for observation/target/action processing.

        构建观测/目标/动作的 Operator Pipelines（算子流水线）。

        Args:
            action_operators: Optional default action operators list (used if config does not provide).
            observation_operators: Optional default observation operators list.
            target_operators: Optional default target operators list.

        Note:
            This method merges default operators with user-provided operators from config.
        """
        # 默认操作符
        default_obs_operators = [
            {"name": "extract2numpy", "params": {"keys": self.config.get('observation_names', None)}}
        ]
        default_action_operators = [
            {"name": "extract2numpy", "params": {"keys": self.config.get('action_names', None)}}
        ]
        default_target_operators = [
            {"name": "extract2numpy", "params": {"keys": self.config.get('target_names', None)}}
        ]
        
        # 合并用户配置的操作符
        obs_operators = default_obs_operators + self.config.get('observation_operators', observation_operators)
        action_operators = default_action_operators + self.config.get('action_operators', action_operators)
        target_operators = default_target_operators + self.config.get('target_operators', target_operators)

        # 构建 Pipeline
        self.observation_pipeline: Optional[OperatorPipeline] = build_operator_pipeline(obs_operators)
        self.action_pipeline: Optional[OperatorPipeline] = build_operator_pipeline(action_operators)
        self.target_pipeline: Optional[OperatorPipeline] = build_operator_pipeline(target_operators)

        self.logger.debug(f"Observation pipeline: {len(obs_operators)} operators")
        self.logger.debug(f"Action pipeline: {len(action_operators)} operators")
    
    def _reset_operator_pipelines(self):
        """Reset operator pipelines state.

        重置 Operator Pipelines 的状态。
        """
        if self.observation_pipeline:
            self.observation_pipeline.reset()
        if self.action_pipeline:
            self.action_pipeline.reset()
    
    def _process_observation(self, observation: np.ndarray) -> np.ndarray:
        """Preprocess observation using observation pipeline.

        使用 observation pipeline 预处理观测值。
        
        Args:
            observation: Raw observation (numpy array, dict, or pandas DataFrame).
            
        Returns:
            processed: Processed observation.
        """
        processed = np.array(observation, dtype=self.dtype, copy=True) if not isinstance(observation, (Dict, pd.DataFrame)) else observation
        
        # 确保至少是 1D 数组
        if isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = processed.reshape(1)
        
        if self.observation_pipeline:
            processed = self.observation_pipeline(
                processed, 
                context={}
            )
        
        return processed
    
    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Postprocess action using action pipeline.

        使用 action pipeline 后处理动作。
        
        Args:
            action: Raw action (numpy array, dict, or pandas DataFrame).
            
        Returns:
            processed: Processed action.
        """
        processed = np.array(action, dtype=self.dtype, copy=True) if not isinstance(action, (Dict, pd.DataFrame)) else action
        
        # 确保至少是 1D 数组
        if isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = processed.reshape(1)
        
        if self.action_pipeline:
            processed = self.action_pipeline(
                processed,
                context={}
            )
        
        return processed

    def _process_target(self, target: np.ndarray) -> np.ndarray:
        """Preprocess target/reference using target pipeline.

        使用 target pipeline 预处理目标/参考值。
        
        Args:
            target: Raw target/reference (numpy array, dict, or pandas DataFrame).
            
        Returns:
            processed: Processed target/reference.
        """
        processed = np.array(target, dtype=self.dtype, copy=True) if not isinstance(target, (Dict, pd.DataFrame)) else target
        
        # 确保至少是 1D 数组
        if isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = processed.reshape(1)
        
        if self.target_pipeline:
            processed = self.target_pipeline(
                processed,
                context={}
            )
        
        return processed

    def _allign_dimensions(self, config: Dict[str, Any]):
        """Align dimensions and build Gymnasium spaces.

        对齐观测与动作的维度，并构建 `action_space`/`observation_space`。
        
        Args:
            config: Configuration dictionary.
        
        Note:
            Bounds in config may be scalars or vectors; scalars will be expanded to vectors.
        """
        
        # 初始化必须的属性
        self.action_dim = self.config.get('action_dim', None) 
        self.observation_dim = self.config.get('observation_dim', None)
        
        action_low = self.config.get('action_low', -np.inf * np.ones(self.action_dim))
        action_high = self.config.get('action_high', np.inf * np.ones(self.action_dim))
        observation_low = self.config.get('observation_low', -np.inf * np.ones(self.observation_dim))
        observation_high = self.config.get('observation_high', np.inf * np.ones(self.observation_dim))

        aciton_low = [action_low] * self.action_dim if isinstance(action_low, (int, float)) else action_low
        aciton_high = [action_high] * self.action_dim if isinstance(action_high, (int, float)) else action_high
        observation_low = [observation_low] * self.observation_dim if isinstance(observation_low, (int, float)) else observation_low
        observation_high = [observation_high] * self.observation_dim if isinstance(observation_high, (int, float)) else observation_high

        self.action_space = gym.spaces.Box(
            low=np.array(aciton_low, dtype=self.dtype),
            high=np.array(aciton_high, dtype=self.dtype),
            shape=(self.action_dim,),
            dtype=self.dtype
        )
        self.observation_space = gym.spaces.Box(
            low=np.array(observation_low, dtype=self.dtype),
            high=np.array(observation_high, dtype=self.dtype),
            shape=(self.observation_dim,),
            dtype=self.dtype
        )
    
    
class MockController(BaseController):
    """A mock controller for testing purposes.

    用于测试的简单控制器：忽略输入，输出固定动作。
    """
    def __init__(self, name="MockController", config=None):
        super().__init__(name, config)
    
    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        return np.ones_like(observation) * 0.5
    
    def reset(self):
        pass