# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: wangyiting@enn.cn
"""Base classes for simulators and reward functions.

仿真器与奖励函数基础类模块

This module defines the abstract base classes used by all simulators and
reward functions in the FusionControl framework:

本模块定义了 FusionControl 框架中所有仿真器和奖励函数所使用的抽象基类：

- ``SimulatorBase``: Common base class for all simulators, combining
  Gymnasium's ``Env`` interface with FusionControl's ``ComponentBase``.
  Provides standard ``step`` / ``reset`` methods and component management.
- ``BaseReward``: Unified interface for reward/cost functions that can be
  used in both Reinforcement Learning (maximize reward) and MPC/optimization
  (minimize cost). By default, cost = -reward.

- ``SimulatorBase``：所有仿真器的通用基类，结合 Gymnasium 的 ``Env`` 接口和
  FusionControl 的 ``ComponentBase``。提供标准的 ``step`` / ``reset`` 方法和
  组件管理。
- ``BaseReward``：统一的奖励/代价函数接口，可同时用于强化学习（最大化 reward)
  和 MPC/优化（最小化 cost）。默认情况下，cost = -reward。

Key Features:
    - Dual inheritance: SimulatorBase inherits from both gym.Env and ComponentBase
      for full compatibility with Gymnasium ecosystem and FusionControl framework
    - Abstract interface: Defines required methods that all simulators must implement
    - Unified reward/cost: BaseReward provides single interface for both RL and MPC
    - Status management: ComponentBase integration provides status tracking and logging

主要特性：
    - 双重继承：SimulatorBase 同时继承自 gym.Env 和 ComponentBase，完全兼容
      Gymnasium 生态系统和 FusionControl 框架
    - 抽象接口：定义所有仿真器必须实现的方法
    - 统一奖励/代价：BaseReward 为 RL 和 MPC 提供单一接口
    - 状态管理：ComponentBase 集成提供状态跟踪和日志记录

Example:
    Implementing a custom simulator:::

        from fusion_control.simulator._base import SimulatorBase
        
        class MySimulator(SimulatorBase):
            def step(self, action):
                # Implementation
                return observation, reward, terminated, truncated, info
            
            def reset(self, *, seed=None, options=None):
                # Implementation
                return observation, info
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, Union, Callable
import gymnasium as gym
import numpy as np

from ..core.base import ComponentBase
from ..core.datatypes import ComponentType, SystemState
from ..utils.logger import init_logger


class SimulatorBase(gym.Env, ComponentBase):
    """Base class for simulators that follows Gymnasium and FusionControl interfaces.

    仿真器基类 - 同时遵循 Gymnasium 与 FusionControl 接口规范

    This class ensures that all simulator implementations:
    - Expose the standard Gymnasium ``step`` / ``reset`` API
    - Integrate with FusionControl's component management via ``ComponentBase``

    本基类保证所有仿真器实现：
    - 暴露标准的 Gymnasium ``step`` / ``reset`` 接口
    - 通过 ``ComponentBase`` 与 FusionControl 组件管理机制集成
    """
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        """Initialize a simulator component.

        初始化仿真器组件

        Args:
            name: Unique name of the simulator instance.
            config: Optional configuration dictionary.
        """
        ComponentBase.__init__(self, name, ComponentType.SIMULATOR, config)
        gym.Env.__init__(self)
        # Flag indicating whether this simulator is attached to a real device
        # 标记该仿真器是否连接到真实物理设备
        self.is_real_device = self.config.get('is_real_device', False)
        
    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Perform one simulation/control step (Gymnasium API).

        执行一个仿真/控制步骤（Gymnasium 接口）

        Args:
            action: Control action applied at current step.

        Returns:
            A tuple ``(observation, reward, terminated, truncated, info)``.
        """
        pass
        
    @abstractmethod
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state (Gymnasium API).

        重置环境到初始状态（Gymnasium 接口）

        Args:
            seed: Optional random seed.
            options: Optional extra reset options.

        Returns:
            A tuple ``(observation, info)`` after reset.
        """
        pass

    def get_current_state(self) -> Optional[SystemState]:
        """Return internal ``SystemState`` object if available.

        获取内部的 ``SystemState`` 对象（如果存在）
        """
        return getattr(self, 'current_state', None) 
    
    def get_status(self) -> Dict[str, Any]:
        """Get high-level status information of the simulator.

        获取仿真器的高层状态信息

        Returns:
            Dictionary with simulator name, type, status and sample time.
        """
        return {
            'name': self.name,
            'component_type': self.component_type.value,
            'status': self.status.value,
            'sample_time': self.sample_time
        }
    
    def render(self, results: Any = None, save_path: Optional[str] = None, show: bool = False, mode: str = 'human', **kwargs):
        """Render simulator results (default no-op).

        渲染仿真器结果（默认空实现）

        Subclasses can override this method to support:
        - Timeline rendering based on internal history buffers
        - Timeline rendering based on external result objects (e.g., ``TaskResult``)

        子类可以根据需要重写该方法以支持：
        - 基于内部历史缓存的时序渲染
        - 基于外部结果对象（例如 ``TaskResult``）的时序渲染

        Args:
            results: Optional external result object containing observations and dt.
            save_path: Optional path for saving figures or animations.
            show: Whether to display interactive window.
            mode: Render mode for Gym compatibility.
        """
        return None

    @property
    def max_episode_steps(self) -> int:
        """Return maximum number of steps per episode.

        获取仿真器的最大步数
        """
        return self.max_steps
    
    @max_episode_steps.setter
    def max_episode_steps(self, value: int):
        """Set maximum number of steps per episode.

        设置仿真器的最大步数
        """
        self.max_steps = value

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        """Alias to ``step`` so that simulator instances are callable.

        ``__call__`` 方法别名到 ``step``，便于以函数形式调用仿真器
        """
        return self.step(*args, **kwds)

class BaseReward(ABC):
    """Abstract base class for reward/cost functions.
    
    奖励/代价函数抽象基类
    
    This class provides a unified interface for reward/cost functions that can
    be used in both Reinforcement Learning and Model Predictive Control contexts.
    It allows the same reward implementation to be used for maximizing reward
    (RL) or minimizing cost (MPC) by providing both interfaces.
    
    此类为奖励/代价函数提供统一接口，可用于强化学习和模型预测控制场景。它允许
    相同的奖励实现通过提供两种接口用于最大化奖励（RL）或最小化代价（MPC）。
    
    The class provides a unified interface for:
    1. Reinforcement Learning: Use `get_reward()` or `__call__` (Maximize).
    2. MPC / Optimization: Use `get_cost()` (Minimize).
    
    此类提供统一接口用于：
    1. 强化学习：使用 `get_reward()` 或 `__call__`（最大化）。
    2. MPC / 优化：使用 `get_cost()`（最小化）。
    
    By default, `get_cost()` returns `-get_reward()`. Subclasses can override
    this if cost calculation needs to be fundamentally different or must be
    positive.
    
    默认情况下，`get_cost()` 返回 `-get_reward()`。如果代价计算需要根本不同或
    必须为正，子类可以重写此方法。
    
    Attributes:
        config: Configuration dictionary for the reward function.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the reward function.
        
        初始化奖励函数
        
        Args:
            config: Configuration dictionary containing reward function parameters.
                Defaults to empty dictionary if None.
        """
        self.config = config or {}
        # self.logger = init_logger() 

    def __call__(self, 
                 observation: np.ndarray, 
                 action: Optional[np.ndarray] = None, 
                 target: Optional[np.ndarray] = None,
                 terminated: Optional[bool] = False,
                 info: Optional[Dict[str, Any]] = None,
                 **kwargs) -> float:
        """Compute the reward for the current transition.
        
        计算当前转换的奖励
        
        This method allows the reward function to be called directly as a function,
        delegating to `get_reward()` for the actual computation.
        
        此方法允许奖励函数直接作为函数调用，将实际计算委托给 `get_reward()`。
        
        Args:
            observation: Current observation/state. In many Gym environments, reward
                is calculated based on (s, a, s'), but simple setpoint tracking
                often uses just (s, target). The exact semantics depend on the
                implementation.
            action: The action taken in the current step. Optional, as some reward
                functions only depend on observation and target.
            target: The target state/observation for setpoint tracking. Optional.
            terminated: Whether the episode has terminated. Defaults to False.
            info: Additional information dictionary that may contain context for
                reward calculation. Optional.
            **kwargs: Other arguments that may be used by specific reward implementations
                (e.g., time, dt, next_observation).
            
        Returns:
            float: The scalar reward value. Higher values are better for RL training.
        """
        return self.get_reward(observation=observation, action=action, target=target, info=info, **kwargs)

    @abstractmethod
    def get_reward(self, observation: np.ndarray, action: Optional[np.ndarray] = None, target: Optional[np.ndarray] = None, info: Optional[Dict[str, Any]] = None,
                   **kwargs) -> float:
        """Calculate reward (RL objective: Maximize this).
        
        计算奖励（RL目标：最大化此值）
        
        This is the core method that must be implemented by all reward function
        subclasses. It computes the reward value based on the current observation,
        action, target, and other context information.
        
        这是所有奖励函数子类必须实现的核心方法。它基于当前观测、动作、目标和其他
        上下文信息计算奖励值。
        
        Args:
            observation: Current observation/state vector.
            action: Action taken in the current step. Optional.
            target: Target state/observation for setpoint tracking. Optional.
            info: Additional information dictionary. Optional.
            **kwargs: Additional context arguments (e.g., time, dt, next_observation).
            
        Returns:
            float: The scalar reward value. Higher values indicate better performance
                for RL training.
        """
        pass

    def get_cost(self, *args, **kwargs) -> float:
        """Calculate cost (MPC/Optimization objective: Minimize this).
        
        计算代价（MPC/优化目标：最小化此值）
        
        This method provides the cost interface for MPC and optimization algorithms.
        By default, it returns the negative of the reward, making it suitable for
        minimization objectives. Subclasses can override this if cost calculation
        needs to be fundamentally different or must be positive.
        
        此方法为MPC和优化算法提供代价接口。默认情况下，它返回奖励的负值，使其适合
        最小化目标。如果代价计算需要根本不同或必须为正，子类可以重写此方法。
        
        Args:
            *args: Positional arguments passed to `get_reward()`.
            **kwargs: Keyword arguments passed to `get_reward()`.
        
        Returns:
            float: The scalar cost value. Lower values indicate better performance
                for optimization.
        """
        return -self.get_reward(*args, **kwargs)

    def reset(self) -> None:
        """Reset any internal state of the reward function.
        
        重置奖励函数的任何内部状态
        
        This method is called when an episode resets, allowing the reward function
        to clear any accumulated history or internal state (e.g., running averages,
        episode-specific counters).
        
        当回合重置时调用此方法，允许奖励函数清除任何累积的历史或内部状态（例如，
        运行平均值、回合特定计数器）。
        
        Default implementation does nothing. Subclasses should override if they
        maintain internal state that needs to be reset between episodes.
        
        默认实现不执行任何操作。如果子类维护需要在回合之间重置的内部状态，应重写此方法。
        """
        pass