# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: wangyiting@enn.cn
"""Universal simulator implementation for FusionControl framework.

通用仿真器实现 - FusionControl框架中的通用仿真环境封装

This module implements UniversalSimulator, a flexible simulator that can wrap
either Gymnasium environments or predictor-based models. It provides a unified
interface for both types of simulation engines while maintaining full
Gymnasium API compatibility.

本模块实现UniversalSimulator，一个可以包装Gymnasium环境或基于预测器模型的灵活
仿真器。它为两种类型的仿真引擎提供统一接口，同时保持完整的Gymnasium API兼容性。

Key Features:
    - Dual mode operation: Supports both Gymnasium environment wrapping and
      predictor-driven simulation
    - Full Gymnasium compatibility: Implements complete Gymnasium Env interface
    - History tracking: Automatic recording of observations, actions, and rewards
    - Operator pipelines: Flexible preprocessing for observations and actions
    - Reward function integration: Configurable reward/cost calculation
    - Visualization support: Built-in rendering capabilities for control signals
    - Action space enforcement: Optional clipping of actions to valid ranges

主要特性：
    - 双模式操作：支持Gymnasium环境包装和预测器驱动仿真
    - 完全Gymnasium兼容性：实现完整的Gymnasium Env接口
    - 历史跟踪：自动记录观测、动作和奖励
    - 操作符管道：灵活的观测和动作预处理
    - 奖励函数集成：可配置的奖励/代价计算
    - 可视化支持：内置控制信号渲染功能
    - 动作空间强制：可选的动作裁剪到有效范围

The simulator operates in two modes:

1. Gym Wrapper Mode: When 'engine' is a string (Gymnasium environment ID),
   the simulator wraps the Gymnasium environment and proxies all method calls.
   The underlying environment handles all dynamics and reward calculation.

2. Predictor-Driven Mode: When 'engine' is a PredictorBase instance, the
   simulator uses the predictor to simulate system dynamics. It handles
   state evolution, observation generation, and reward calculation internally.

仿真器以两种模式运行：

1. Gym包装模式：当'engine'是字符串（Gymnasium环境ID）时，仿真器包装Gymnasium
   环境并代理所有方法调用。底层环境处理所有动力学和奖励计算。

2. 预测器驱动模式：当'engine'是PredictorBase实例时，仿真器使用预测器模拟系统
   动力学。它在内部处理状态演化、观测生成和奖励计算。

Example:
    Creating a simulator from a Gymnasium environment:

    .. code-block:: python

        from fusion_control.simulator import UniversalSimulator

        sim = UniversalSimulator(
            name="pendulum_sim",
            config={
                'engine': 'Pendulum-v1',
                'engine_config': {'g': 9.81},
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
                'max_steps': 1000,
                'target': np.array([0.0, 0.0])
            }
        )
"""

import gymnasium as gym
from typing import Dict, Any, Optional, Tuple, Union, List, Callable
from collections import deque
import inspect
import importlib
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import io
import tempfile
import numpy as np
import pandas as pd

from ._base import SimulatorBase
from ..core.datatypes import SystemState
from ..predictor._base import PredictorBase
from ..operator import build_operator_pipeline
from ..visualizer.control_visual import ControlVisualizer
from .base_reward import SimpleReward


def default_termination_fn(observation: np.ndarray, **kwargs) -> bool:
    """Default termination function: terminate when state values are too large.

    默认终止函数 - 当状态值过大时终止

    This function checks if any observation component exceeds a threshold (1e6),
    indicating numerical instability or system divergence. Used as the default
    termination condition for predictor-driven simulators.

    此函数检查是否有任何观测分量超过阈值（1e6），表示数值不稳定或系统发散。用作
    预测器驱动仿真器的默认终止条件。

    Args:
        observation: Current observation/state vector.
        **kwargs: Additional context arguments (unused in default implementation).

    Returns:
        bool: True if episode should terminate, False otherwise.
    """
    return np.any(np.abs(observation) > 1e6)


class UniversalSimulator(SimulatorBase):
    """Universal simulator that can wrap Gymnasium environments or predictor models.

    通用仿真器 - 可以包装Gymnasium环境或预测器模型

    This class provides a unified interface for simulation environments, supporting
    two modes of operation:

    此类为仿真环境提供统一接口，支持两种操作模式：

    1. Gym Wrapper Mode: When 'engine' is a string (Gymnasium environment ID),
       the simulator wraps the Gymnasium environment and proxies all method calls
       to the underlying environment. The environment handles dynamics and rewards.

    1. Gym包装模式：当'engine'是字符串（Gymnasium环境ID）时，仿真器包装Gymnasium
       环境并代理所有方法调用到底层环境。环境处理动力学和奖励。

    2. Predictor-Driven Mode: When 'engine' is a PredictorBase instance, the
       simulator uses the predictor to simulate system dynamics. It handles state
       evolution, observation generation, and reward calculation internally.

    2. 预测器驱动模式：当'engine'是PredictorBase实例时，仿真器使用预测器模拟系统
       动力学。它在内部处理状态演化、观测生成和奖励计算。

    Configuration examples:

    配置示例：

    1. Gym Wrapper Mode::

        1. Gym包装模式::

        config = {
            'engine': 'Pendulum-v1',  # Gymnasium environment ID
            'engine_config': {'g': 9.81},  # kwargs for gym.make()
            'time_step': 0.05,
            'max_steps': 200,
            'observation_low': -np.inf,
            'observation_high': np.inf,
            'action_low': -1.0,
            'action_high': 1.0,
            'initial_state': np.array([np.pi, 0.0], dtype=np.float32),
            'dtype': np.float32,
        }

    2. Predictor-Driven Mode::

        2. 预测器驱动模式::

        config = {
            'engine': my_predictor_instance,  # PredictorBase instance
            'time_step': 0.01,
            'max_steps': 1000,
            'observation_low': -np.inf,
            'observation_high': np.inf,
            'action_low': -1.0,
            'action_high': 1.0,
            'initial_state': np.array([np.pi, 0.0], dtype=np.float32),
            'initial_observation': np.array([np.pi, 0.0]),
            'target': np.array([0.0, 0.0], dtype=np.float32),
            'dtype': np.float32,
            'reward_function': {...},  # Optional reward function config
            'termination_function': callable,  # Optional termination function
        }

    Attributes:
        engine: The underlying Gymnasium environment or PredictorBase instance.
        _is_gym_wrapper: Boolean flag indicating operation mode.
        simulator_type: String identifier ("gym_wrapper" or "predictor_driven").
        current_step: Current simulation step counter.
        current_state: Current SystemState object (predictor mode only).
        reward_fn: SimpleReward instance for reward calculation (predictor mode).
        termination_fn: Callable function for episode termination (predictor mode).
    """

    def __init__(self, name: str, config: Dict[str, Any]):
        """Initialize the universal simulator.

        初始化通用仿真器

        Args:
            name: Unique identifier for the simulator instance.
            config: Configuration dictionary containing:
                - engine: Either a string (Gymnasium env ID) or PredictorBase instance
                - time_step: Time step interval in seconds
                - max_steps: Maximum steps per episode
                - observation_low/high: Observation space bounds
                - action_low/high: Action space bounds
                - initial_state: Initial state vector (optional)
                - target: Target state for setpoint tracking (predictor mode)
                - reward_function: Reward function configuration (predictor mode)
                - termination_function: Termination function (predictor mode)
                - dtype: Data type for arrays (default: np.float32)
                - Other optional parameters for history, operators, etc.

        Raises:
            ValueError: If 'engine' is not specified in config.
            TypeError: If 'engine' is neither a string nor PredictorBase instance.
        """
        super().__init__(name, config)

        self.engine: Any = self.config.get("engine")
        if self.engine is None:
            raise ValueError("'engine' must be specified in the configuration.")
        self.dtype: np.dtype = self.config.get("dtype", np.float32)
        self._is_gym_wrapper: bool

        if isinstance(self.engine, str):
            # Gym Wrapper Mode: 'engine' is the environment ID string
            self._is_gym_wrapper = True
            self.simulator_type = "gym_wrapper"
        elif isinstance(self.engine, PredictorBase):
            # Predictor-Driven Mode: 'engine' is a Predictor object
            self._is_gym_wrapper = False
            self.simulator_type = "predictor_driven"
        else:
            raise TypeError(
                f"Unsupported engine type: {type(self.engine)}. "
                "Engine must be a string (gym env ID) or a PredictorBase instance."
            )

        # 初始化仿真器
        self.initialize()

    def initialize(self) -> bool:
        """Initialize the simulator based on engine type.

        根据引擎类型初始化仿真器

        This method sets up the simulator by:

            1. Initializing the engine (Gymnasium env or predictor)
            2. Setting up observation and action spaces
            3. Configuring reward and termination functions
            4. Initializing history buffers and operator pipelines

        此方法通过以下步骤设置仿真器：

            1. 初始化引擎（Gymnasium环境或预测器）
            2. 设置观测和动作空间
            3. 配置奖励和终止函数
            4. 初始化历史缓冲区和操作符管道

        Returns:
            bool: True if initialization succeeded. Currently always returns True,
                but may raise exceptions on failure.
        """
        if self._is_gym_wrapper:
            self._initialize_from_gym()
        else:
            self._initialize_from_predictor()

        # 为仿真设置奖励和终止函数
        self.reward_fn = SimpleReward(self.config.get("reward_function", {}))
        self.termination_fn = self.config.get("termination_function", default_termination_fn)

        # 初始化必须的属性
        self.time_step: float = 0.01 if self.time_step is None else self.time_step  # same as dt
        self.max_steps: int = int(self.config.get("max_steps", 1000))  # same as max_episode_steps
        self.initial_state = self.get_initial_state(self.config.get("initial_state", "default"))
        self.target = self.get_target(self.config.get("target", None))
        # Internal state for predictor-driven mode
        self.current_step: int = 0
        self.current_state: Optional[SystemState] = None
        self.enforce_action_space: bool = bool(self.config.get("enforce_action_space", False))

        # history & operator pipelines
        self._init_history_buffers()
        self._build_operator_pipelines()

    def _initialize_from_gym(self) -> None:
        """Initialize simulator from a Gymnasium environment.

        从Gymnasium环境初始化仿真器

        This method creates a Gymnasium environment from the environment ID string,
        filters configuration parameters to match the environment's __init__ signature,
        and inherits action/observation spaces and other attributes from the environment.

        此方法从环境ID字符串创建Gymnasium环境，过滤配置参数以匹配环境的__init__签名，
        并从环境继承动作/观测空间和其他属性。

        Raises:
            gym.error.Error: If the environment cannot be created with the given ID.
        """
        env_id = self.engine
        env_config = self.config.get("engine_config", {})
        try:
            # 获取环境的spec以找到入口点，而不实例化它
            spec = gym.spec(env_id)

            # 使用 importlib 动态加载环境类
            module_name, class_name = spec.entry_point.split(":")
            module = importlib.import_module(module_name)
            env_class = getattr(module, class_name)

            # 检查环境的 __init__ 方法以找到所有有效参数
            init_sig = inspect.signature(env_class.__init__)
            valid_args = set(init_sig.parameters.keys())

            # 过滤 env_config，只保留有效参数
            filtered_config = {k: v for k, v in env_config.items() if k in valid_args}

            # 如果有参数被忽略，则记录一条警告信息
            ignored_keys = set(env_config.keys()) - set(filtered_config.keys())
            if ignored_keys:
                self.logger.warning(f"Ignoring invalid arguments for '{env_id}': {sorted(list(ignored_keys))}")

            # 使用过滤后的配置创建环境
            self.engine = gym.make(env_id, **filtered_config)

            # 继承Gym环境的核心属性
            self.action_space = self.engine.action_space
            self.observation_space = self.engine.observation_space

            self.state_dim = self.engine.state_dim = self.engine.observation_space.shape[0]
            self.action_dim = self.engine.action_dim = self.engine.action_space.shape[0]
            self.observation_dim = self.engine.observation_dim = self.engine.observation_space.shape[0]

            if hasattr(self.engine, "dt"):
                self.time_step = self.engine.dt  # 优先使用gym环境自带的时间步长
            self.logger.info(f"Successfully wrapped Gymnasium environment: '{env_id}'")

        except gym.error.Error as e:
            self.logger.error(f"Failed to create Gymnasium environment with ID '{env_id}': {e}")
            raise

    def _initialize_from_predictor(self) -> None:
        """Initialize simulator from a PredictorBase instance.

        从PredictorBase实例初始化仿真器

        This method sets up observation and action spaces based on the predictor's
        dimensions. It supports getting dimensions from either the config dictionary
        or the predictor engine itself. Creates Gymnasium Box spaces for observations
        and actions.

        此方法基于预测器的维度设置观测和动作空间。它支持从配置字典或预测器引擎本身
        获取维度。为观测和动作创建Gymnasium Box空间。

        Raises:
            ValueError: If action_dim or observation_dim cannot be determined from
                config or engine.
        """
        # 优先从config获取维度，其次从engine获取
        self.state_dim = self.config.get("state_dim") or getattr(self.engine, "state_dim", None)
        self.action_dim = self.config.get("action_dim") or getattr(self.engine, "action_dim", None)
        self.observation_dim = (
            self.config.get("observation_dim")
            or getattr(self.engine, "observation_dim", None)
            or getattr(self.engine, "output_dim", None)
        )

        if self.action_dim is None or self.observation_dim is None:
            raise ValueError("Could not determine action_dim or observation_dim from config or engine.")
        if self.state_dim is None:
            self.state_dim = self.observation_dim

        # 从配置中获取空间限制，并提供默认值
        obs_low = np.full((self.observation_dim,), self.config.get("observation_low", -np.inf))
        obs_high = np.full((self.observation_dim,), self.config.get("observation_high", np.inf))
        act_low = self.config.get("action_low", -np.inf)
        act_high = self.config.get("action_high", np.inf)

        # Broadcast scalar to array if needed
        if np.isscalar(act_low):
            act_low = np.full((self.action_dim,), act_low, dtype=self.dtype)
        else:
            act_low = np.array(act_low, dtype=self.dtype)
        if np.isscalar(act_high):
            act_high = np.full((self.action_dim,), act_high, dtype=self.dtype)
        else:
            act_high = np.array(act_high, dtype=self.dtype)

        self.observation_space = gym.spaces.Box(
            low=obs_low, high=obs_high, shape=(self.observation_dim,), dtype=self.dtype
        )
        self.action_space = gym.spaces.Box(low=act_low, high=act_high, shape=(self.action_dim,), dtype=self.dtype)

        # 时间步长: engine.dt > config.time_step > 默认0.01
        self.time_step = getattr(self.engine, "dt", None) or self.config.get("time_step", 0.01)

        self.logger.info(
            f"Initialized from predictor: state_dim={self.state_dim}, action_dim={self.action_dim}, obs_dim={self.observation_dim}"
        )

    def get_target(self, target: Union[np.ndarray, str, None] = None) -> Optional[np.ndarray]:
        """Set the simulator's target state for reward calculation.

        设置仿真器的目标状态，用于奖励计算

        This method validates and sets the target state/observation used for reward
        calculation in predictor-driven mode. The target is used by the reward
        function to compute tracking errors.

        此方法验证并设置用于预测器驱动模式中奖励计算的目标状态/观测。目标由奖励
        函数用于计算跟踪误差。

        Args:
            target: Target state/observation. Can be:

                - None or 'none': Returns None 
                - 'default': Creates zero vector matching observation space
                - np.ndarray: Target vector
                - list/tuple: Converted to numpy array
                - pd.DataFrame: Converted to numpy array

        Returns:
            Optional[np.ndarray]: Validated target vector matching observation space
                dimensions, or None if target is explicitly set to None/'none'.

        Raises:
            ValueError: If target type is invalid or dimensions don't match
                observation space.
        """
        # 允许显式设置为 None
        if target is None or (isinstance(target, str) and target.lower() == "none"):
            self.logger.debug(f"Simulator '{self.name}' target set to None")
            return None

        if isinstance(target, str) and target == "default":
            target = np.zeros(self.observation_space.shape[0], dtype=self.dtype)
        elif isinstance(target, list) or isinstance(target, tuple) or isinstance(target, np.ndarray):
            target = np.array(target, dtype=self.dtype)
        elif isinstance(target, pd.DataFrame):
            target = np.array(target.values, dtype=self.dtype)
        else:
            raise ValueError(f"Invalid target type: {type(target)}. Must be a numpy array, 'default', 'none', or None.")

        if target.shape[-1] != self.observation_space.shape[0]:
            raise ValueError(
                f"Target shape {target.shape} does not match observation space shape {self.observation_space.shape}"
            )

        self.logger.debug(f"Simulator '{self.name}' target set to: {target}")
        return target

    def get_initial_state(self, initial_state: Union[np.ndarray, str] = "default") -> np.ndarray:
        """Set the simulator's initial state.

        设置仿真器的初始状态

        This method validates and sets the initial state vector for the simulation.
        In Gym wrapper mode, it uses the environment's reset() method. In predictor
        mode, it uses a zero vector or the provided initial state.

        此方法验证并设置仿真的初始状态向量。在Gym包装模式下，它使用环境的reset()方法。
        在预测器模式下，它使用零向量或提供的初始状态。

        Args:
            initial_state: Initial state vector. Can be:

                - 'default': Uses environment reset (Gym) or zero vector (predictor)
                - np.ndarray: Initial state vector
                - list/tuple: Converted to numpy array

        Returns:
            np.ndarray: Validated initial state vector matching state dimensions.

        Raises:
            ValueError: If initial state type is invalid or dimensions don't match
                state dimension.
        """

        if isinstance(initial_state, str) and initial_state == "default":
            if self._is_gym_wrapper:
                initial_state = self.engine.reset()[0]
            else:
                initial_state = np.zeros(self.engine.state_dim)
        elif (
            isinstance(initial_state, np.ndarray) or isinstance(initial_state, list) or isinstance(initial_state, tuple)
        ):
            initial_state = np.array(initial_state, dtype=self.dtype)
        else:
            raise ValueError(
                f"Invalid initial state type: {type(initial_state)}. Must be a numpy array, list, tuple or 'default'."
            )

        if initial_state.shape[0] != self.engine.state_dim:
            raise ValueError(
                f"Initial state shape {initial_state.shape} does not match state_dim {self.engine.state_dim}"
            )

        self.logger.debug(f"Simulator '{self.name}' initial state set to: {initial_state}")
        return initial_state

    def get_error(self, observation: np.ndarray) -> Optional[np.ndarray]:
        """Get the error between observation and target state.

        获取观测值与目标状态的误差

        This method computes the tracking error as the difference between the
        target state and the current observation. Used for reward calculation
        and control performance evaluation.

        此方法计算跟踪误差，即目标状态与当前观测之间的差值。用于奖励计算和控制
        性能评估。

        Args:
            observation: Current observation vector.

        Returns:
            Optional[np.ndarray]: Error vector (target - observation), or None
                if target is not set.
        """
        if self.target is None:
            return None
        return self.target - observation

    def get_history(self, key: str = "observation", window: Optional[int] = None) -> np.ndarray:
        """Get historical observation/action/reward data.

        获取历史观测/动作/奖励数据

        This method retrieves historical data from internal buffers. Supports
        windowing to get only the most recent N steps.

        此方法从内部缓冲区检索历史数据。支持窗口化以仅获取最近的N步。

        Args:
            key: Buffer key to retrieve. Options: 'observation', 'action', 'reward',
                'info', 'target', 'processed_action', 'processed_observation'.
                Defaults to 'observation'.
            window: Number of recent steps to return. If None or >= buffer length,
                returns all available data. Defaults to None.

        Returns:
            np.ndarray: Array of historical data. Empty array if buffer is empty.
        """
        buffer = self._history_buffers.get(key)
        if buffer is None or len(buffer) == 0:
            return np.array([])
        if window is None or window >= len(buffer):
            data = list(buffer)
        else:
            data = list(buffer)[-window:]
        return np.array(data, dtype=self.dtype)

    @property
    def history(self) -> Dict[str, deque]:
        """Get the history buffers dictionary.

        获取历史缓冲区字典

        This property provides direct access to all history buffers containing
        observations, actions, rewards, and other simulation data.

        此属性提供对所有包含观测、动作、奖励和其他仿真数据的历史缓冲区的直接访问。

        Returns:
            Dict[str, deque]: Dictionary mapping buffer names to deque buffers.
                Keys include: 'observation', 'action', 'reward', 'info', 'target',
                'processed_action', 'processed_observation'.
        """
        return self._history_buffers

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Perform one simulation step (Gymnasium API).

        执行一个仿真步骤（Gymnasium API）

        This method executes one step of the simulation, processing the action,
        updating the system state, computing rewards, and recording history.
        In Gym wrapper mode, it delegates to the underlying environment. In
        predictor mode, it uses the predictor to evolve the state and computes
        rewards using the configured reward function.

        此方法执行一个仿真步骤，处理动作、更新系统状态、计算奖励并记录历史。
        在Gym包装模式下，它委托给底层环境。在预测器模式下，它使用预测器演化状态
        并使用配置的奖励函数计算奖励。

        Args:
            action: Control action vector to apply. Will be processed through
                action pipeline and optionally clipped to action space bounds.

        Returns:
            Tuple containing:

                - observation: Processed observation vector after the step
                - reward: Scalar reward value for this transition
                - terminated: Whether the episode has terminated
                - truncated: Whether the episode was truncated (e.g., max steps)
                - info: Dictionary with additional information including raw
                    observation, action, and processed versions
        """
        processed_action = self._process_action(action)

        if self._is_gym_wrapper:
            observation, reward, terminated, truncated, info = self.engine.step(processed_action)
            processed_observation = self._process_observation(observation)

            self.current_step += 1
            self.current_state = SystemState(
                timestamp=self.current_step * self.time_step, vector=observation, dtype=self.dtype
            )

        else:
            observation, terminated, truncated, info = self._predictor_step(processed_action)
            processed_observation = self._process_observation(observation)
            # TODO: 使用processed_observation 还是 observation 还是需要进一步讨论
            reward = self.reward_fn(
                observation=observation, target=self.target, action=action, terminated=terminated, info=info
            )

        info.update(
            {
                "observation": observation,
                "action": action,
                "processed_observation": processed_observation,
                "processed_action": processed_action,
            }
        )
        self._record_history(
            observation=observation,
            action=action,
            processed_action=processed_action,
            processed_observation=processed_observation,
            reward=reward,
            info=info,
        )

        return processed_observation, float(reward), terminated, truncated, info

    def _predictor_step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step using predictor-driven dynamics.

        使用预测器驱动动力学执行一个步骤

        This method handles state evolution and observation generation for
        predictor-driven simulators. It calls the predictor's step method,
        updates the current state, checks termination conditions, and returns
        the observation and termination flags.

        此方法处理预测器驱动仿真器的状态演化和观测生成。它调用预测器的step方法，
        更新当前状态，检查终止条件，并返回观测和终止标志。

        Args:
            action: Control action vector (already processed).

        Returns:
            Tuple containing:

                - observation: Observation vector after state evolution
                - terminated: Whether episode terminated (from termination function)
                - truncated: Whether episode was truncated (max steps reached)
                - info: Dictionary with additional step information

        Raises:
            RuntimeError: If simulator has not been reset (current_state is None).
        """
        if self.current_state is None:
            raise RuntimeError("Simulator must be reset before calling step().")

        step_result = self.engine.step(self.current_state.vector, action)

        if isinstance(step_result, (tuple, list)) and len(step_result) == 2:
            next_state_vec, observation = step_result
        else:
            next_state_vec = step_result
            if hasattr(self.engine, "C") and hasattr(self.engine, "D"):
                try:
                    observation = self.engine.C @ next_state_vec + self.engine.D @ action
                except Exception:
                    observation = next_state_vec
            else:
                observation = next_state_vec

        self.current_state = SystemState(
            timestamp=self.current_state.timestamp + self.time_step, vector=next_state_vec, dtype=self.dtype
        )
        self.current_step += 1

        terminated = self.termination_fn(observation=observation)
        truncated = self.current_step >= self.max_steps
        info = {}
        return observation, terminated, truncated, info

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict] = None, initial_state: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state (Gymnasium API).

        重置环境到初始状态（Gymnasium API）

        This method resets the simulator to its initial state, clearing history
        buffers and operator pipelines. In Gym wrapper mode, it delegates to
        the underlying environment. In predictor mode, it sets the initial state
        and computes the initial observation.

        此方法将仿真器重置到初始状态，清除历史缓冲区和操作符管道。在Gym包装模式下，
        它委托给底层环境。在预测器模式下，它设置初始状态并计算初始观测。

        Args:
            seed: Optional random seed for reproducibility. Used to seed the
                random number generator. Defaults to None.
            options: Optional dictionary with additional reset options. Used
                by Gymnasium environments. Defaults to None.
            initial_state: Optional initial state vector. Overrides config
                initial_state if provided. Only used in predictor mode. In Gym
                wrapper mode, this argument is ignored with a warning.
                Defaults to None.

        Returns:
            Tuple containing:

                - observation: Initial observation vector after reset
                - info: Dictionary with additional reset information

        Note:
            In Gym wrapper mode, initial_state argument is ignored as Gymnasium
            environments manage their own initial states.
        """
        if self._is_gym_wrapper:
            self._reset_operator_pipelines()
            self._reset_history_buffers()
            if initial_state is not None:
                self.logger.warning(
                    f"Simulator '{self.name}' is wrapping a gym environment and "
                    "cannot be reset to a specific initial_state. Ignoring argument."
                )
            observation, info = self.engine.reset(seed=seed, options=options)
            self.current_step = 0
            self.current_state = SystemState(timestamp=0.0, vector=observation, dtype=self.dtype)
            self._record_history(observation=observation)
            return observation, info

        # Predictor-driven reset logic
        super().reset(seed=seed)  # for gym compatibility, seeds the random generator
        if seed is not None:
            np.random.seed(seed)

        self._reset_operator_pipelines()
        self._reset_history_buffers()

        self.current_step = 0

        # If initial_state is provided as an argument, it overrides the config.
        initial_state_config = self.config.get("initial_state", "default")

        if initial_state is not None:
            initial_state_vec = np.array(initial_state, dtype=self.dtype)
        elif isinstance(initial_state_config, str) and initial_state_config == "default":
            initial_state_vec = np.zeros(self.engine.state_dim)
        else:
            initial_state_vec = np.array(initial_state_config, dtype=self.dtype)

        self.current_state = SystemState(timestamp=0.0, vector=initial_state_vec)
        # TODO: 需要进一步讨论，状态空间初始状态可以放到engine的reset方法中，而不是在这里
        # 初始观测值通常就是初始状态向量
        initial_observation = initial_state_vec
        if hasattr(self.engine, "C") and hasattr(self.engine, "D"):  # For StateSpacePredictor
            initial_observation = self.engine.C @ initial_state_vec + self.engine.D @ np.zeros(self.engine.action_dim)

        if hasattr(self.engine, "observation_dim") and self.engine.observation_dim != self.engine.state_dim:
            if hasattr(self.engine, "C") and hasattr(self.engine, "D"):
                initial_observation = self.engine.C @ initial_state_vec + self.engine.D @ np.zeros(
                    self.engine.action_dim
                )
            elif self.config.get("initial_observation") is not None:
                initial_observation = self.config.get("initial_observation")
            else:
                initial_observation = np.zeros(self.engine.observation_dim)

        # 防止有些预测器reset方法为None
        if hasattr(self.engine, "reset"):
            reset_result = self.engine.reset()
            if reset_result is not None:
                initial_observation = reset_result
        initial_observation = self._process_observation(initial_observation)

        self._record_history(observation=initial_observation)
        return initial_observation, {}

    def render(
        self,
        observations: Optional[np.ndarray] = None,
        targets: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        channel_names: Optional[List[str]] = None,
        animated: bool = False,
        **kwargs,
    ):
        """Render simulator observation curves.

        渲染仿真器观测曲线

        This method generates visualizations of simulation observations and targets.
        In Gym wrapper mode, it delegates to the underlying environment's render method.
        In predictor mode, it creates static plots or animated GIFs showing observation
        trajectories and target tracking.

        此方法生成仿真观测和目标的可视化。在Gym包装模式下，它委托给底层环境的render方法。
        在预测器模式下，它创建静态图或动画GIF，显示观测轨迹和目标跟踪。

        Args:
            observations: Observation data array of shape (steps, channels). If None,
                uses historical observations from internal buffers. Defaults to None.
            targets: Target values array of shape (steps, channels) or (channels,).
                If None, uses the simulator's target attribute. Defaults to None.
            save_path: Path to save the rendered image/animation. For static plots,
                if None, returns a PIL.Image object. For animated GIFs, must be
                specified. Defaults to None.
            channel_names: List of channel names for labeling. If None, uses default
                names like "Ch1", "Ch2", etc. Defaults to None.
            animated: Whether to generate an animated GIF (True) or static plot (False).
                Defaults to False.
            **kwargs: Additional arguments passed to visualization functions.

        Returns:
            Union[PIL.Image, str, None]:
                - PIL.Image: For static plots when save_path is None
                - str: File path to saved image/animation when save_path is provided
                - None: If no historical data is available and observations is None
        """
        if self._is_gym_wrapper:
            return self.engine.render()

        # 获取观测数据
        if observations is None:
            if len(self._history_obs) == 0:
                return None
            observations = np.vstack(list(self._history_obs))
        observations = np.atleast_2d(observations)

        # 获取目标值
        if targets is None and hasattr(self, "target") and self.target is not None:
            targets = np.array(self.target, dtype=self.dtype)
        if targets is not None:
            targets = np.atleast_2d(targets)
            if targets.shape[0] == 1:
                targets = np.repeat(targets, observations.shape[0], axis=0)

        default_name = "animation.gif" if animated else "render.png"
        save_dir = Path(save_path).parent if save_path else Path(tempfile.gettempdir())
        save_name = Path(save_path).name if save_path else default_name
        save_dir.mkdir(parents=True, exist_ok=True)

        visualizer = ControlVisualizer(save_dir=str(save_dir))
        dt = getattr(self, "time_step", 0.001)
        names = channel_names or [f"Ch{i + 1}" for i in range(observations.shape[1])]

        # 绘制
        if animated:
            visualizer.plot_signals_animation(
                series=targets if targets is not None else observations,
                observed=observations if targets is not None else None,
                dt=dt,
                channel_names=names,
                save_name=save_name,
            )
            return str(save_dir / save_name)

        # 静态图
        fig, _ = visualizer.plot_tracking(
            observations=observations,
            targets=targets,
            dt=dt,
            channel_names=names,
            save_name=save_name if save_path else None,
        )

        # 返回 PIL.Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def close(self) -> None:
        """Close the simulator and underlying environment.

        关闭仿真器和底层环境

        This method performs cleanup operations. In Gym wrapper mode, it closes
        the underlying Gymnasium environment. In predictor mode, it logs a
        message indicating closure.

        此方法执行清理操作。在Gym包装模式下，它关闭底层Gymnasium环境。在预测器
        模式下，它记录一条指示关闭的消息。
        """
        if self._is_gym_wrapper:
            return self.engine.close()

        self.logger.info("Predictor-driven simulator closed.")

    def get_status(self) -> Dict[str, Any]:
        """Get simulator status information.

        获取仿真器状态信息

        This method returns a dictionary containing current simulator state
        information including step counter, current state vector, operation mode,
        and simulator type.

        此方法返回包含当前仿真器状态信息的字典，包括步数计数器、当前状态向量、
        操作模式和仿真器类型。

        Returns:
            Dict[str, Any]: Dictionary containing:
                - current_step: Current simulation step counter
                - current_state: Current state vector (None if not initialized)
                - is_gym_wrapper: Boolean indicating operation mode
                - simulator_type: String identifier ("gym_wrapper" or "predictor_driven")
        """
        return {
            "current_step": self.current_step,
            "current_state": self.current_state.vector if self.current_state else None,
            "is_gym_wrapper": self._is_gym_wrapper,
            "simulator_type": self.simulator_type,
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get simulator model information.

        获取仿真器模型信息

        This method retrieves model information from the underlying engine
        (Gymnasium environment or predictor). The information typically includes
        model parameters, dimensions, and other configuration details.

        此方法从底层引擎（Gymnasium环境或预测器）检索模型信息。信息通常包括模型
        参数、维度和其他配置详细信息。

        Returns:
            Dict[str, Any]: Dictionary containing model information from the engine.
                Content depends on the engine type and implementation.
        """
        if self._is_gym_wrapper:
            return self.engine.get_model_info()

        return self.engine.get_model_info()

    def save_model(self, filepath: str) -> bool:
        """Save the simulator model to disk.

        保存仿真器模型到磁盘

        This method saves the underlying model (Gymnasium environment or predictor)
        to the specified file path. The saved model can be loaded later using
        load_model().

        此方法将底层模型（Gymnasium环境或预测器）保存到指定文件路径。保存的模型
        可以使用load_model()稍后加载。

        Args:
            filepath: Path where the model should be saved.

        Returns:
            bool: True if save was successful, False otherwise.
        """
        if self._is_gym_wrapper:
            return self.engine.save_model(filepath)

        return self.engine.save_model(filepath)

    def load_model(self, filepath: str) -> bool:
        """Load the simulator model from disk.

        从磁盘加载仿真器模型

        This method loads a previously saved model (Gymnasium environment or
        predictor) from the specified file path. The model must have been saved
        using save_model().

        此方法从指定文件路径加载先前保存的模型（Gymnasium环境或预测器）。模型必须
        已使用save_model()保存。

        Args:
            filepath: Path to the saved model file.

        Returns:
            bool: True if load was successful, False otherwise.
        """
        if self._is_gym_wrapper:
            return self.engine.load_model(filepath)

        return self.engine.load_model(filepath)

    def __getattr__(self, name: str) -> Any:
        """Proxy methods and attributes from Gymnasium environment.

        代理Gymnasium环境的方法和属性

        This method implements attribute delegation for Gym wrapper mode. When
        an attribute is not found on the simulator, it attempts to retrieve it
        from the underlying Gymnasium environment. This allows transparent access
        to environment-specific methods and properties.

        此方法实现Gym包装模式的属性委托。当在仿真器上找不到属性时，它尝试从底层
        Gymnasium环境检索它。这允许透明访问特定于环境的方法和属性。

        Args:
            name: Name of the attribute to retrieve.

        Returns:
            Any: The requested attribute from the underlying environment.

        Raises:
            AttributeError: If the attribute is not found and:
                - The attribute name starts with '_' (private attributes)
                - The simulator is not in Gym wrapper mode
                - The underlying environment does not have the attribute
        """
        # 增加白名单，避免无限递归
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        if hasattr(self, "_is_gym_wrapper") and self._is_gym_wrapper and hasattr(self.engine, name):
            return getattr(self.engine, name)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def _init_history_buffers(self) -> None:
        """Initialize history buffers for recording simulation data.

        初始化用于记录仿真数据的历史缓冲区

        This method creates deque buffers for storing observations, actions,
        rewards, and other simulation data during episodes. Buffer sizes can
        be configured via the 'history' config section.

        此方法创建deque缓冲区，用于在回合期间存储观测、动作、奖励和其他仿真数据。
        缓冲区大小可以通过'history'配置部分进行配置。

        Configuration options:
            - history.enabled: Whether history recording is enabled (default: True)
            - history.max_length: Maximum buffer length (None for unlimited)
        """
        history_cfg = self.config.get("history", {})
        maxlen = history_cfg.get("max_length")
        self._history_enabled = history_cfg.get("enabled", True)

        def _make_buffer():
            return deque(maxlen=maxlen if maxlen is not None else None)

        self._history_buffers = {
            "observation": _make_buffer(),
            "action": _make_buffer(),
            "reward": _make_buffer(),
            "info": _make_buffer(),
            "target": _make_buffer(),
            "processed_action": _make_buffer(),
            "processed_observation": _make_buffer(),
        }
        # legacy compatibility for render()
        self._history_obs = self._history_buffers["observation"]

    def _reset_history_buffers(self) -> None:
        """Clear all history buffers.

        清除所有历史缓冲区

        This method clears all history buffers, removing all recorded observations,
        actions, rewards, and other data. Called during reset() to prepare for
        a new episode.

        此方法清除所有历史缓冲区，删除所有记录的观测、动作、奖励和其他数据。在
        reset()期间调用以准备新回合。
        """
        for buf in self._history_buffers.values():
            buf.clear()

    def _build_operator_pipelines(self, action_operators: Any = [], observation_operators: Any = []) -> None:
        """Build operator pipelines for observations and actions.

        构建观测和动作的操作符管道

        This method creates operator pipelines for preprocessing observations and
        actions. The pipelines can extract variables from dicts/DataFrames, apply
        transformations, and perform other preprocessing operations. Default
        operators include extract2numpy for variable extraction.

        此方法创建用于预处理观测和动作的操作符管道。管道可以从字典/DataFrame中提取
        变量、应用转换和执行其他预处理操作。默认操作符包括用于变量提取的extract2numpy。

        Args:
            action_operators: List of operator configurations for action pipeline.
                Merged with default operators from config. Defaults to [].
            observation_operators: List of operator configurations for observation
                pipeline. Merged with default operators from config. Defaults to [].

        Note:
            Default operators are automatically added based on config.action_names
            and config.observation_names if specified.
        """
        # 默认操作符
        default_action_operators = [
            {"name": "extract2numpy", "params": {"keys": self.config.get("action_names", None)}}
        ]
        default_observation_operators = [
            {"name": "extract2numpy", "params": {"keys": self.config.get("observation_names", None)}}
        ]

        # 合并用户配置的操作符
        action_operators = default_action_operators + self.config.get("action_operators", action_operators)
        observation_operators = default_observation_operators + self.config.get(
            "observation_operators", observation_operators
        )
        # 构建 Pipeline
        self.action_pipeline = build_operator_pipeline(action_operators)
        self.observation_pipeline = build_operator_pipeline(observation_operators)

        self.logger.debug(f"Observation pipeline: {len(observation_operators)} operators")
        self.logger.debug(f"Action pipeline: {len(action_operators)} operators")

    def _reset_operator_pipelines(self) -> None:
        """Reset operator pipelines and reward function.

        重置操作符管道和奖励函数

        This method resets the internal state of operator pipelines and the
        reward function. Called during reset() to prepare for a new episode.
        This clears any accumulated state or history in the pipelines.

        此方法重置操作符管道和奖励函数的内部状态。在reset()期间调用以准备新回合。
        这会清除管道中的任何累积状态或历史。
        """
        self.reward_fn.reset()
        for pipeline in (self.action_pipeline, self.observation_pipeline):
            if pipeline:
                pipeline.reset()

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Process action through operator pipeline and enforce action space.

        通过操作符管道处理动作并强制动作空间

        This method processes the action through the action operator pipeline
        (e.g., extracting variables from dicts/DataFrames) and optionally clips
        it to the action space bounds if enforce_action_space is enabled.

        此方法通过动作操作符管道处理动作（例如，从字典/DataFrame中提取变量），
        如果启用了enforce_action_space，则可选地将其裁剪到动作空间边界。

        Args:
            action: Raw action input. Can be numpy array, dict, or DataFrame.

        Returns:
            np.ndarray: Processed action vector with correct dtype and shape,
                optionally clipped to action space bounds.
        """
        processed = (
            np.array(action, dtype=self.dtype, copy=True) if not isinstance(action, (Dict, pd.DataFrame)) else action
        )

        # Ensure action is at least 1D (scalar -> vector)
        if isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = processed.reshape(1)

        if self.action_pipeline:
            processed = self.action_pipeline(processed, context={"step": self.current_step})
        if self.enforce_action_space and hasattr(self, "action_space") and self.action_space is not None:
            processed = np.clip(processed, self.action_space.low, self.action_space.high)
        return processed

    def _process_observation(self, observation: np.ndarray) -> np.ndarray:
        """Process observation through operator pipeline.

        通过操作符管道处理观测

        This method processes the observation through the observation operator
        pipeline (e.g., extracting variables from dicts/DataFrames, applying
        transformations). Ensures the result is a numpy array with correct
        dtype and at least 1D shape.

        此方法通过观测操作符管道处理观测（例如，从字典/DataFrame中提取变量、应用
        转换）。确保结果是具有正确dtype和至少1D形状的numpy数组。

        Args:
            observation: Raw observation input. Can be numpy array, dict, or DataFrame.

        Returns:
            np.ndarray: Processed observation vector with correct dtype and shape.
        """
        processed = (
            np.array(observation, dtype=self.dtype, copy=True)
            if not isinstance(observation, (Dict, pd.DataFrame))
            else observation
        )

        # Ensure observation is at least 1D (scalar -> vector)
        if isinstance(processed, np.ndarray) and processed.ndim == 0:
            processed = processed.reshape(1)

        if self.observation_pipeline:
            processed = self.observation_pipeline(processed, context={"step": self.current_step})
        return processed

    def _record_history(
        self,
        observation: Optional[np.ndarray] = None,
        action: Optional[np.ndarray] = None,
        reward: Optional[float] = None,
        info: Optional[Dict] = None,
        processed_action: Optional[np.ndarray] = None,
        processed_observation: Optional[np.ndarray] = None,
    ) -> None:
        """Record simulation data to history buffers.

        将仿真数据记录到历史缓冲区

        This method stores observations, actions, rewards, and other data in
        internal history buffers for later retrieval. Only records data if
        history is enabled. Makes copies of arrays to prevent external
        modifications from affecting stored data.

        此方法将观测、动作、奖励和其他数据存储在内部历史缓冲区中，以供稍后检索。
        仅在启用历史记录时记录数据。制作数组的副本以防止外部修改影响存储的数据。

        Args:
            observation: Raw observation to record. Optional.
            action: Raw action to record. Optional.
            reward: Reward value to record. Optional.
            info: Info dictionary to record. Optional.
            processed_action: Processed action to record. Optional.
            processed_observation: Processed observation to record. Optional.

        Note:
            This method does nothing if history recording is disabled via
            config.history.enabled = False.
        """
        if not self._history_enabled:
            return
        if observation is not None:
            self._history_buffers["observation"].append(np.array(observation, copy=True, dtype=self.dtype))
        if action is not None:
            self._history_buffers["action"].append(np.array(action, copy=True, dtype=self.dtype))
        if processed_action is not None:
            self._history_buffers["processed_action"].append(np.array(processed_action, copy=True, dtype=self.dtype))
        if processed_observation is not None:
            self._history_buffers["processed_observation"].append(
                np.array(processed_observation, copy=True, dtype=self.dtype)
            )
        if reward is not None:
            self._history_buffers["reward"].append(np.array(reward, copy=True, dtype=self.dtype))
        if info is not None:
            self._history_buffers["info"].append(dict(info))
