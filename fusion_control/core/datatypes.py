# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Data types and structures for FusionControl framework.

数据类型模块 - FusionControl框架的核心数据结构

This module defines the fundamental data structures used throughout the FusionControl
framework, including system state representation, task configuration, task results,
and component type/status enumerations.

本模块定义了FusionControl框架中使用的基础数据结构，包括系统状态表示、任务配置、
任务结果以及组件类型/状态枚举。

Example:
    Creating and using data structures::

        from fusion_control.core.datatypes import SystemState, TaskConfig, TaskResult
        import numpy as np

        # Create a system state
        state = SystemState(
            timestamp=0.0,
            vector=np.array([1.0, 2.0, 3.0]),
            names=['position', 'velocity', 'acceleration']
        )

        # Convert to numpy array
        arr = state.to_numpy()

        # Create task configuration
        config = TaskConfig(
            task_name='tracking_task',
            max_steps=1000,
            dt=0.01,
            target_obs=1.0
        )
"""

from dataclasses import dataclass, asdict
from enum import Enum
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Union

import numpy as np
import pandas as pd


@dataclass
class SystemState:
    """Data structure representing the state of a system.

    系统状态数据结构 - 表示系统在某一时刻的完整状态

    This dataclass encapsulates all information about a system's state at a
    particular point in time, including the state vector, optional disturbances,
    and metadata.

    本数据类封装了系统在某一时刻的所有状态信息，包括状态向量、可选的扰动信息和元数据。

    Attributes:
        timestamp: The time at which this state was recorded. Can be a float
            (seconds) or a pandas Timestamp.
        vector: The state vector, either as a numpy array or pandas DataFrame.
        names: Optional list of names for each state variable.
        disturbances: Optional dictionary mapping disturbance names to their
            values as numpy arrays.
        dtype: NumPy data type for numerical operations. Defaults to float32.
        metadata: Optional dictionary for storing additional state information.

    Example:
        Creating a system state with disturbances::

            state = SystemState(
                timestamp=0.5,
                vector=np.array([1.0, 0.5, -0.2]),
                names=['x', 'dx', 'ddx'],
                disturbances={'noise': np.array([0.01, 0.02, 0.01])},
                metadata={'source': 'simulation'}
            )
    """

    timestamp: Union[float, pd.Timestamp]
    vector: Union[np.ndarray, pd.DataFrame]
    names: Optional[List[str]] = None
    disturbances: Optional[Dict[str, np.ndarray]] = None
    dtype: Optional[np.dtype] = np.float32
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the system state to a dictionary.

        将系统状态转换为字典

        Returns:
            A dictionary representation of the system state with all fields.
        """
        return asdict(self)

    def to_json(self) -> str:
        """Convert the system state to a JSON string.

        将系统状态转换为JSON字符串

        Returns:
            A JSON string representation of the system state.

        Note:
            NumPy arrays will be converted to lists in the JSON output.
        """
        return json.dumps(self.to_dict())

    def to_numpy(self) -> np.ndarray:
        """Convert the state vector to a NumPy array.

        将状态向量转换为NumPy数组

        Returns:
            A NumPy array containing the state vector with the specified dtype.
        """
        return np.array(self.vector, dtype=self.dtype)

    def to_pandas(self) -> pd.DataFrame:
        """Convert the system state to a pandas DataFrame.

        将系统状态转换为Pandas DataFrame

        Returns:
            A pandas DataFrame representation of the system state.
        """
        return pd.DataFrame(self.to_dict())


@dataclass
class TaskConfig:
    """Configuration data structure for control tasks.

    任务配置数据结构 - 定义控制任务的配置参数

    This dataclass defines the configuration parameters for running a control
    task, including timing parameters, targets, and result handling options.

    本数据类定义了运行控制任务所需的配置参数，包括时间参数、目标值和结果处理选项。

    Attributes:
        task_name: A descriptive name for the task.
        max_steps: Maximum number of steps to execute in the task.
        dt: Time step interval in seconds.
        controller_name: Optional name of the controller to use.
        target_obs: Target observation value(s). Can be a single float, list,
            or numpy array. Defaults to 1.0.
        target_mask: Optional mask array indicating which targets are active.
        initial_state: Optional initial state array for the system.
        performance_metrics: Optional dictionary of performance metric configurations.
        plot_results: Whether to generate plots of results. Defaults to False.
        save_results: Whether to save results to disk. Defaults to False.
        save_path: Optional path for saving results.

    Example:
        Creating a task configuration::

            config = TaskConfig(
                task_name='position_control',
                max_steps=500,
                dt=0.02,
                controller_name='PID',
                target_obs=np.array([1.0, 0.0]),
                plot_results=True,
                save_results=True,
                save_path='./results/position_control'
            )
    """

    task_name: str
    max_steps: int
    dt: float
    controller_name: Optional[str] = None
    target_obs: Optional[Union[float, List[float], np.ndarray]] = 1.0
    target_mask: Optional[np.ndarray] = None
    initial_state: Optional[np.ndarray] = None
    performance_metrics: Optional[Dict[str, Any]] = None
    plot_results: Optional[bool] = False
    save_results: Optional[bool] = False
    save_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the task configuration to a dictionary.

        将任务配置转换为字典

        Returns:
            A dictionary representation of the task configuration.
        """
        return asdict(self)

    @property
    def time_step(self) -> float:
        """Get the time step interval.

        获取时间步长

        Returns:
            The time step interval in seconds.
        """
        return self.dt

    @time_step.setter
    def time_step(self, value: float):
        """Set the time step interval.

        设置时间步长

        Args:
            value: The time step interval in seconds.
        """
        self.dt = value


@dataclass
class TaskResult:
    """Data structure for storing task execution results.

    任务结果数据结构 - 存储任务执行的完整结果

    This dataclass stores the complete results of a control task execution,
    including trajectories, metrics, and configuration information used.

    本数据类存储控制任务执行的完整结果，包括轨迹数据、性能指标和使用的配置信息。

    Attributes:
        task_name: Name of the executed task.
        dt: Time step interval used during execution.
        controller_name: Name of the controller used.
        observations: Array of observations recorded during execution.
        actions: Array of control actions applied.
        rewards: Array of rewards received (for RL-based control).
        targets: Target values used during the task.
        errors: Array of tracking errors.
        masks: Array of masks indicating valid data points.
        metrics: Dictionary of computed performance metrics.
        info: Additional information dictionary.
        controller_config: Configuration dictionary of the controller.
        simulator_config: Configuration dictionary of the simulator.
        cost_time: Total execution time in seconds.
        time_stamp: Timestamp when the task was executed.
        save_path: Directory path for saving results.
        result_file: Filename for the saved result data.
        plot_file: Filename for the saved plot.
        plot_frames: List of plot frames for animation.

    Example:
        Creating and saving a task result::

            result = TaskResult(
                task_name='tracking_test',
                dt=0.01,
                controller_name='MPC',
                observations=obs_array,
                actions=action_array,
                errors=error_array,
                metrics={'rmse': 0.05, 'settling_time': 1.2}
            )
            result.save('./results')
    """

    task_name: str
    dt: float
    controller_name: Optional[str] = None
    observations: Optional[np.ndarray] = None
    actions: Optional[np.ndarray] = None
    rewards: Optional[np.ndarray] = None
    targets: Optional[Union[float, List[float], np.ndarray]] = None
    errors: Optional[np.ndarray] = None
    masks: Optional[np.ndarray] = None
    metrics: Optional[Dict[str, Any]] = None
    info: Optional[Dict[str, Any]] = None
    controller_config: Optional[Dict[str, Any]] = None
    simulator_config: Optional[Dict[str, Any]] = None
    cost_time: Optional[float] = 0.0
    time_stamp: Optional[float] = 0.0
    save_path: Optional[str] = "results"
    result_file: Optional[str] = None
    plot_file: Optional[str] = None
    plot_frames: Optional[List[Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the task result to a dictionary.

        将任务结果转换为字典

        Returns:
            A dictionary representation of the task result.
        """
        return asdict(self)

    @property
    def time_step(self) -> float:
        """Get the time step interval.

        获取时间步长

        Returns:
            The time step interval in seconds.
        """
        return self.dt

    @time_step.setter
    def time_step(self, value: float):
        """Set the time step interval.

        设置时间步长

        Args:
            value: The time step interval in seconds.
        """
        self.dt = value

    def save(self, save_path: str):
        """Save the task result to disk.

        将任务结果保存到磁盘

        Creates the save directory if it doesn't exist and saves the result
        data to the specified path.

        Args:
            save_path: Directory path where the result should be saved.

        Note:
            This method currently only creates the directory. Subclasses or
            external utilities should implement the actual serialization logic.
        """
        if self.save_path:
            Path(self.save_path).mkdir(parents=True, exist_ok=True)


class ComponentType(Enum):
    """Enumeration of component types in the framework.

    组件类型枚举 - 定义框架中所有组件的类型分类

    This enum defines the different categories of components that can exist
    in the FusionControl framework, used for component identification and
    management.

    本枚举定义了FusionControl框架中可能存在的不同组件类别，用于组件识别和管理。

    Attributes:
        CONTROL: Control algorithm components (e.g., PID, MPC).
        SIMULATOR: Simulation environment components.
        PREDICTOR: State prediction components.
        PROCESSOR: Data processing components.
        FILTER: Signal filtering components (e.g., Kalman filter).
        OPERATOR: Data transformation operators.
        ESTIMATOR: State estimation components.
        AGENT: Reinforcement learning agent components.
        SYSTEM: Complete control system components.
        TUNER: Parameter tuning components.
        TRAINER: Model training components.
    """

    CONTROL = "control"
    SIMULATOR = "simulator"
    PREDICTOR = "predictor"
    PROCESSOR = "processor"
    FILTER = "filter"
    OPERATOR = "operator"
    ESTIMATOR = "estimator"
    AGENT = "agent"
    SYSTEM = "system"
    TUNER = "tuner"
    TRAINER = "trainer"


class ComponentStatus(Enum):
    """Enumeration of component status states.

    组件状态枚举 - 定义组件的运行状态

    This enum defines the possible states that a component can be in during
    its lifecycle, used for status tracking and error handling.

    本枚举定义了组件在其生命周期中可能处于的各种状态，用于状态跟踪和错误处理。

    Attributes:
        UNINITIALIZED: Component has been created but not initialized.
        INITIALIZING: Component is currently being initialized.
        READY: Component is initialized and ready for operation.
        RUNNING: Component is actively executing.
        ERROR: Component has encountered an error.
        STOPPED: Component has been stopped.
    """

    UNINITIALIZED = "uninitialized"
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    ERROR = "error"
    STOPPED = "stopped"
