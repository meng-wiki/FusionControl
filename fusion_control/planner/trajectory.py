# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/22
# @maintainer: liutianyuan@enn.cn
#
"""Trajectory generator classes for reference signal generation.

轨迹生成器模块 - 基于 waypoints 生成多维参考轨迹

This module provides trajectory generation utilities for control systems,
including waypoint-based interpolation and common signal patterns.

本模块提供控制系统的轨迹生成工具，包括基于路点的插值和常用信号模式。

The module includes:
    - TrajectoryGenerator: Abstract base class defining the trajectory interface
    - WaypointTrajectory: Linear interpolation between discrete waypoints
    - Factory methods for common patterns (constant, step, ramp)

模块包含：
    - TrajectoryGenerator: 定义轨迹接口的抽象基类
    - WaypointTrajectory: 离散路点之间的线性插值
    - 常用模式的工厂方法（常值、阶跃、斜坡）

Example:
    Creating and using trajectories::

        from fusion_control.planner import WaypointTrajectory
        
        # Define waypoints: [(t, [y0, y1, ...]), ...]
        waypoints = [
            (0.0, [0.0, 0.0, 1.0]),
            (0.5, [1.0, 0.5, 1.0]),
            (1.0, [1.0, 1.0, 0.0]),
        ]
        
        traj = WaypointTrajectory(waypoints, output_dim=3)
        
        # Get value at specific time
        y = traj.at(0.25)  # -> [0.5, 0.25, 1.0]
        
        # Generate discrete trajectory sequence
        refs = traj.generate(dt=0.01, max_steps=100)
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Union, Optional
import numpy as np


class TrajectoryGenerator(ABC):
    """Abstract base class for trajectory generators.

    轨迹生成器抽象基类

    This class defines the standard interface for trajectory generation,
    including methods for querying values at specific times and generating
    discrete sequences.

    本类定义轨迹生成的标准接口，包括查询特定时刻值和生成离散序列的方法。

    Attributes:
        output_dim: Output dimension of the trajectory.
        dtype: Data type for trajectory values.

    属性：
        output_dim: 轨迹的输出维度
        dtype: 轨迹值的数据类型
    """

    def __init__(self, output_dim: int, dtype=np.float64):
        """Initialize trajectory generator.

        初始化轨迹生成器

        Args:
            output_dim: Output dimension.
            dtype: Data type for values. Defaults to np.float64.

        参数：
            output_dim: 输出维度
            dtype: 数据类型，默认为 np.float64
        """
        self.output_dim = output_dim
        self.dtype = dtype

    @abstractmethod
    def at(self, t: float) -> np.ndarray:
        """Get trajectory value at specified time.

        获取指定时刻的轨迹值

        Args:
            t: Time in seconds.

        参数：
            t: 时间（秒）

        Returns:
            y: Trajectory value, shape (output_dim,).

        返回：
            y: 轨迹值，形状 (output_dim,)
        """
        pass

    def generate(self, dt: float, max_steps: int, t_start: float = 0.0) -> List[np.ndarray]:
        """Generate discrete trajectory sequence.

        生成离散时间轨迹序列

        Args:
            dt: Time step in seconds.
            max_steps: Number of steps.
            t_start: Start time in seconds. Defaults to 0.0.

        参数：
            dt: 时间步长（秒）
            max_steps: 步数
            t_start: 起始时间（秒），默认为 0.0

        Returns:
            refs: List of trajectory values, each with shape (output_dim,).

        返回：
            refs: 轨迹值列表，每个形状为 (output_dim,)
        """
        refs = []
        for k in range(max_steps):
            t = t_start + k * dt
            refs.append(self.at(t))
        return refs

    def generate_array(self, dt: float, max_steps: int, t_start: float = 0.0) -> np.ndarray:
        """Generate discrete trajectory as numpy array.

        生成离散时间轨迹数组

        Args:
            dt: Time step in seconds.
            max_steps: Number of steps.
            t_start: Start time in seconds. Defaults to 0.0.

        参数：
            dt: 时间步长（秒）
            max_steps: 步数
            t_start: 起始时间（秒），默认为 0.0

        Returns:
            refs: Trajectory array, shape (max_steps, output_dim).

        返回：
            refs: 轨迹数组，形状 (max_steps, output_dim)
        """
        refs = self.generate(dt, max_steps, t_start)
        return np.array(refs, dtype=self.dtype)

    @property
    def duration(self) -> float:
        """Trajectory duration in seconds. 轨迹持续时间（秒）"""
        return 0.0


class WaypointTrajectory(TrajectoryGenerator):
    """Waypoint-based trajectory generator with linear interpolation.

    基于路点的轨迹生成器，使用线性插值

    This class generates smooth trajectories by linearly interpolating
    between discrete waypoints. It supports multiple input formats and
    provides factory methods for common signal patterns.

    本类通过在离散路点之间进行线性插值来生成平滑轨迹。
    支持多种输入格式，并提供常用信号模式的工厂方法。

    Attributes:
        output_dim: Output dimension of the trajectory.
        method: Interpolation method (currently only "linear").
        n_waypoints: Number of waypoints.
        t_start: Start time of the trajectory.
        t_end: End time of the trajectory.
        duration: Total duration of the trajectory.

    属性：
        output_dim: 轨迹的输出维度
        method: 插值方法（目前仅支持 "linear"）
        n_waypoints: 路点数量
        t_start: 轨迹起始时间
        t_end: 轨迹结束时间
        duration: 轨迹总持续时间

    Example:
        Basic usage::

            # Using tuple list format
            waypoints = [
                (0.0, [0.0, 1.0]),
                (1.0, [2.0, 3.0]),
            ]
            traj = WaypointTrajectory(waypoints)

            # Using numpy array format
            waypoints = np.array([
                [0.0, 0.0, 1.0],  # [time, y0, y1]
                [1.0, 2.0, 3.0],
            ])
            traj = WaypointTrajectory(waypoints)

            # Factory methods
            traj = WaypointTrajectory.constant([1.0, 2.0], duration=1.0)
            traj = WaypointTrajectory.step([0.0], [1.0], step_time=0.5)
            traj = WaypointTrajectory.ramp([0.0], [1.0], ramp_end=0.5)
    """
    
    def __init__(
        self,
        waypoints: Union[List[Tuple[float, List[float]]], np.ndarray],
        output_dim: Optional[int] = None,
        method: str = "linear",
        dtype=np.float64,
    ):
        """Initialize waypoint trajectory generator.

        初始化路点轨迹生成器

        Args:
            waypoints: Waypoint data, supports two formats:
                - List of tuples: [(t0, [y0, y1, ...]), (t1, [y0, y1, ...]), ...]
                - np.ndarray: shape (n_waypoints, 1 + output_dim), first column is time
            output_dim: Output dimension (inferred from waypoints if None).
            method: Interpolation method, currently supports "linear".
            dtype: Data type for values.

        参数：
            waypoints: 路点数据，支持两种格式：
                - 元组列表: [(t0, [y0, y1, ...]), (t1, [y0, y1, ...]), ...]
                - np.ndarray: 形状 (n_waypoints, 1 + output_dim)，第一列为时间
            output_dim: 输出维度（若为 None，从 waypoints 推断）
            method: 插值方法，目前支持 "linear"（线性插值）
            dtype: 数据类型
        """
        # 解析 waypoints
        self._times, self._values = self._parse_waypoints(waypoints)
        
        # 推断或验证 output_dim
        inferred_dim = self._values.shape[1]
        if output_dim is None:
            output_dim = inferred_dim
        elif output_dim != inferred_dim:
            raise ValueError(
                f"output_dim ({output_dim}) 与 waypoints 维度 ({inferred_dim}) 不匹配"
            )
        
        super().__init__(output_dim, dtype)
        
        self.method = method
        self._validate()
    
    def _parse_waypoints(
        self, waypoints: Union[List[Tuple[float, List[float]]], np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Parse waypoints into time and value arrays. 解析路点为时间和值数组"""
        if isinstance(waypoints, np.ndarray):
            # Array format: (n_waypoints, 1 + output_dim)
            if waypoints.ndim != 2 or waypoints.shape[1] < 2:
                raise ValueError(
                    f"waypoints array should be (n, 1+output_dim), got {waypoints.shape}"
                )
            times = waypoints[:, 0].astype(np.float64)
            values = waypoints[:, 1:].astype(np.float64)
        else:
            # List format: [(t, [y0, y1, ...]), ...]
            if not waypoints:
                raise ValueError("waypoints cannot be empty")
            times = np.array([wp[0] for wp in waypoints], dtype=np.float64)
            values = np.array([wp[1] for wp in waypoints], dtype=np.float64)

        return times, values

    def _validate(self):
        """Validate waypoints. 验证路点有效性"""
        if len(self._times) < 2:
            raise ValueError("waypoints must have at least 2 points")

        # Check strictly increasing time
        if not np.all(np.diff(self._times) > 0):
            raise ValueError("waypoints times must be strictly increasing")

    def at(self, t: float) -> np.ndarray:
        """Get trajectory value at specified time using linear interpolation.

        获取指定时刻的轨迹值（线性插值）

        Args:
            t: Time in seconds.

        参数：
            t: 时间（秒）

        Returns:
            y: Trajectory value, shape (output_dim,).

        返回：
            y: 轨迹值，形状 (output_dim,)
        """
        y = np.zeros(self.output_dim, dtype=self.dtype)
        for i in range(self.output_dim):
            y[i] = np.interp(t, self._times, self._values[:, i])
        return y

    @property
    def duration(self) -> float:
        """Trajectory duration in seconds. 轨迹持续时间（秒）"""
        return float(self._times[-1] - self._times[0])

    @property
    def t_start(self) -> float:
        """Trajectory start time. 轨迹起始时间"""
        return float(self._times[0])

    @property
    def t_end(self) -> float:
        """Trajectory end time. 轨迹结束时间"""
        return float(self._times[-1])

    @property
    def times(self) -> np.ndarray:
        """Time points array. 时间点数组"""
        return self._times.copy()

    @property
    def values(self) -> np.ndarray:
        """Values array, shape (n_waypoints, output_dim). 值数组"""
        return self._values.copy()

    @property
    def n_waypoints(self) -> int:
        """Number of waypoints. 路点数量"""
        return len(self._times)
    
    def __repr__(self) -> str:
        return (
            f"WaypointTrajectory(output_dim={self.output_dim}, "
            f"n_waypoints={self.n_waypoints}, "
            f"duration={self.duration:.3f}s)"
        )
    
    # ==================== Factory Methods / 工厂方法 ====================

    @classmethod
    def from_array(
        cls,
        times: np.ndarray,
        values: np.ndarray,
        method: str = "linear",
    ) -> "WaypointTrajectory":
        """Create trajectory from time and value arrays.

        从时间和值数组构造轨迹

        Args:
            times: Time array, shape (n_waypoints,).
            values: Value array, shape (n_waypoints, output_dim).
            method: Interpolation method.

        参数：
            times: 时间数组，形状 (n_waypoints,)
            values: 值数组，形状 (n_waypoints, output_dim)
            method: 插值方法

        Returns:
            WaypointTrajectory instance.

        返回：
            WaypointTrajectory 实例
        """
        times = np.asarray(times, dtype=np.float64).reshape(-1)
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        # Combine into (n, 1+output_dim) format
        waypoints = np.column_stack([times, values])
        return cls(waypoints, method=method)

    @classmethod
    def constant(
        cls,
        value: Union[float, List[float], np.ndarray],
        duration: float = 1.0,
    ) -> "WaypointTrajectory":
        """Create constant trajectory.

        创建常值轨迹

        Args:
            value: Constant value (scalar or vector).
            duration: Duration in seconds.

        参数：
            value: 常值（标量或向量）
            duration: 持续时间（秒）

        Returns:
            WaypointTrajectory instance.

        返回：
            WaypointTrajectory 实例
        """
        value = np.atleast_1d(np.asarray(value, dtype=np.float64))
        waypoints = [
            (0.0, value.tolist()),
            (duration, value.tolist()),
        ]
        return cls(waypoints)
    
    @classmethod
    def step(
        cls,
        initial: Union[float, List[float], np.ndarray],
        final: Union[float, List[float], np.ndarray],
        step_time: float,
        duration: float = 1.0,
    ) -> "WaypointTrajectory":
        """Create step trajectory.

        创建阶跃轨迹

        Args:
            initial: Initial value (scalar or vector).
            final: Final value (scalar or vector).
            step_time: Step time in seconds.
            duration: Total duration in seconds.

        参数：
            initial: 初始值（标量或向量）
            final: 最终值（标量或向量）
            step_time: 阶跃时刻（秒）
            duration: 总持续时间（秒）

        Returns:
            WaypointTrajectory instance.

        返回：
            WaypointTrajectory 实例
        """
        initial = np.atleast_1d(np.asarray(initial, dtype=np.float64))
        final = np.atleast_1d(np.asarray(final, dtype=np.float64))

        eps = 1e-9  # Small time offset to simulate step

        # Build waypoints, avoiding duplicate time points
        waypoints = []
        if step_time > eps:
            waypoints.append((0.0, initial.tolist()))
            waypoints.append((step_time - eps, initial.tolist()))
        else:
            waypoints.append((0.0, initial.tolist()))

        waypoints.append((step_time, final.tolist()))

        if duration > step_time:
            waypoints.append((duration, final.tolist()))

        return cls(waypoints)

    @classmethod
    def ramp(
        cls,
        initial: Union[float, List[float], np.ndarray],
        final: Union[float, List[float], np.ndarray],
        ramp_start: float = 0.0,
        ramp_end: float = 1.0,
        duration: Optional[float] = None,
    ) -> "WaypointTrajectory":
        """Create ramp trajectory.

        创建斜坡轨迹

        Args:
            initial: Initial value (scalar or vector).
            final: Final value (scalar or vector).
            ramp_start: Ramp start time in seconds.
            ramp_end: Ramp end time in seconds.
            duration: Total duration in seconds (equals ramp_end if None).

        参数：
            initial: 初始值（标量或向量）
            final: 最终值（标量或向量）
            ramp_start: 斜坡起始时刻（秒）
            ramp_end: 斜坡结束时刻（秒）
            duration: 总持续时间（秒），若为 None 则等于 ramp_end

        Returns:
            WaypointTrajectory instance.

        返回：
            WaypointTrajectory 实例
        """
        initial = np.atleast_1d(np.asarray(initial, dtype=np.float64))
        final = np.atleast_1d(np.asarray(final, dtype=np.float64))

        if duration is None:
            duration = ramp_end

        # Build waypoints, avoiding duplicate time points
        waypoints = []
        waypoints.append((0.0, initial.tolist()))
        if ramp_start > 0.0:
            waypoints.append((ramp_start, initial.tolist()))
        waypoints.append((ramp_end, final.tolist()))
        if duration > ramp_end:
            waypoints.append((duration, final.tolist()))

        return cls(waypoints)
