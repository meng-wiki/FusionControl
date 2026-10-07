#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
r"""Kalman filter wrapper (filterpy) with state-space matrices for FusionControl.

轻量级卡尔曼滤波器封装（基于 filterpy）- 支持 A/B/C/D 状态空间形式

Model convention (aligned with `StateSpacePredictor`):

.. math::
    \begin{align*}
        x_{k+1} &= A x_k + B u_k + w_k \\
        z_k &= C x_k + D u_k + v_k
    \end{align*}

This implementation focuses on:
    - A minimal, readable API for common predict/update workflows
    - Runtime configuration of A/B/C/D and noise covariances (Q/R)
    - Integration with FusionControl's `FilterBase` and `SystemState`

本实现侧重：
    - 简洁可读的 predict/update 接口
    - 支持运行时配置 A/B/C/D 以及噪声协方差 Q/R
    - 与 FusionControl 的 `FilterBase` / `SystemState` 集成

Note:
    `FilterBase.update(measurement)` 只要求一个 measurement 参数；本类为了支持带输入的测量模型
    额外提供 `control_input` 参数（可选）。这不影响其作为滤波器组件的使用方式。
"""

from typing import Optional, Dict, Any, Union
import numpy as np
from filterpy.kalman import KalmanFilter as _FPKalmanFilter

from ..filter._base import FilterBase
from ..core.datatypes import SystemState


class KalmanFilter(FilterBase):
    """A thin, extensible wrapper over filterpy's KalmanFilter using A, B, C, D.

    基于 filterpy 的卡尔曼滤波器轻量封装，采用 A/B/C/D 的状态空间形式。

    Typical usage / 典型用法::

        kf = KalmanFilter(name="kf", state_dim=4, output_dim=2, input_dim=1)
        kf.configure(A=A, B=B, C=C, D=D, Q=Q, R=R)
        kf.initialize_state(x0=x0, P0=P0)
        kf.predict(control_input=u)
        kf.update(measurement=z, control_input=u)
    """

    def __init__(
        self,
        name: str,
        state_dim: int,
        output_dim: int,
        input_dim: int,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize a KalmanFilter instance.

        初始化 KalmanFilter 实例。

        Args:
            name: Filter instance name.
            state_dim: State dimension n (dim_x).
            output_dim: Measurement/output dimension p (dim_z).
            input_dim: Input dimension m (dim_u).
            config: Optional dict. Supported keys include:
                - dt: sample time (stored as metadata; filterpy itself does not use dt)

        Raises:
            ValueError: If any dimension is non-positive.
        """
        super().__init__(name, "kalman", config or {})

        if state_dim <= 0 or output_dim <= 0 or input_dim <= 0:
            raise ValueError("Invalid dimensions for KalmanFilter")

        # Expose RL-friendly names (align with StateSpacePredictor)
        self.dim_x = int(state_dim)
        self.dim_z = int(output_dim)
        self.dim_u = int(input_dim)
        self.dt = float((config or {}).get('dt', 0.0))

        # RL-friendly aliases (align with StateSpacePredictor)
        self.state_dim = self.dim_x
        self.output_dim = self.dim_z
        self.action_dim = self.dim_u
        self.input_dim = self.dim_u

        # filterpy.KalmanFilter does not take dt; keep dt as metadata here
        self._kf = _FPKalmanFilter(dim_x=self.dim_x, dim_z=self.dim_z, dim_u=self.dim_u)

        # Internal cached system matrices in A, B, C, D form
        self.A = np.eye(self.dim_x, dtype=np.float32)
        self.B = np.zeros((self.dim_x, self.dim_u), dtype=np.float32) if self.dim_u > 0 else None
        self.C = np.zeros((self.dim_z, self.dim_x), dtype=np.float32)
        self.D = np.zeros((self.dim_z, self.dim_u), dtype=np.float32) if self.dim_u > 0 else None

        # Reasonable defaults for filterpy core
        self._kf.x = np.zeros((self.dim_x, 1), dtype=np.float32)
        self._kf.P = np.eye(self.dim_x, dtype=np.float32)
        self._kf.F = self.A.copy()
        self._kf.H = self.C.copy()
        self._kf.Q = np.eye(self.dim_x, dtype=np.float32) * 1e-6
        self._kf.R = np.eye(self.dim_z, dtype=np.float32) * 1e-3
        self._kf.B = self.B.copy() if self.dim_u > 0 else None

        self._last_u: Optional[np.ndarray] = None

    # ---------------------------- Configuration ----------------------------
    def configure(
        self,
        *,
        # Preferred A, B, C, D (will override F/H/B if both provided)
        A: Optional[np.ndarray] = None,
        B: Optional[np.ndarray] = None,
        C: Optional[np.ndarray] = None,
        D: Optional[np.ndarray] = None,
        # Backward-compat (maps to A/C/B)
        F: Optional[np.ndarray] = None,
        H: Optional[np.ndarray] = None,
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None,
    ) -> None:
        """Set system/measurement matrices and noise covariances.

        设置状态空间矩阵与噪声协方差（支持 A/B/C/D 以及兼容别名 F/H）。

        Preferred inputs:
            - A, B, C, D (state-space form)
            - For backward compatibility: F -> A, H -> C

        Args:
            A: State transition matrix, shape (dim_x, dim_x).
            B: Input matrix, shape (dim_x, dim_u).
            C: Output matrix, shape (dim_z, dim_x).
            D: Direct feed-through matrix, shape (dim_z, dim_u).
            F: Alias of A.
            H: Alias of C.
            Q: Process noise covariance, shape (dim_x, dim_x).
            R: Measurement noise covariance, shape (dim_z, dim_z).

        Raises:
            ValueError: If any provided matrix has an unexpected shape.
        """
        # Map legacy to new if new not provided
        if A is None and F is not None:
            A = F
        if C is None and H is not None:
            C = H

        if A is not None:
            self.A = self._as_array(A, (self.dim_x, self.dim_x))
            self._kf.F = self.A.copy()
        if C is not None:
            self.C = self._as_array(C, (self.dim_z, self.dim_x))
            self._kf.H = self.C.copy()
        if Q is not None:
            self._kf.Q = self._as_array(Q, (self.dim_x, self.dim_x))
        if R is not None:
            self._kf.R = self._as_array(R, (self.dim_z, self.dim_z))
        if self.dim_u > 0 and B is not None:
            self.B = self._as_array(B, (self.dim_x, self.dim_u))
            self._kf.B = self.B.copy()
        if self.dim_u > 0 and D is not None:
            self.D = self._as_array(D, (self.dim_z, self.dim_u))
        # keep last to avoid accidental duplication
        if Q is not None:
            self._kf.Q = self._as_array(Q, (self.dim_x, self.dim_x))
        if R is not None:
            self._kf.R = self._as_array(R, (self.dim_z, self.dim_z))
        if self.dim_u > 0 and B is not None:
            self._kf.B = self._as_array(B, (self.dim_x, self.dim_u))

    def initialize_state(self, *, x0: Union[np.ndarray, list], P0: Optional[np.ndarray] = None) -> None:
        """Initialize state mean and covariance.

        初始化状态均值与协方差。

        Args:
            x0: Initial state mean, shape (dim_x,) or compatible.
            P0: Optional initial covariance, shape (dim_x, dim_x).

        Raises:
            ValueError: If P0 shape mismatches.
        """
        x0_arr = np.atleast_2d(np.asarray(x0, dtype=np.float32)).reshape(self.dim_x, 1)
        self._kf.x = x0_arr
        if P0 is not None:
            self._kf.P = self._as_array(P0, (self.dim_x, self.dim_x))

    # ----------------------- Predict / Update interface ---------------------
    def predict(self, control_input: Optional[Union[np.ndarray, list]] = None) -> SystemState:
        """Run the prediction step.

        执行预测步骤（时间更新）。

        Args:
            control_input: Optional control input u, shape (dim_u,) or (dim_u,1).
                If omitted and a previous u exists, the previous u will be reused.

        Returns:
            predicted_state: Predicted state as `SystemState`.
        """
        u = None
        if self.dim_u > 0:
            if control_input is not None:
                u = np.atleast_2d(np.asarray(control_input, dtype=np.float32)).reshape(self.dim_u, 1)
                self._last_u = u
            elif self._last_u is not None:
                u = self._last_u
        self._kf.predict(u=u)
        return self._to_system_state()

    def update(
        self,
        measurement: Union[np.ndarray, list, SystemState],
        control_input: Optional[Union[np.ndarray, list]] = None,
    ) -> SystemState:
        """Update filter with a new measurement (measurement update).

        使用新的测量更新滤波器（观测更新）。

        Args:
            measurement: Measurement input. Supported types:
                - `SystemState`: uses `timestamp` and `vector` as measurement
                - `np.ndarray` or list: measurement vector

                Expected shape: (dim_z,) or (dim_z, 1) after reshaping.
            control_input: Optional control input u. If provided (and D exists),
                applies the measurement model adjustment: z_eff = z - D u.

        Returns:
            estimated_state: Updated estimated state as `SystemState`.

        Raises:
            ValueError: If measurement type is unsupported or shapes are incompatible.
        """
        timestamp = None
        if isinstance(measurement, SystemState):
            z = measurement.to_numpy()
            timestamp = measurement.timestamp
        elif isinstance(measurement, (np.ndarray, list)):
            z = np.asarray(measurement, dtype=np.float32)
        else:
            raise ValueError(f"Invalid measurement type: {type(measurement)}")

        z = np.atleast_2d(np.asarray(z, dtype=np.float32)).reshape(self.dim_z, 1)
        u = None
        if self.dim_u > 0:
            if control_input is not None:
                u = np.atleast_2d(np.asarray(control_input, dtype=np.float32)).reshape(self.dim_u, 1)
                self._last_u = u
            elif self._last_u is not None:
                u = self._last_u
        # Account for D u in measurement model
        if u is not None and self.D is not None and self.D.size > 0:
            z = z - (self.D @ u)
        self._kf.update(z)
        self.estimated_state = self._to_system_state(timestamp=timestamp)
        return self.estimated_state

    # ---------------------------- Helper methods ---------------------------
    def _to_system_state(self, timestamp: Optional[float] = None) -> SystemState:
        """Convert internal state mean to `SystemState`.

        将内部状态均值转换为 `SystemState`。

        Args:
            timestamp: Optional timestamp.

        Returns:
            SystemState with vector shape (dim_x,).
        """
        x = np.asarray(self._kf.x, dtype=np.float32).reshape(self.dim_x)
        return SystemState(timestamp=0.0 if timestamp is None else float(timestamp), vector=x)

    @staticmethod
    def _as_array(arr: Union[np.ndarray, list], shape: Optional[tuple] = None) -> np.ndarray:
        """Convert input to float32 numpy array with optional shape check.

        将输入转换为 float32 numpy 数组，并可选进行形状检查。

        Args:
            arr: Input array-like.
            shape: Expected shape.

        Returns:
            out: numpy array.

        Raises:
            ValueError: If shape check fails.
        """
        out = np.asarray(arr, dtype=np.float32)
        if shape is not None and out.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {out.shape}")
        return out

    # ------------------------- Introspection helpers ------------------------
    def get_model_info(self) -> Dict[str, Any]:
        """Return model matrices and basic config for debugging/compatibility.

        返回模型矩阵与基础配置（用于调试/兼容性）。
        """
        return {
            'A': self.A,
            'B': self.B,
            'C': self.C,
            'D': self.D,
            'dt': self.dt,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'output_dim': self.output_dim,
        }

    # --------------------- ComponentBase required methods -------------------
    def initialize(self) -> bool:
        """Initialize filter internals (ComponentBase interface).

        初始化滤波器内部资源（ComponentBase 接口实现；当前为 no-op）。
        """
        return True

    def reset(self) -> None:
        """Reset filter state.

        重置滤波器状态（估计均值/协方差、上一次控制输入等）。
        """
        self._kf.x = np.zeros((self.dim_x, 1), dtype=np.float32)
        self._kf.P = np.eye(self.dim_x, dtype=np.float32)
        self._last_u = None
        self.estimated_state = None

    def get_status(self) -> Dict[str, Any]:
        """Return current filter status including mean/covariance.

        返回当前滤波器状态（包含均值/协方差与模型信息）。
        """
        return {
            **self.get_model_info(),
            'x': np.asarray(self._kf.x).reshape(-1),
            'P': np.asarray(self._kf.P),
        }


