# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
r"""Incremental (Delta) PID controllers for FusionControl framework.

增量式（Delta）PID 控制模块 - FusionControl 框架中的增量式 PID 控制器集合

This module provides incremental (delta-form) PID controllers for both SISO and MIMO
systems. The incremental form updates the control action by accumulating a control
increment:

.. math::
    u(k) = u(k-1) + \Delta u(k)

With a typical delta-PID increment:

.. math::
    \begin{align*}
        \Delta u(k) & = K_p (e(k) - e(k-1)) \\
        & + K_i e(k) dt \\
        & + K_d (e(k) - 2e(k-1) + e(k-2)) / dt
    \end{align*}

where :math:`e(k) = target(k) - observation(k)`.

本模块实现增量式 PID：每一步输出在上一时刻输出的基础上叠加“增量”，并支持 SISO 与 MIMO 版本。

Example:
    Create and use SISO DeltaPID:

    .. code-block:: python

        ctrl = DeltaPID(
            name="delta_pid",
            config={
                "kp": 1.0,
                "ki": 0.1,
                "kd": 0.0,
                "dt": 0.01,  # or "time_step"
                "action_low": -1.0,
                "action_high": 1.0,
            },
        )
        u = ctrl.policy(np.array([obs]), np.array([target]))

"""

from typing import Dict, Any, Optional, List, Union
import numpy as np

from ..base_controller import BaseController

class DeltaPID(BaseController):
    r"""Incremental (delta-form) PID controller (SISO).

    增量式 PID 控制器（SISO）。

    Control law:

    .. math::
        \begin{align*}
        u(k) &= u(k-1) + Δu(k) \\
        Δu(k) & = K_p * (e(k) - e(k-1)) \\
              & + K_i * e(k) * dt \\
              & + K_d * (e(k) - 2e(k-1) + e(k-2)) / dt
        \end{align*}

    where :math:`e(k) = target(k) - observation(k)`

    Notes:
        - This implementation is SISO: it forces action_dim=1 and observation_dim=1.
        - If dt/time_step is not provided, a default of 0.01 is used (with a warning).
    """
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Any = None):
        """Initialize the DeltaPID controller.

        初始化增量式 PID 控制器（SISO）。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Common keys:
                - kp, ki, kd: PID gains
                - dt or time_step: sample time
                - action_low, action_high: action bounds
                - dtype: numpy dtype
            predictor: Unused (kept for interface compatibility).
        """
        if config is None:
            config = {}
        config.update({
            'action_dim': 1,
            'observation_dim': 1,
        })

        super().__init__(name, config, predictor)

        # 采样时间
        if self.time_step is None:
            self.logger.warning("Time step is not specified for PID controller! Using default time step.")
            self.time_step = 0.01

        # PID参数
        self.kp = self.config.get('kp', 1.0)
        self.ki = self.config.get('ki', 0.0)
        self.kd = self.config.get('kd', 0.0)

        # 限制参数
        # 增量式通常不需要积分限幅，但输出需要限幅

        self.reset()

        self.logger.info(f"Incremental PID gains: P={self.kp}, I={self.ki}, D={self.kd}")

    def reset(self):
        """Reset internal state.

        重置内部状态（历史误差与历史输出）。

        Returns:
            True if reset succeeds, False otherwise.
        """
        try:
            self._previous_error = None
            self._previous_previous_error = None
            self._previous_output = np.zeros((1,), dtype=self.dtype)
            self.status = self.config.get('initial_status', 'ready')
            self.logger.info(f"Controller '{self.name}' initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize Controller '{self.name}': {e}")
            return False

    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action using incremental PID.

        计算增量式 PID 控制输出。

        Args:
            observation: Current observation, shape compatible with (1,) for SISO.
            target: Target value, shape compatible with (1,) for SISO.
            info: Optional extra info (unused).

        Returns:
            action: Control action after clipping to action bounds, shape (1,).
        """
        error = target - observation

        prev_error = self._previous_error if self._previous_error is not None else np.zeros_like(error)
        prev_prev_error = self._previous_previous_error if self._previous_previous_error is not None else np.zeros_like(error)

        p_term = self.kp * (error - prev_error)
        i_term = self.ki * error * self.dt
        d_term = self.kd * (error - 2 * prev_error + prev_prev_error) / self.dt

        delta_u = p_term + i_term + d_term
        control_output = self._previous_output + delta_u

        # Update state
        self._previous_previous_error = prev_error
        self._previous_error = error

        # --- 输出限幅 ---
        action = np.clip(control_output, self.action_space.low, self.action_space.high)

        # 增量式 PID 的抗饱和通常很简单：如果输出被截断，反算 _previous_output 防止虚增
        # 这里简单处理：直接更新 _previous_output 为实际执行的 action
        self._previous_output = action

        return action.flatten()

    def update_params(self, params: Dict[str, Any]):
        """Update PID gains.

        更新 PID 参数。

        Args:
            params: Dictionary that may contain kp/ki/kd.
        """
        self.kp = params.get('kp', self.kp)
        self.ki = params.get('ki', self.ki)
        self.kd = params.get('kd', self.kd)
        self.logger.info(f"PID parameters updated.")

    def get_status(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'control_strategy': 'increment_pid',
            'status': self.status,
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd,
            'previous_output': self._previous_output,
            'sample_time': self.time_step
        }

class MIMO_DeltaPID(BaseController):
    """Incremental (delta-form) PID controller for MIMO systems.

    多输入多输出（MIMO）增量式 PID 控制器。

    This controller supports both:
        - Standard MIMO gains in action space: (action_dim × observation_dim)
        - A mixing matrix `ko` to map observation-space PID terms to actions. When `ko`
          is provided, PID gains are expected in observation space (observation_dim × observation_dim).

    Notes:
        - If dt/time_step is not provided, a default of 0.01 is used (with a warning).
        - Output is clipped to action bounds, and accumulated output is updated to match
          clipped action (simple anti-windup-like behavior).
    """
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Any = None):
        """Initialize the MIMO DeltaPID controller.

        初始化 MIMO 增量式 PID 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Common keys:
                - ko: optional mixing matrix
                - kp, ki, kd: gain matrices (shape depends on ko)
                - dt or time_step: sample time
                - action_low, action_high: action bounds
                - dtype: numpy dtype
            predictor: Unused (kept for interface compatibility).

        Raises:
            ValueError: If gain matrices shapes are inconsistent with dimensions.
        """
        super().__init__(name, config, predictor)

        if self.time_step is None:
            self.logger.warning("Time step is not specified! Using default.")
            self.time_step = 0.01

        # Ko Matrix
        self.ko = self.get_normalized_matrix(self.config.get('ko'))

        # PID Matrices
        kp = self.get_normalized_matrix(self.config.get('kp'))
        ki = self.get_normalized_matrix(self.config.get('ki'))
        kd = self.get_normalized_matrix(self.config.get('kd'))

        # Default identity/zeros if not provided
        if self.ko is None:
            # Standard MIMO: Act x Obs
            default_shape = (self.action_dim, self.observation_dim)
            default_kp = np.eye(self.action_dim, self.observation_dim)
        else:
            # With mixing matrix: Obs x Obs
            default_shape = (self.observation_dim, self.observation_dim)
            default_kp = np.eye(self.observation_dim)

        self.kp = default_kp if kp is None else kp
        self.ki = np.zeros(default_shape) if ki is None else ki
        self.kd = np.zeros(default_shape) if kd is None else kd

        self.check_matrix(self.kp)
        self.check_matrix(self.ki)
        self.check_matrix(self.kd)

        self.reset()

        self.logger.info(f"MIMO Incremental PID initialized.")

    def reset(self) -> bool:
        """Reset internal state.

        重置内部状态（历史误差与历史输出）。

        Returns:
            True if reset succeeds, False otherwise.
        """
        try:
            self._previous_error: Optional[np.ndarray] = None
            self._previous_previous_error: Optional[np.ndarray] = None
            self._previous_output = np.zeros(self.action_dim, dtype=self.dtype)
            self.status = self.config.get('initial_status', 'ready')
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize: {e}")
            return False

    def check_matrix(self, matrix: np.ndarray) -> bool:
        """Validate gain matrix shape based on whether ko is present.

        校验增益矩阵形状：若存在 ko，则增益应为 obs_dim×obs_dim；否则应为 act_dim×obs_dim。

        Args:
            matrix: Gain matrix to validate.

        Raises:
            ValueError: If the matrix has an unexpected shape.
        """
        if self.ko is not None:
            if self.ko.shape[0] != self.action_dim or self.ko.shape[1] != self.observation_dim:
                raise ValueError(f"ko matrix shape mismatch")
            if matrix.shape[0] != matrix.shape[1] or self.observation_dim != matrix.shape[0]:
                raise ValueError(f"Gain matrices shape mismatch (should be obs_dim x obs_dim when ko is present)")
        else:
            if matrix.shape[0] != self.action_dim or matrix.shape[1] != self.observation_dim:
                raise ValueError(f"Gain matrices shape mismatch (should be act_dim x obs_dim)")

    def get_normalized_matrix(self, matrix: Union[np.ndarray, List[float]] = None) -> np.ndarray:
        """Normalize input to a 2D numpy matrix.

        将输入规范化为二维矩阵：
            - 1D 向量会转成对角阵
            - 2D 保持不变

        Args:
            matrix: None, list, or numpy array.

        Returns:
            A 2D numpy array or None if input is None.

        Raises:
            ValueError: If input is neither 1D nor 2D.
        """
        if matrix is None: return None
        if self.action_dim == 1 or self.observation_dim == 1:
            matrix = np.array(matrix, dtype=self.dtype)
        else:
            matrix = np.array(matrix, dtype=self.dtype).squeeze()
        if matrix.ndim == 1: return np.diag(matrix)
        elif matrix.ndim == 2: return matrix
        else: raise ValueError(f"Matrix must be 1D or 2D")

    def policy(self, observation: np.ndarray, target: np.ndarray = None, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute MIMO incremental PID control action.

        计算 MIMO 增量式 PID 控制输出。

        Args:
            observation: Current observation vector, shape (observation_dim,).
            target: Target vector, shape (observation_dim,).
            info: Optional extra info (unused).

        Returns:
            action: Clipped action vector, shape (action_dim,).
        """
        error = target - observation

        prev_error = self._previous_error if self._previous_error is not None else np.zeros_like(error)
        prev_prev_error = self._previous_previous_error if self._previous_previous_error is not None else np.zeros_like(error)

        # Terms in Observation Space
        p_diff = error - prev_error
        i_diff = error * self.dt
        d_diff = (error - 2 * prev_error + prev_prev_error) / self.dt

        # Map to Action Space or Intermediate
        p_term = self.kp @ p_diff
        i_term = self.ki @ i_diff
        d_term = self.kd @ d_diff

        delta_u = p_term + i_term + d_term

        if self.ko is not None:
            delta_u = self.ko @ delta_u

        control_output = self._previous_output + delta_u

        # Update state
        self._previous_previous_error = prev_error
        self._previous_error = error

        action = np.clip(control_output, self.action_space.low, self.action_space.high)

        # Anti-windup-like behavior for incremental: Update accumulated output to match limited action
        self._previous_output = action

        return action

    def update_params(self, params: Dict[str, Any]):
        """Update gain matrices.

        更新增益矩阵（kp/ki/kd）。

        Args:
            params: Dictionary that may contain kp/ki/kd.
        """
        self.kp = self.get_normalized_matrix(params.get('kp', self.kp))
        self.ki = self.get_normalized_matrix(params.get('ki', self.ki))
        self.kd = self.get_normalized_matrix(params.get('kd', self.kd))
        self.logger.info(f"MIMO PID parameters updated.")

    def get_status(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'control_strategy': 'mimo_increment_pid',
            'status': self.status,
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd,
            'previous_output': self._previous_output,
        }
