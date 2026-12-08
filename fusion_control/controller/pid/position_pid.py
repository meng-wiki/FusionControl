# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Position-form PID controllers for FusionControl framework.

位置式 PID 控制模块 - FusionControl 框架中的位置式 PID 控制器集合

This module provides position-form PID controllers for both SISO and MIMO systems.
The position form computes the control action directly from proportional, integral,
and derivative terms:

    $$u(k) = P(k) + I(k) + D(k)$$

where:
    - $$e(k) = target(k) - observation(k)$$
    - $$P(k) = K_p e(k)$$
    - $$I(k) = I(k-1) + K_i e(k) dt$$
    - $$D(k) = K_d (e(k) - e(k-1)) / dt$$

本模块实现位置式 PID：直接计算比例/积分/微分项并相加得到控制输出；提供 SISO 与 MIMO 版本，
并支持积分限幅、微分滤波与简单抗积分饱和（anti-windup）。

Example:
    Create and use SISO PositionPID::

        ctrl = PositionPID(
            name="pos_pid",
            config={
                "kp": 1.0,
                "ki": 0.1,
                "kd": 0.01,
                "dt": 0.01,  # or "time_step"
                "action_low": -1.0,
                "action_high": 1.0,
                "integral_limit": 10.0,
                "derivative_filter_alpha": 0.9,
                "anti_windup": True,
            },
        )
        u = ctrl.policy(np.array([obs]), np.array([target]))
"""
from typing import Dict, Any, Optional, List, Union
import numpy as np

from ..base_controller import BaseController

class PositionPID(BaseController):
    """Position-form PID controller (SISO).

    位置式 PID 控制器（SISO）。

    This controller is stateful: it maintains the integral state and previous error
    (and a filtered derivative state if enabled).

    Notes:
        - This implementation is SISO: it forces action_dim=1 and observation_dim=1.
        - If dt/time_step is not provided, a default of 0.01 is used (with a warning).
    """
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Any = None):
        """Initialize the PositionPID controller.

        初始化位置式 PID 控制器（SISO）。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Common keys:
                - kp, ki, kd: PID gains
                - dt or time_step: sample time
                - action_low, action_high: action bounds
                - integral_limit: optional integral clamping bound
                - derivative_filter_alpha: derivative low-pass coefficient in [0,1]
                - anti_windup: whether to apply simple anti-windup adjustment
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
        self.integral_limit = self.config.get('integral_limit', None)
        self.derivative_filter_alpha = self.config.get('derivative_filter_alpha', 1.0)
        # 抗积分饱和
        self.anti_windup = self.config.get('anti_windup', True)
        
        # PID内部默认参数初始化
        self.reset()
        
        self.logger.info(f"PID gains: P={self.kp}, I={self.ki}, D={self.kd}")

    def reset(self):
        """Reset internal PID state.

        重置积分项、历史误差与微分滤波状态（通常在每个 episode 开始时调用）。

        Returns:
            True if reset succeeds, False otherwise.
        """
        try:
            self._integral_error = np.zeros((1,), dtype=self.dtype)
            self._previous_error = None
            self._filtered_derivative = np.zeros((1,), dtype=self.dtype)
            self.status = self.config.get('initial_status', 'ready')
            self.logger.info(f"PID Controller '{self.name}' initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize PID Controller '{self.name}': {e}")
            return False

    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action using position-form PID.

        计算位置式 PID 控制输出。

        Args:
            observation: Current observation, shape compatible with (1,) for SISO.
            target: Target value, shape compatible with (1,) for SISO.
            info: Optional extra information (unused).

        Returns:
            action: Control action after clipping to action bounds, shape (1,).
        """
        error = target - observation
        
        # --- 位置式 PID (Standard) ---
        # --- 比例项 ---
        proportional = self.kp * error
        
        # --- 积分项 ---
        if self.ki != 0:
            self._integral_error += error * self.dt
            # 积分限幅
            if self.integral_limit is not None:
                self._integral_error = np.clip(self._integral_error, -self.integral_limit, self.integral_limit)
            integral = self.ki * self._integral_error
        else:
            integral = np.zeros_like(error)
        
        # --- 微分项 ---
        if self.kd != 0:
            if self._previous_error is not None:
                derivative_raw = (error - self._previous_error) / self.dt
                # 微分滤波
                self._filtered_derivative = (self.derivative_filter_alpha * derivative_raw + 
                                           (1 - self.derivative_filter_alpha) * self._filtered_derivative)
                derivative = self.kd * self._filtered_derivative
            else:
                derivative = np.zeros_like(error)
        else:
            derivative = np.zeros_like(error)
            
        self._previous_error = error.copy()
    
        # --- 总PID控制输出 ---
        control_output = proportional + integral + derivative
        
        # --- 输出限幅和抗饱和 ---
        action = np.clip(control_output, self.action_space.low, self.action_space.high)
        
        # 抗积分饱和
        if self.anti_windup and self.ki != 0:
            saturation_error = action - control_output
            # 如果发生饱和，调整积分项
            self._integral_error -= saturation_error / (self.ki * self.dt) if self.ki != 0 else np.zeros_like(saturation_error)

        return action.flatten() # 确保返回正确的形状

    def update_params(self, params: Dict[str, Any]):
        """Update PID gains.

        更新 PID 参数（kp/ki/kd）。

        Args:
            params: Dictionary that must include 'kp', 'ki', 'kd'.
        """
        self.set_pid_parameters(params['kp'], params['ki'], params['kd'])
        self.logger.info(f"PID parameters updated.")
    
    # --- 附加功能 (非 BaseController 标准接口) ---
    def set_pid_parameters(self, kp: float, ki: float, kd: float):
        """Set PID gains dynamically.

        动态设置 PID 参数。

        Args:
            kp: proportional gain
            ki: integral gain
            kd: derivative gain
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.logger.info(f"PID parameters updated: Kp={kp}, Ki={ki}, Kd={kd}")


    def get_status(self) -> Dict[str, Any]:
        """Get controller status snapshot.

        获取控制器状态信息（包含内部状态与参数）。
        """
        return {
            'name': self.name,
            'control_strategy': 'position_pid',
            'status': self.status,
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd,
            'integral_error': self._integral_error,
            'previous_error': self._previous_error,
            'filtered_derivative': self._filtered_derivative,
            'sample_time': self.time_step
        }

    def get_control_performance(self) -> Dict[str, float]:
        """Get simple control performance indicators.

        获取简单的控制性能指标（用于诊断/可视化）。
        """
        return {
            'integral_error': float(np.linalg.norm(self._integral_error)) if hasattr(self._integral_error, '__len__') else float(self._integral_error),
            'derivative_filter_state': float(np.linalg.norm(self._filtered_derivative)) if hasattr(self._filtered_derivative, '__len__') else float(self._filtered_derivative),
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd
        } 

class MIMO_PositionPID(BaseController):
    """Position-form PID controller for MIMO systems.

    多输入多输出（MIMO）位置式 PID 控制器。

    This controller supports both:
        - Standard MIMO gains in action space: (action_dim × observation_dim)
        - A mixing matrix `ko` to map observation-space PID terms to actions. When `ko`
          is provided, PID gains are expected in observation space (observation_dim × observation_dim).

    Notes:
        - Supports integral clamping (`integral_limit`) and derivative filtering (`derivative_filter_alpha`).
        - Includes a simple anti-windup strategy by back-projecting saturation error via pseudo-inverse.
    """
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Any = None):
        """Initialize the MIMO PositionPID controller.

        初始化 MIMO 位置式 PID 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Common keys:
                - ko: optional mixing matrix
                - kp, ki, kd: gain matrices (shape depends on ko)
                - dt or time_step: sample time
                - action_low, action_high: action bounds
                - integral_limit, derivative_filter_alpha, anti_windup
                - dtype: numpy dtype
            predictor: Unused (kept for interface compatibility).

        Raises:
            ValueError: If gain matrices shapes are inconsistent with dimensions.
        """
        super().__init__(name, config, predictor)

        if self.time_step is None:
            self.logger.warning("Time step is not specified for MIMO-PID controller! Using default time step.")
            self.time_step = 0.01
        
        # 从环境中获取必要参数
        self.ko = self.get_normalized_matrix(self.config.get('ko'))
        if self.ko is None:
            self.logger.warning(f"No ko matrix specified for controller '{self.name}'. don't use ko matrix.")
        else:
            self.logger.info(f"MIMO-PID Controller '{self.name}' initialized with ko matrix of shape ({self.action_dim}, {self.observation_dim}).")
        
        # PID参数 (矩阵)
        kp = self.get_normalized_matrix(self.config.get('kp')) if self.config.get('kp') is not None else None
        ki = self.get_normalized_matrix(self.config.get('ki')) if self.config.get('ki') is not None else None
        kd = self.get_normalized_matrix(self.config.get('kd')) if self.config.get('kd') is not None else None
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

        # 限制参数
        self.integral_limit = self.config.get('integral_limit', None)
        self.derivative_filter_alpha = self.config.get('derivative_filter_alpha', 1.0)

        # 抗积分饱和
        self.anti_windup = self.config.get('anti_windup', True)
        
        # 内部状态初始化
        self.reset()
        
        self.logger.info(f"MIMO PID controller initialized with gain matrices of shape ({self.action_dim}, {self.observation_dim}).")
    
    def reset(self) -> bool:
        """Reset internal PID state.

        重置内部状态（积分项、历史误差与微分滤波状态）。

        Returns:
            True if reset succeeds, False otherwise.
        """
        try:
            self._integral_error = np.zeros(self.observation_dim, dtype=self.dtype)
            self._previous_error: Optional[np.ndarray] = None
            self._filtered_derivative = np.zeros(self.observation_dim, dtype=self.dtype)
            self.status = self.config.get('initial_status', 'ready')
            self.logger.info(f"MIMO-PID Controller '{self.name}' initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize MIMO-PID Controller '{self.name}': {e}")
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
                raise ValueError(f"ko matrix must have shape (num_actions, num_observations) = ({self.action_dim}, {self.observation_dim})")
            if matrix.shape[0] != matrix.shape[1] or self.observation_dim != matrix.shape[0]:
                raise ValueError(f"Gain matrices must have shape (num_observations, num_observations) = ({self.observation_dim}, {self.observation_dim}) when ko is not None!")
        else:
            if matrix.shape[0] != self.action_dim or matrix.shape[1] != self.observation_dim:
                raise ValueError(f"Gain matrices must have shape (num_actions, num_observations) = ({self.action_dim}, {self.observation_dim}) when ko is None!")
    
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
        if matrix is None:
            return None
        if self.action_dim == 1 or self.observation_dim == 1:
            matrix = np.array(matrix, dtype=self.dtype)
        else:
            matrix = np.array(matrix, dtype=self.dtype).squeeze()
        if matrix.ndim == 1:
            return np.diag(matrix)
        elif matrix.ndim == 2:
            return matrix
        else:
            raise ValueError(f"Matrix must be 1D or 2D, got {matrix.ndim} dimensions.")
        

    def policy(self, observation: np.ndarray, target: np.ndarray = None, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute MIMO position-form PID control action.

        使用矩阵增益计算 MIMO 位置式 PID 控制输出。

        Args:
            observation: Current observation vector, shape (observation_dim,).
            target: Target vector, shape (observation_dim,).
            info: Optional extra info (unused).

        Returns:
            action: Clipped action vector, shape (action_dim,).
        """

        error = target - observation
        
        # --- 位置式 MIMO PID (Standard) ---
        # --- 比例项 ---
        proportional = self.kp @ error
        
        # --- 积分项 ---
        self._integral_error += error * self.dt
        if self.integral_limit is not None:
            np.clip(self._integral_error, -self.integral_limit, self.integral_limit, out=self._integral_error)
        integral = self.ki @ self._integral_error
        
        # --- 微分项 ---
        if self._previous_error is not None:
            derivative_raw = (error - self._previous_error) / self.dt
            self._filtered_derivative = (self.derivative_filter_alpha * derivative_raw + 
                                       (1 - self.derivative_filter_alpha) * self._filtered_derivative)
            derivative = self.kd @ self._filtered_derivative
        else:
            derivative = np.zeros(self.action_dim, dtype=self.dtype) if self.ko is None else np.zeros(self.observation_dim, dtype=self.dtype)
            
        self._previous_error = error.copy()
        
        # --- PID控制输出 ---
        control_output = proportional + integral + derivative
        
        if self.ko is not None:
            control_output = self.ko @ control_output
    
        # --- 输出限幅和抗饱和 ---
        action = np.clip(control_output, self.action_space.low, self.action_space.high)
        
        if self.anti_windup and np.any(self.ki):
            saturation_error = action - control_output
            # 使用伪逆将饱和误差映射回积分状态
            ki = self.ki if self.ko is None else self.ko @ self.ki
            ki_pinv = np.linalg.pinv(ki)
            self._integral_error -= (ki_pinv @ saturation_error) / self.dt

        return action 
    
    def update_params(self, params: Dict[str, Any]):
        """Update gain matrices.

        更新增益矩阵（kp/ki/kd）。

        Args:
            params: Dictionary that must include 'kp', 'ki', 'kd'.
        """
        self.set_pid_parameters(params['kp'], params['ki'], params['kd'])
        self.logger.info(f"MIMO PID parameters updated.")
    
    def set_pid_parameters(self, kp: np.ndarray, ki: np.ndarray, kd: np.ndarray, ko: np.array=None):
        """Set MIMO PID gain matrices dynamically.

        动态设置 MIMO PID 参数（kp/ki/kd/ko）。

        Args:
            kp: proportional gain matrix (shape depends on ko)
            ki: integral gain matrix (shape depends on ko)
            kd: derivative gain matrix (shape depends on ko)
            ko: optional mixing matrix
        """

        self.ko = ko if ko is not None else self.ko
        self.kp = self.get_normalized_matrix(kp)
        self.ki = self.get_normalized_matrix(ki)
        self.kd = self.get_normalized_matrix(kd)

        self.check_matrix(self.kp)
        self.check_matrix(self.ki)
        self.check_matrix(self.kd)
        self.logger.info(f"MIMO PID parameters updated.")

    def get_status(self) -> Dict[str, Any]:
        """Get controller status snapshot.

        获取控制器状态信息（包含内部状态与参数）。
        """
        return {
            'name': self.name,
            'control_strategy': 'mimo_position_pid',
            'status': self.status,
            'kp': self.kp,
            'ki': self.ki,
            'kd': self.kd,
            'integral_error': self._integral_error,
            'previous_error': self._previous_error,
            'filtered_derivative': self._filtered_derivative,
            'sample_time': self.time_step
        }
