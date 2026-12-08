# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""LQR controller for FusionControl framework.

LQR 控制模块 - FusionControl 框架中的线性二次调节（LQR）控制器

This module implements a discrete-time Linear Quadratic Regulator (LQR) controller
for linear time-invariant (LTI) systems. The controller computes a constant feedback
gain $$K$$ by solving the Discrete Algebraic Riccati Equation (DARE) and applies the
control law:

    $$u = -K (x - x_{target})$$

本模块实现离散时间 LQR 控制器：通过求解离散代数 Riccati 方程（DARE）得到反馈增益 $$K$$，
并使用线性反馈律计算控制量。

Required config fields:
    - A: State transition matrix, shape (n, n)
    - B: Control input matrix, shape (n, m)
    - Q: State cost weight matrix, shape (n, n)
    - R: Control cost weight matrix, shape (m, m)

Example:
    Create and use an LQR controller::

        ctrl = LQRController(
            name="lqr",
            config={
                "observation_dim": n,
                "action_dim": m,
                "action_low": action_low,
                "action_high": action_high,
                "A": A,
                "B": B,
                "Q": Q,
                "R": R,
            },
        )
        u = ctrl.policy(x, target=x_target)
"""
from typing import Dict, Any, Optional
import numpy as np
import scipy.linalg

from ...predictor import PredictorBase
from ..base_controller import BaseController

class LQRController(BaseController):
    """Linear Quadratic Regulator (LQR) controller.

    LQR（线性二次调节器）控制器

    This controller is designed for discrete-time linear time-invariant systems:

        $$x_{k+1} = A x_k + B u_k$$

    It solves the DARE to obtain a constant feedback gain $$K$$ and computes action
    with $$u = -K (x - x_{target})$$, then clips the action to the controller's
    action bounds.

    本控制器适用于离散时间线性时不变系统，通过求解 DARE 得到反馈增益 $$K$$，并根据
    目标状态进行反馈控制，输出会被裁剪到动作空间边界内。
    """
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None, predictor: Optional[PredictorBase] = None):
        """Initialize the LQR controller.

        初始化 LQR 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Must include:
                - A: (n, n) state transition matrix
                - B: (n, m) control input matrix
                - Q: (n, n) state cost weight matrix
                - R: (m, m) control cost weight matrix
            predictor: Optional predictor instance (unused by this controller).

        Raises:
            ValueError: If any matrix shapes are inconsistent with observation/action dimensions.
            numpy.linalg.LinAlgError: If Riccati solve or matrix inverse fails.
        """
        super().__init__(name, config, predictor)

        # LQR参数
        self.A = np.array(self.config.get('A'), dtype=self.dtype)
        self.B = np.array(self.config.get('B'), dtype=self.dtype)
        self.Q = np.array(self.config.get('Q'), dtype=self.dtype)
        self.R = np.array(self.config.get('R'), dtype=self.dtype)

        self._validate_matrices()

        # 计算LQR增益
        self.K = self._compute_lqr_gain()

        self.logger.info(f"LQR Controller '{self.name}' initialized with gain K: {self.K}")

    def _validate_matrices(self):
        """Validate shapes of A, B, Q, R.

        校验矩阵 A、B、Q、R 的形状是否与 (observation_dim, action_dim) 匹配。

        Raises:
            ValueError: If any matrix has an unexpected shape.
        """
        n = self.observation_dim
        m = self.action_dim
        if self.A.shape != (n, n):
            raise ValueError(f"Matrix A must have shape ({n}, {n}), but got {self.A.shape}")
        if self.B.shape != (n, m):
            raise ValueError(f"Matrix B must have shape ({n}, {m}), but got {self.B.shape}")
        if self.Q.shape != (n, n):
            raise ValueError(f"Matrix Q must have shape ({n}, {n}), but got {self.Q.shape}")
        if self.R.shape != (m, m):
            raise ValueError(f"Matrix R must have shape ({m}, {m}), but got {self.R.shape}")

    def _compute_lqr_gain(self) -> np.ndarray:
        """Compute LQR gain K by solving the DARE.

        通过求解离散时间代数 Riccati 方程（DARE）计算 LQR 增益 $$K$$。

        Returns:
            K: Feedback gain matrix, shape (m, n).

        Raises:
            numpy.linalg.LinAlgError: If solving the Riccati equation or matrix inverse fails.
        """
        try:
            # 求解 DARE
            P = scipy.linalg.solve_discrete_are(self.A, self.B, self.Q, self.R)

            # 计算增益 K
            K = np.linalg.inv(self.R + self.B.T @ P @ self.B) @ (self.B.T @ P @ self.A)
            self.logger.info("LQR gain computed successfully.")
            return K
        except np.linalg.LinAlgError as e:
            self.logger.error(f"Failed to compute LQR gain: {e}. Check if the system is controllable and if Q and R are positive definite.")
            raise

    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute the control action using LQR feedback law.

        根据 LQR 反馈律计算控制动作：

        $$u = -K (x - x_{target})$$

        Args:
            observation: Current state, shape (n,) (or array-like compatible).
            target: Target state, shape (n,) (or array-like compatible).
            info: Optional extra information (unused).

        Returns:
            action: Clipped control action, shape (m,).
        """
        error = observation - target
        control_output = -self.K @ error

        # 限制输出在动作空间内
        action = np.clip(control_output, self.action_space.low, self.action_space.high)

        return action

    def reset(self):
        """Reset controller state.

        重置控制器状态（LQR 本身无内部状态，此方法仅为保持接口一致性）。
        """
        self.logger.debug(f"Controller '{self.name}' reset.")
        pass
