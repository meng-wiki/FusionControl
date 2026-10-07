# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: liutianyuan@enn.cn
#
"""Finite-horizon MPC controller (LQR / Riccati form) for FusionControl framework.

线性有限时域 MPC 控制模块（LQR/Riccati 形式）

This module implements an unconstrained finite-horizon MPC controller for discrete-time
linear time-invariant systems:

    $$x_{k+1} = A x_k + B u_k$$

The controller minimizes a quadratic tracking objective over a horizon N:

    $$\\sum_{k=0}^{N-1} (x_k - x_{ref})^T Q (x_k - x_{ref}) + u_k^T R u_k
      + (x_N - x_{ref})^T Q_f (x_N - x_{ref})$$

It computes time-varying gains $$K_k$$ via backward Riccati recursion and applies
receding-horizon control (use only the first gain $$K_0$$ each step):

    $$u = -K_0 (x - x_{ref})$$

本模块实现无约束的线性有限时域 MPC：通过反向 Riccati 递推得到时变增益 $$K_k$$，
在线只使用第一步增益 $$K_0$$ 输出控制量，并将动作裁剪到动作空间边界内。

Config fields (inherited from BaseMPC):
    - observation_dim (int): state dimension n
    - action_dim (int): action dimension m
    - action_low / action_high: action bounds
    - A: (n, n) state transition matrix (required)
    - B: (n, m) control input matrix (required)
    - Q: (n, n) state cost weight matrix
    - R: (m, m) control cost weight matrix
    - Qf: (n, n) terminal state cost weight matrix (defaults to Q)
    - horizon: planning horizon N (default 20)

Example:
    Create and use the controller::

        ctrl = SimpleMPCController(
            name="mpc",
            config={
                "observation_dim": n,
                "action_dim": m,
                "action_low": action_low,
                "action_high": action_high,
                "A": A,
                "B": B,
                "Q": Q,
                "R": R,
                "Qf": Qf,
                "horizon": 20,
            },
        )
        # Single point target
        u = ctrl.policy(x, target=x_ref)
        # Or N-step trajectory target
        u = ctrl.policy(x, target=trajectory)  # shape (N, n)
"""

from typing import Dict, Any, Optional, List
import numpy as np

from .base_mpc import BaseMPC
from ...predictor import PredictorBase


class SimpleMPCController(BaseMPC):
    """Finite-horizon MPC controller (LQR / Riccati form).

    线性有限时域 MPC 控制器（LQR/Riccati 形式）

    Inherits from BaseMPC:
        - Horizon and cost matrix management (N, Q, R, Qf)
        - Linear dynamics (A, B matrices) - required for this controller
        - Target trajectory normalization

    Compared with `LQRController`:
        - LQR uses infinite-horizon cost and produces a time-invariant gain K.
        - This controller uses a finite horizon N and computes time-varying gains K_k
          by backward Riccati recursion, then applies receding horizon (use K_0 each step).

    与 `LQRController` 的区别：
        - LQR：无限时域 → 时间不变增益 K
        - 本控制器：有限时域 N → 时变增益 K_k，在线仅使用 K_0（每步重算）

    Attributes:
        _K_seq (List[np.ndarray]): Time-varying feedback gains K_k, k=0,...,N-1.
        _P_seq (List[np.ndarray]): Cost-to-go matrices P_k, k=0,...,N.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize SimpleMPC controller.

        初始化 SimpleMPC 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Must include A, B matrices.
            predictor: Optional predictor instance (unused by this controller).

        Raises:
            ValueError: If A, B are not provided or have incompatible shapes.
        """
        # Initialize base MPC
        super().__init__(name, config, predictor)

        # Validate that linear dynamics are provided (required for Riccati)
        if not self.has_linear_dynamics:
            raise ValueError(
                "SimpleMPCController requires linear dynamics (A, B) in config."
            )

        # Pre-allocate containers for time-varying gains and cost matrices
        self._init_riccati_storage()

        self.logger.debug(
            f"SimpleMPCController '{name}' initialized: horizon={self.N}"
        )

    def _init_riccati_storage(self) -> None:
        """Initialize storage for Riccati recursion results.

        初始化 Riccati 递推结果的存储空间。
        """
        n, m, N = self.observation_dim, self.action_dim, self.N
        self._K_seq: List[np.ndarray] = [
            np.zeros((m, n), dtype=self.dtype) for _ in range(N)
        ]
        self._P_seq: List[np.ndarray] = [
            np.zeros((n, n), dtype=self.dtype) for _ in range(N + 1)
        ]

    # ==================== Public Interface ====================

    def reset(self) -> None:
        """Reset controller state.

        重置控制器状态（本实现无内部状态，仅为接口一致性保留）。
        """
        self.logger.debug(f"SimpleMPCController '{self.name}' reset.")

    def policy(self, observation: np.ndarray, target: np.ndarray,
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action using receding-horizon MPC.

        计算控制量（receding-horizon / 滚动时域策略）。

        Args:
            observation: Current state x, shape (n,).
            target: Reference target. Supported shapes:
                - Single point: (n,)
                - N-step trajectory: (N, n)
                - (N+1)-step trajectory: (N+1, n)
            info: Optional extra information (unused).

        Returns:
            u: Clipped control action, shape (m,).

        Raises:
            ValueError: If observation/target dimensions mismatch configuration.
        """
        n = self.observation_dim
        x = np.asarray(observation, dtype=self.dtype).reshape(-1)

        if len(x) != n:
            raise ValueError(
                f"Observation dimension mismatch: expected {n}, got {len(x)}"
            )

        # Normalize target to trajectory
        ref_traj = self._normalize_target_trajectory(target)

        # Use first reference point for constant reference assumption
        x_ref = ref_traj[0]

        # Recompute gains each step (time-invariant system, short horizon -> OK)
        self._backward_riccati()
        K0 = self._K_seq[0]
        u = -K0 @ (x - x_ref)

        # Clip by action space
        u = np.clip(u, self.action_space.low, self.action_space.high)
        return u

    # ==================== Riccati Core Implementation ====================

    def _backward_riccati(self) -> None:
        """Backward Riccati recursion (tracking error form).

        反向 Riccati 递推（跟踪误差形式）。

        This computes time-varying feedback gains K_k and cost-to-go matrices P_k
        from terminal to initial time. The reference is assumed constant `x_ref`,
        and the optimization is done on the error $$e = x - x_{ref}$$.

        本方法计算从末端到起点的时变增益 K_k 与代价矩阵 P_k；假设参考为常值 `x_ref`，
        并基于误差 $$e = x - x_{ref}$$ 的二次型完成优化。

        Note:
            If matrix S is ill-conditioned, this implementation falls back from
            `inv(S)` to `pinv(S)` for numerical robustness.
        """
        A, B, Q, R, Qf, N = self.A, self.B, self.Q, self.R, self.Qf, self.N

        P = Qf.copy()
        self._P_seq[N] = P

        for k in range(N - 1, -1, -1):
            BtP = B.T @ P
            S = R + BtP @ B

            # Regularize if ill-conditioned
            try:
                Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                self.logger.warning(
                    f"Matrix S ill-conditioned at step {k}, using pseudo-inverse."
                )
                Sinv = np.linalg.pinv(S)

            K = Sinv @ (BtP @ A)
            P = Q + A.T @ P @ A - A.T @ P @ B @ K

            self._K_seq[k] = K
            self._P_seq[k] = P

    # ==================== Utility Methods ====================

    def get_gains(self) -> List[np.ndarray]:
        """Get computed time-varying gains K_k.

        获取计算的时变增益 K_k。

        Returns:
            K_seq: List of gain matrices [K_0, K_1, ..., K_{N-1}].
        """
        return [K.copy() for K in self._K_seq]

    def get_cost_matrices(self) -> List[np.ndarray]:
        """Get computed cost-to-go matrices P_k.

        获取计算的代价矩阵 P_k。

        Returns:
            P_seq: List of cost matrices [P_0, P_1, ..., P_N].
        """
        return [P.copy() for P in self._P_seq]

    def get_simple_mpc_info(self) -> Dict[str, Any]:
        """Get SimpleMPC controller configuration summary.

        获取 SimpleMPC 控制器配置摘要。

        Returns:
            info: Dictionary with configuration details.
        """
        base_info = self.get_mpc_info()
        base_info.update({
            'method': 'Riccati recursion',
            'constrained': False,
        })
        return base_info
