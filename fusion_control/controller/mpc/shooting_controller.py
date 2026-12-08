# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: liutianyuan@enn.cn
#
r"""Shooting controller (open-loop shooting + receding horizon) for FusionControl.

Shooting 控制模块（线性系统开环打靶法 + 滚动时域）

This module implements a shooting-based controller for discrete-time linear systems:

    :math:`x_{k+1} = A x_k + B u_k`

It supports two types of goals:
    1) Terminal state shooting (default): :math:`x_N \approx x_{ref}`
    2) Output trajectory shooting (when C/D provided): track output trajectory

For state shooting, it builds the controllability matrix:

    :math:`\mathcal{C}_N = [A^{N-1}B, A^{N-2}B, \ldots, B]`

and solves a (ridge-regularized) least squares problem for the open-loop sequence
`u_stack` such that :math:`x_N \approx A^N x_0 + \mathcal{C}_N u`.

For output trajectory shooting, it builds the corresponding output mapping and
solves a weighted least squares problem to track the output reference trajectory.

The controller applies receding horizon: it recomputes the full sequence each step
and only executes the first action :math:`u_0`.

Config fields (inherited from BaseMPC):
    - observation_dim (int): state dimension n
    - action_dim (int): action dimension m
    - action_low / action_high: action bounds
    - horizon (int): horizon length N
    - A, B: required linear dynamics matrices
    - C, D: optional output matrices for output tracking
    - Q, R, Qf: cost weights

Shooting-specific config fields:
    - ridge_lambda (float): ridge regularization coefficient (default 1e-6)

Constraint support (inherited from BaseMPC):
    - u_max, u_min: input bounds (hard constraint via projection)
    - du_max: input rate bounds (hard constraint via projection)
    - x_max, x_min: state bounds (not directly supported, use MPC instead)
    - y_max, y_min: output bounds (not directly supported, use MPC instead)

Example:
    Create and use the controller:

    .. code-block:: python

        ctrl = ShootingController(
            name="shooting",
            config={
                "observation_dim": n,
                "action_dim": m,
                "action_low": action_low,
                "action_high": action_high,
                "A": A,
                "B": B,
                "horizon": 20,
                "ridge_lambda": 1e-6,
                # Optional output shooting:
                # "C": C, "D": D,
            },
        )
        # Single point target
        u = ctrl.policy(x, target=x_ref)
        # Or N-step trajectory target
        u = ctrl.policy(x, target=trajectory)  # shape (N, n) or (N, p)

"""

from typing import Dict, Any, Optional
import numpy as np

from .base_mpc import BaseMPC
from ...predictor import PredictorBase


class ShootingController(BaseMPC):
    """Shooting controller for linear systems.

    线性系统打靶法控制器。

    Inherits from BaseMPC:
        - Horizon and cost matrix management (N, Q, R, Qf)
        - Output tracking support (C, D matrices)
        - Linear dynamics (A, B matrices) - required for this controller
        - Target trajectory normalization

    Shooting-specific features:
        - Builds controllability matrix for state shooting
        - Builds output prediction matrix for output trajectory shooting
        - Solves ridge-regularized least squares for optimal control sequence
        - Supports single point, trajectory, and extended trajectory targets

    Attributes:
        ridge (float): Ridge regularization coefficient.
        _A_powers (list): Precomputed A^k matrices for k=0,...,N.
        _CN (np.ndarray): Controllability matrix for state shooting.
        _H (np.ndarray): Output-state mapping matrix (pN x n).
        _T (np.ndarray): Output-control mapping matrix (pN x mN).
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize the Shooting controller.

        初始化 Shooting 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Must include A, B and dimensions.
            predictor: Optional predictor instance (unused by this controller).

        Raises:
            ValueError: If A, B are not provided or have incompatible shapes.
        """
        # Initialize base MPC
        super().__init__(name, config, predictor)

        # Shooting-specific: ridge regularization
        self.ridge: float = float(self.config.get('ridge_lambda', 1e-6))

        # Validate that linear dynamics are provided (required for shooting)
        if not self.has_linear_dynamics:
            raise ValueError(
                "ShootingController requires linear dynamics (A, B) in config."
            )

        # Precompute matrices for shooting
        self._precompute_shooting_matrices()

        self.logger.debug(
            f"ShootingController '{name}' initialized: "
            f"ridge_lambda={self.ridge}"
        )

    def _precompute_shooting_matrices(self) -> None:
        """Precompute matrices for shooting optimization.

        预计算打靶优化所需的矩阵。

        Computes:
            - A^k powers for k=0,...,N
            - Controllability matrix CN for state shooting
            - Output prediction matrices H, T for output trajectory shooting
        """
        n, m, N = self.observation_dim, self.action_dim, self.N

        # Precompute A^k for k = 0, 1, ..., N
        self._A_powers = [np.eye(n, dtype=self.dtype)]
        for k in range(1, N + 1):
            self._A_powers.append(self._A_powers[-1] @ self.A)

        # Controllability matrix CN: [A^{N-1}B, A^{N-2}B, ..., B]
        # Shape: (n, m*N)
        CN_blocks = []
        for i in range(N):
            Ai = self._A_powers[N - 1 - i]
            CN_blocks.append(Ai @ self.B)
        self._CN = np.concatenate(CN_blocks, axis=1) if CN_blocks else np.zeros((n, 0), dtype=self.dtype)

        # Output prediction matrices (if output tracking enabled)
        if self.use_output_tracking:
            self._build_output_prediction_matrices()
        else:
            self._H = None
            self._T = None

    def _build_output_prediction_matrices(self) -> None:
        """Build output prediction matrices H and T.

        构建输出预测矩阵 H 和 T。

        For output trajectory y_k = C A^k x0 + sum_{j<k} C A^{k-1-j} B u_j + D u_k

        Stacked form: y_stack = H @ x0 + T @ u_stack

        H: (pN, n) - output-state mapping
        T: (pN, mN) - output-control mapping
        """
        n, m, N = self.observation_dim, self.action_dim, self.N
        p = self.output_dim

        H_blocks = []
        T_blocks = []

        for k in range(N):
            # y_k = C A^k x0 + sum_{j<k} C A^{k-1-j} B u_j + D u_k
            H_blocks.append(self.C @ self._A_powers[k])

            row_blocks = []
            for j in range(N):
                if j < k:
                    row_blocks.append(self.C @ self._A_powers[k - 1 - j] @ self.B)
                elif j == k:
                    row_blocks.append(self.D)
                else:
                    row_blocks.append(np.zeros((p, m), dtype=self.dtype))
            T_blocks.append(np.concatenate(row_blocks, axis=1))

        self._H = np.concatenate(H_blocks, axis=0) if H_blocks else np.zeros((0, n), dtype=self.dtype)
        self._T = np.concatenate(T_blocks, axis=0) if T_blocks else np.zeros((0, m * N), dtype=self.dtype)

    # ==================== Public Interface ====================

    def reset(self) -> None:
        """Reset controller state.

        重置控制器状态（重置上一步控制量）。
        """
        self._u_prev = np.zeros(self.action_dim, dtype=self.dtype)
        self.logger.debug(f"ShootingController '{self.name}' reset.")

    def policy(self, observation: np.ndarray, target: np.ndarray,
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action using shooting (receding horizon).

        计算控制动作（打靶法 + 滚动时域）。

        Args:
            observation: Current state x, shape (n,).
            target: Target reference. Supported shapes:
                - Single point: (d,) where d=n (state) or d=p (output)
                - N-step trajectory: (N, d)
                - (N+1)-step trajectory: (N+1, d)
                - Flattened trajectory: (d*N,) for output tracking
            info: Optional extra information (unused).

        Returns:
            u0: First action of the computed open-loop sequence, clipped to action bounds,
                shape (m,).

        Raises:
            ValueError: If observation or target dimensions are incompatible.
        """
        n = self.observation_dim
        x0 = np.asarray(observation, dtype=self.dtype).reshape(-1)

        if len(x0) != n:
            raise ValueError(
                f"Observation dimension mismatch: expected {n}, got {len(x0)}"
            )

        # Normalize target to trajectory
        ref_traj = self._parse_target(target)

        # Compute optimal control sequence
        u_seq = self._compute_u_sequence(x0, ref_traj)

        # Return first action, clipped
        u0 = u_seq[0]
        u0 = np.clip(u0, self.action_space.low, self.action_space.high)

        # Update previous control for rate constraint
        self._u_prev = u0.copy()

        return u0

    def _parse_target(self, target: np.ndarray) -> np.ndarray:
        """Parse and normalize target to trajectory form.

        解析并规范化目标为轨迹形式。

        Handles various target formats:
            - Single point (d,)
            - Trajectory (N, d)
            - Extended trajectory (>N, d) → truncated
            - Short trajectory (<N, d) → padded with last value
            - Flattened trajectory (d*N,) for output tracking

        大部分功能委托给基类 _normalize_target_trajectory，
        仅保留扁平化轨迹的特殊处理。

        Args:
            target: Target array in various formats.

        Returns:
            ref_traj: Normalized trajectory, shape (N, d).

        Raises:
            ValueError: If target shape is incompatible.
        """
        tgt = np.asarray(target, dtype=self.dtype)
        d = self.output_dim if self.use_output_tracking else self.observation_dim

        # Special case: flattened output trajectory (d*N,)
        if self.use_output_tracking and tgt.ndim == 1 and tgt.shape[0] == d * self.N:
            return tgt.reshape(self.N, d)

        # Delegate to base class for all other cases
        return self._normalize_target_trajectory(target, horizon=self.N, dim=d)

    # ==================== Shooting Core Implementation ====================

    def _compute_u_sequence(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Compute optimal control sequence using shooting.

        使用打靶法计算最优控制序列。

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            u_seq: Optimal control sequence, shape (N, m).
        """
        if self.use_output_tracking:
            return self._compute_u_sequence_output(x0, ref_traj)
        else:
            return self._compute_u_sequence_state(x0, ref_traj)

    def _compute_u_sequence_state(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Compute control sequence for state shooting with constraint projection.

        计算状态打靶的控制序列（带约束投影）。

        Solves: min ||x_N - x_ref||^2 + ridge * ||u||^2
        Subject to: x_N = A^N x0 + CN @ u

        Then projects the solution to satisfy input and rate constraints.

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Reference trajectory, shape (N, n). Uses last point as terminal target.

        Returns:
            u_seq: Control sequence, shape (N, m).
        """
        n, m, N = self.observation_dim, self.action_dim, self.N

        # Terminal state target (use last reference point)
        x_target = ref_traj[-1].reshape(n)

        # A^N
        AN = self._A_powers[N]

        # Build linear system: CN' CN u = CN' (x_target - AN x0)
        # With ridge: (CN' CN + ridge I) u = CN' (x_target - AN x0)
        G = self._CN.T @ self._CN + self.ridge * np.eye(m * N, dtype=self.dtype)
        g = self._CN.T @ (x_target - AN @ x0)

        # Solve
        u_stack = self._solve_linear_system(G, g)
        u_seq = u_stack.reshape(N, m)

        # Apply constraint projection
        if self.has_input_constraints or self.has_rate_constraints:
            u_seq = self._clip_control_sequence(u_seq, self._u_prev)

        return u_seq

    def _compute_u_sequence_output(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Compute control sequence for output trajectory shooting with constraint projection.

        计算输出轨迹打靶的控制序列（带约束投影）。

        Solves: min sum_k (y_k - y_ref_k)' Q (y_k - y_ref_k) + u_k' R u_k
        Subject to: y_stack = H x0 + T u_stack

        Then projects the solution to satisfy input and rate constraints.

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Output reference trajectory, shape (N, p).

        Returns:
            u_seq: Control sequence, shape (N, m).
        """
        m, N = self.action_dim, self.N
        p = self.output_dim

        # Flatten reference trajectory
        y_ref_stack = ref_traj.reshape(p * N)

        # Predicted output without control: H @ x0
        y_base = self._H @ x0

        # Build weighted least squares system
        # min (T u - (y_ref - y_base))' Qbar (T u - (y_ref - y_base)) + u' Rbar u
        # => (T' Qbar T + Rbar + ridge I) u = T' Qbar (y_ref - y_base)
        Qbar = np.kron(np.eye(N, dtype=self.dtype), self.Q)
        Rbar = np.kron(np.eye(N, dtype=self.dtype), self.R)

        G = self._T.T @ Qbar @ self._T + Rbar + self.ridge * np.eye(m * N, dtype=self.dtype)
        g = self._T.T @ Qbar @ (y_ref_stack - y_base)

        # Solve
        u_stack = self._solve_linear_system(G, g)
        u_seq = u_stack.reshape(N, m)

        # Apply constraint projection
        if self.has_input_constraints or self.has_rate_constraints:
            u_seq = self._clip_control_sequence(u_seq, self._u_prev)

        return u_seq

    def _solve_linear_system(self, G: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Solve linear system G @ u = g.

        求解线性系统 G @ u = g。

        Falls back to pseudo-inverse if direct solve fails.

        Args:
            G: System matrix.
            g: Right-hand side vector.

        Returns:
            u: Solution vector.
        """
        try:
            return np.linalg.solve(G, g)
        except np.linalg.LinAlgError:
            self.logger.warning("Linear solve failed, using pseudo-inverse.")
            return np.linalg.pinv(G) @ g

    # ==================== Utility Methods ====================

    def get_controllability_matrix(self) -> np.ndarray:
        """Get the controllability matrix CN.

        获取可控性矩阵 CN。

        Returns:
            CN: Controllability matrix, shape (n, m*N).
        """
        return self._CN.copy()

    def get_output_prediction_matrices(self) -> Optional[Dict[str, np.ndarray]]:
        """Get output prediction matrices H and T.

        获取输出预测矩阵 H 和 T。

        Returns:
            dict: {'H': (pN, n), 'T': (pN, mN)} or None if not output tracking.
        """
        if not self.use_output_tracking:
            return None
        return {
            'H': self._H.copy(),
            'T': self._T.copy()
        }

    def get_shooting_info(self) -> Dict[str, Any]:
        """Get Shooting controller configuration summary.

        获取 Shooting 控制器配置摘要。

        Returns:
            info: Dictionary with configuration details.
        """
        base_info = self.get_mpc_info()
        base_info.update({
            'ridge_lambda': self.ridge,
            'CN_shape': self._CN.shape,
            'has_output_prediction': self._H is not None,
            'constraints': self.get_constraint_info(),
        })
        return base_info
