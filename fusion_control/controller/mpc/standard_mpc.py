# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
r"""Standard MPC controller (constrained QP form) for FusionControl framework.

标准 MPC 控制模块 - 带约束的 QP 形式 MPC 控制器

This module implements a constrained MPC controller for discrete-time linear systems:

    :math:`x_{k+1} = A x_k + B u_k, \quad y_k = C x_k`

The objective (typical form) includes state tracking, output tracking and control effort:

    .. math::

        \sum_{k=0}^{N-1} (x_k-x_{ref})^T Q (x_k-x_{ref})
        + (y_k-y_{ref})^T Q_y (y_k-y_{ref})
        + u_k^T R u_k

Constraints supported:
    - Input bounds: :math:`u_{min} \le u_k \le u_{max}`
    - Input rate bounds: :math:`|u_k - u_{k-1}| \le \Delta u_{max}`

Future constraint interfaces (not yet implemented):
    - State bounds: :math:`x_{min} \le x_k \le x_{max}`
    - Output bounds: :math:`y_{min} \le y_k \le y_{max}`

Supported solvers:
    - 'pgd' (default)
    - 'osqp'
    - 'quadprog'

本模块实现带约束的标准 MPC（QP 数值解）：支持输入幅值约束与变化率约束，并可切换不同 QP 求解器。

Example:
    Create and use the controller:

    .. code-block:: python

        ctrl = StandardMPCController(
            name="std_mpc",
            config={
                "A": A,
                "B": B,
                "C": C,
                "Q": Q,
                "R": R,
                "Qy": Qy,
                "horizon": 20,
                "control_horizon": 5,
                "u_max": 100.0,
                "du_max": 10.0,
                "solver": "pgd",  # or "osqp", "quadprog"
                "observation_dim": n,
                "action_dim": m,
            },
        )
        u = ctrl.policy(x, target=x_ref)

"""

from typing import Dict, Any, Optional
import numpy as np

from .base_mpc import BaseMPC
from ...predictor import PredictorBase
from ..solver import QPSolverFactory, QPConfig


class StandardMPCController(BaseMPC):
    """Standard MPC controller (constrained QP form).

    标准 MPC 控制器（带约束 QP 形式）。

    Inherits from BaseMPC:
        - Horizon and cost matrix management (N, M, Q, R, Qf)
        - Output tracking support (C, D matrices)
        - Linear dynamics (A, B matrices) - required for this controller
        - Target trajectory normalization

    Compared with `SimpleMPCController` (Riccati form, unconstrained):
        - `SimpleMPCController`: unconstrained, closed-form (Riccati recursion)
        - `StandardMPCController`: constrained, numerical solution (QP solver)

    与 `SimpleMPCController` （Riccati 形式，无约束）的区别：
        - `SimpleMPCController`：无约束，解析解（Riccati 递推）
        - 本控制器：带约束，数值解（QP 求解器）

    Constraint support:
        Currently implemented:
            - u_max, u_min: input bounds
            - du_max: input rate bound

        Future interfaces (not yet implemented):
            - x_max, x_min: state bounds
            - y_max, y_min: output bounds

    Attributes:
        u_max (np.ndarray): Input upper bounds.
        u_min (np.ndarray): Input lower bounds.
        du_max (np.ndarray): Input rate bounds.
        _solver: QP solver instance.
        _u_last (np.ndarray): Last control input for rate constraint.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize Standard MPC controller.

        初始化标准 MPC 控制器（QP 形式）。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. Required keys: A, B, observation_dim, action_dim.
                Optional constraint keys: u_max, u_min, du_max, x_max, x_min, y_max, y_min.
                Optional solver keys: solver, max_iter, alpha, warm_start.
            predictor: Optional predictor instance (not used directly; kept for interface consistency).

        Raises:
            ValueError: If required matrices are missing or have incompatible shapes.
        """
        # Initialize base MPC
        super().__init__(name, config, predictor)

        # Validate that linear dynamics are provided (required for QP MPC)
        if not self.has_linear_dynamics:
            raise ValueError(
                "StandardMPCController requires linear dynamics (A, B) in config."
            )

        # Initialize constraints
        self._init_constraints()

        # Initialize QP solver
        self._init_solver()

        # Control state
        self._u_last = np.zeros(self.action_dim, dtype=self.dtype)

        self.logger.info(
            f"StandardMPCController '{name}' initialized: "
            f"N={self.N}, M={self.M}, solver={self.config.get('solver', 'pgd')}"
        )

    def _init_constraints(self) -> None:
        """Initialize constraint parameters.

        初始化约束参数。
        """
        m = self.action_dim

        # Input constraints (implemented)
        u_max = self.config.get('u_max', np.inf)
        u_min = self.config.get('u_min', None)
        du_max = self.config.get('du_max', np.inf)

        self.u_max = self._to_vec(u_max, m, np.inf)
        self.u_min = self._to_vec(u_min if u_min is not None else -u_max, m, -np.inf)
        self.du_max = self._to_vec(du_max, m, np.inf)

        # Future constraint interfaces (not yet implemented)
        # These are parsed and stored but not used by the QP solver yet
        n = self.observation_dim
        p = self.output_dim if self.use_output_tracking else n

        self.x_max = self._to_vec(self.config.get('x_max', np.inf), n, np.inf)
        self.x_min = self._to_vec(self.config.get('x_min', -np.inf), n, -np.inf)
        self.y_max = self._to_vec(self.config.get('y_max', np.inf), p, np.inf)
        self.y_min = self._to_vec(self.config.get('y_min', -np.inf), p, -np.inf)

        # Check if state/output constraints are requested but not implemented
        if self._has_state_constraints():
            self.logger.warning(
                "State constraints (x_min, x_max) are specified but not yet implemented. "
                "They will be ignored."
            )
        if self._has_output_constraints():
            self.logger.warning(
                "Output constraints (y_min, y_max) are specified but not yet implemented. "
                "They will be ignored."
            )

    def _has_state_constraints(self) -> bool:
        """Check if state constraints are specified."""
        return not (np.all(np.isinf(self.x_max)) and np.all(np.isinf(self.x_min)))

    def _has_output_constraints(self) -> bool:
        """Check if output constraints are specified."""
        return not (np.all(np.isinf(self.y_max)) and np.all(np.isinf(self.y_min)))

    def _to_vec(self, val, n: int, default: float) -> np.ndarray:
        """Convert scalar/list to a length-n vector.

        将标量或列表转换为长度为 n 的向量。

        Args:
            val: Scalar, list/array, or None.
            n: Target length.
            default: Default fill value when `val` is None or needs padding.

        Returns:
            A 1-D numpy array of length n.
        """
        if val is None:
            return np.full(n, default, dtype=self.dtype)
        if isinstance(val, (int, float)):
            return np.full(n, float(val), dtype=self.dtype)
        arr = np.array(val, dtype=self.dtype).flatten()
        if arr.size < n:
            return np.pad(arr, (0, n - arr.size), constant_values=default)
        return arr[:n]

    def _init_solver(self) -> None:
        """Initialize QP solver.

        初始化 QP 求解器。

        Note:
            The QP solver expects:
            - Q: state cost matrix (n, n)
            - Qy: output cost matrix (p, p)
            - Qf: terminal cost matrix (n, n)

            When output tracking is enabled, BaseMPC sets self.Q to (p, p) for
            internal cost computation. Here we need to provide (n, n) Q for
            the QP solver, and use self.Q as Qy.
        """
        solver_name = self.config.get('solver', 'pgd')
        max_iter = int(self.config.get('max_iter', 20))
        alpha = float(self.config.get('alpha', 2e-4))
        warm_start = bool(self.config.get('warm_start', True))

        n = self.observation_dim
        p = self.output_dim if self.use_output_tracking else n

        # Prepare Q (state cost, n x n) and Qy (output cost, p x p) for solver
        if self.use_output_tracking:
            # In output tracking mode, self.Q is (p, p) from BaseMPC
            # Q_solver should be (n, n) - use identity or zero
            Q_solver = self.Q
            if Q_solver.shape != (n, n):
                Q_solver = np.eye(n, dtype=self.dtype) * 1e-6
                self.logger.warning(
                    f"State cost matrix Q has shape {Q_solver.shape}, expected ({n}, {n}). "
                    "Using identity matrix with small value 1e-6 instead."
                )
            # Use self.Q as Qy since it's (p, p)
            Qy_solver = self.Q.copy()
            # Override with config Qy if provided
            Qy_config = self.config.get('Qy')
            if Qy_config is not None:
                Qy_solver = np.array(Qy_config, dtype=self.dtype)
            # Terminal cost should be (n, n)
            Qf_solver = np.eye(n, dtype=self.dtype)
        else:
            # In state tracking mode, self.Q is (n, n)
            Q_solver = self.Q
            Qy_config = self.config.get('Qy')
            if Qy_config is not None:
                Qy_solver = np.array(Qy_config, dtype=self.dtype)
            else:
                Qy_solver = np.eye(p, dtype=self.dtype)
            Qf_solver = self.Qf

        # OSQP-specific parameters
        osqp_max_iter = int(self.config.get('osqp_max_iter', 4000))
        osqp_eps_abs = float(self.config.get('osqp_eps_abs', 1e-4))
        osqp_eps_rel = float(self.config.get('osqp_eps_rel', 1e-4))
        osqp_polish = bool(self.config.get('osqp_polish', True))
        osqp_verbose = bool(self.config.get('osqp_verbose', False))

        # Create QP config
        qp_config = QPConfig(
            A=self.A, B=self.B, C=self.C,
            Q=Q_solver, R=self.R, Qy=Qy_solver, Qf=Qf_solver,
            N=self.N, M=self.M,
            u_max=self.u_max, u_min=self.u_min, du_max=self.du_max,
            max_iter=max_iter, alpha=alpha, warm_start=warm_start,
            osqp_max_iter=osqp_max_iter, osqp_eps_abs=osqp_eps_abs,
            osqp_eps_rel=osqp_eps_rel, osqp_polish=osqp_polish,
            osqp_verbose=osqp_verbose,
            dtype=self.dtype,
        )
        self._solver = QPSolverFactory.create(solver_name, qp_config)

    # ==================== Public Interface ====================

    def reset(self) -> None:
        """Reset controller internal state.

        重置控制器内部状态（上一时刻控制量与求解器状态）。
        """
        self._u_last = np.zeros(self.action_dim, dtype=self.dtype)
        self._solver.reset()
        self.logger.debug(f"StandardMPCController '{self.name}' reset.")

    def policy(self, observation: np.ndarray, target: np.ndarray,
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action using constrained MPC.

        计算控制量（带约束 QP 求解）。

        Args:
            observation: Current state x, shape (n,).
            target: Reference target. Supported shapes:
                - Single point: (n,) for state tracking or (p,) for output tracking
                - N-step trajectory: (N, d)
                - (N+1)-step trajectory: (N+1, d)
            info: Optional extra information. Supported keys:
                - y_ref: Optional output reference (if different from state reference).

        Returns:
            u: Control input at current step, clipped to action bounds, shape (m,).

        Raises:
            ValueError: If observation/target dimensions mismatch configuration.
        """
        n = self.observation_dim
        x = np.asarray(observation, dtype=self.dtype).flatten()

        if len(x) != n:
            raise ValueError(
                f"Observation dimension mismatch: expected {n}, got {len(x)}"
            )

        # Get optional output reference from info
        y_ref = None
        if info is not None:
            y_ref = info.get('y_ref', None)

        # Handle target based on tracking mode
        if self.use_output_tracking:
            # Output tracking mode: target is output reference (p-dimensional)
            ref_traj = self._normalize_target_trajectory(target)
            # Use target as y_ref if not explicitly provided
            if y_ref is None:
                y_ref = ref_traj[0]
            # State reference defaults to origin for output tracking
            x_ref = np.zeros(n, dtype=self.dtype)
        else:
            # State tracking mode: target is state reference (n-dimensional)
            ref_traj = self._normalize_target_trajectory(target)
            x_ref = ref_traj[0]

        # Solve MPC QP
        u_seq = self._solver.solve(x, x_ref, self._u_last, y_ref)

        # Take first control
        u = u_seq[0].copy()

        # Clip to action space (double safety)
        u = np.clip(u, self.action_space.low, self.action_space.high)

        # Update state
        self._u_last = u.copy()

        return u

    # ==================== Properties ====================

    @property
    def u_last(self) -> np.ndarray:
        """Get last control input.

        获取上一时刻控制输入。
        """
        return self._u_last.copy()

    # ==================== Utility Methods ====================

    def get_constraint_info(self) -> Dict[str, Any]:
        """Get constraint configuration.

        获取约束配置信息。

        Returns:
            info: Dictionary with constraint details.
        """
        return {
            'u_max': self.u_max.tolist(),
            'u_min': self.u_min.tolist(),
            'du_max': self.du_max.tolist(),
            'x_max': self.x_max.tolist(),
            'x_min': self.x_min.tolist(),
            'y_max': self.y_max.tolist(),
            'y_min': self.y_min.tolist(),
            'has_input_constraints': not (np.all(np.isinf(self.u_max)) and
                                          np.all(np.isinf(self.u_min))),
            'has_rate_constraints': not np.all(np.isinf(self.du_max)),
            'has_state_constraints': self._has_state_constraints(),
            'has_output_constraints': self._has_output_constraints(),
            'state_constraints_implemented': False,
            'output_constraints_implemented': False,
        }

    def get_standard_mpc_info(self) -> Dict[str, Any]:
        """Get StandardMPC controller configuration summary.

        获取 StandardMPC 控制器配置摘要。

        Returns:
            info: Dictionary with configuration details.
        """
        base_info = self.get_mpc_info()
        base_info.update({
            'method': 'QP optimization',
            'constrained': True,
            'solver': self.config.get('solver', 'pgd'),
            'constraints': self.get_constraint_info(),
        })
        return base_info
