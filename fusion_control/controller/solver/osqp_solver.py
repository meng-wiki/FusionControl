# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""OSQP Solver via cvxpy.

OSQP 求解器 - 使用 cvxpy 建模并调用 OSQP 求解 MPC QP 问题

This module implements an OSQP-based solver for MPC QP problems using cvxpy
for problem formulation. It provides high accuracy with warm start support,
suitable for medium-scale problems.

Constraint Support:
    Implemented:
        - Input bounds: `u_min <= u <= u_max`
        - Input rate bounds: `|Δu| <= du_max`

    Extendable (interface reserved):
        - State bounds: `x_min <= x <= x_max`
        - Output bounds: `y_min <= y <= y_max`
        - Terminal constraint: `x_N ∈ X_f`
        - Soft constraints: with slack variables

Extension Notes:
    OSQP is a general-purpose convex QP solver that can handle all linear
    constraints in principle. State/output constraints can be implemented
    by adding linear inequality constraints in the `solve()` method.

Example:
    Basic usage::

        config = QPConfig(A=A, B=B, N=20, M=5, u_max=100, du_max=10)
        solver = OSQPSolver(config)
        u_seq = solver.solve(x0, x_ref, u_prev)
"""

import warnings
import numpy as np

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False
    cp = None

from .base_solver import QPSolverBase, QPSolverFactory, QPConfig, ConstraintType


@QPSolverFactory.register('osqp')
class OSQPSolver(QPSolverBase):
    """OSQP Solver via cvxpy.

    OSQP 求解器

    Features:
        - Convex QP global optimum guaranteed
        - Warm start support for faster subsequent solves
        - High accuracy, suitable for offline analysis or non-real-time control
        - Extendable to support state/output constraints

    Constraint Support:
        Implemented: INPUT_BOUNDS, INPUT_RATE
        Extendable: STATE_BOUNDS, OUTPUT_BOUNDS, TERMINAL, SOFT_STATE, SOFT_OUTPUT

    Attributes:
        SUPPORTED_CONSTRAINTS: List of supported constraint types.

    Example:
        Basic usage::

            config = QPConfig(A=A, B=B, N=20, M=5, u_max=100, du_max=10)
            solver = OSQPSolver(config)
            u_seq = solver.solve(x0, x_ref, u_prev)
    """

    SUPPORTED_CONSTRAINTS = [
        ConstraintType.INPUT_BOUNDS,
        ConstraintType.INPUT_RATE,
        # The following constraints are interface reserved for future implementation
        # ConstraintType.STATE_BOUNDS,
        # ConstraintType.OUTPUT_BOUNDS,
        # ConstraintType.TERMINAL,
        # ConstraintType.SOFT_STATE,
        # ConstraintType.SOFT_OUTPUT,
    ]

    def __init__(self, config: QPConfig):
        """Initialize OSQP solver.

        初始化 OSQP 求解器

        Args:
            config: QP solver configuration.

        Raises:
            ImportError: If cvxpy is not installed.
        """
        super().__init__(config)

        if not HAS_CVXPY:
            raise ImportError(
                "cvxpy is not installed. Cannot use OSQP solver. "
                "Please run: pip install cvxpy"
            )

        # System matrices
        self._A = config.A
        self._B = config.B
        self._C = config.C

        # Warm start cache
        self._u_seq_prev = None
        self._x_seq_prev = None

    def solve(self,
              x0: np.ndarray,
              x_ref: np.ndarray,
              u_prev: np.ndarray,
              y_ref: np.ndarray = None) -> np.ndarray:
        """Solve the MPC QP problem using OSQP.

        使用 OSQP 求解 MPC QP 问题

        Formulates and solves the following optimization problem:

            Objective:
                `min Σ_{k=0}^{N-1} [(x_{k+1} - x_ref)' * Q * (x_{k+1} - x_ref)`
                `                   + (y_{k+1} - y_ref)' * Qy * (y_{k+1} - y_ref)`
                `                   + u_k' * R * u_k]`
                `    + (x_N - x_ref)' * Qf * (x_N - x_ref)`

            Subject to:
                `x_{k+1} = A * x_k + B * u_k`
                `u_min <= u_k <= u_max`
                `|u_k - u_{k-1}| <= du_max`

        Args:
            x0: Current state, shape (n,).
            x_ref: State reference, shape (n,).
            u_prev: Previous control input, shape (m,).
            y_ref: Output reference, shape (p,) or (N+1, p). Optional.

        Returns:
            Control sequence, shape (M, m).
        """
        x0 = np.asarray(x0, dtype=self.config.dtype).flatten()
        x_ref = np.asarray(x_ref, dtype=self.config.dtype).flatten()
        u_prev = np.asarray(u_prev, dtype=self.config.dtype).flatten()

        # Handle output reference
        if y_ref is None:
            y_ref = self._C @ x_ref
        y_ref = np.asarray(y_ref, dtype=self.config.dtype)
        if y_ref.ndim == 1:
            y_ref = np.tile(y_ref, (self.N + 1, 1))

        # Define optimization variables
        u_seq = cp.Variable((self.M, self.m))
        x_seq = cp.Variable((self.N + 1, self.n))

        # Initial condition constraint
        constraints = [x_seq[0] == x0]
        cost = 0
        u_last = u_prev.copy()

        for k in range(self.N):
            if k < self.M:
                # Dynamics constraint
                x_next = self._A @ x_seq[k] + self._B @ u_seq[k]
                constraints.append(x_seq[k + 1] == x_next)

                # Input bounds constraint
                if np.isfinite(self.config.u_max).any():
                    constraints.append(u_seq[k] <= self.config.u_max)
                    constraints.append(u_seq[k] >= self.config.u_min)

                # Rate constraint
                du = u_seq[k] - u_last
                if np.isfinite(self.config.du_max).any():
                    constraints.append(du <= self.config.du_max)
                    constraints.append(du >= -self.config.du_max)
                u_last = u_seq[k]

                # Cost function
                cost += cp.quad_form(x_seq[k + 1] - x_ref, self.config.Q)
                y_next = self._C @ x_seq[k + 1]
                cost += cp.quad_form(y_next - y_ref[k + 1], self.config.Qy)
                cost += cp.quad_form(u_seq[k], self.config.R)
            else:
                # Beyond control horizon: use last control
                x_next = self._A @ x_seq[k] + self._B @ u_seq[self.M - 1]
                constraints.append(x_seq[k + 1] == x_next)
                cost += cp.quad_form(x_seq[k + 1] - x_ref, self.config.Q)
                y_next = self._C @ x_seq[k + 1]
                cost += cp.quad_form(y_next - y_ref[k + 1], self.config.Qy)

        # Terminal cost
        cost += cp.quad_form(x_seq[self.N] - x_ref, self.config.Qf)

        # Build problem
        prob = cp.Problem(cp.Minimize(cost), constraints)

        # Warm start
        if self.config.warm_start:
            if self._u_seq_prev is not None and self._u_seq_prev.shape == (self.M, self.m):
                u_seq.value = self._u_seq_prev
            if self._x_seq_prev is not None and self._x_seq_prev.shape == (self.N + 1, self.n):
                x_seq.value = self._x_seq_prev

        # Solve with OSQP settings
        try:
            prob.solve(
                solver=cp.OSQP,
                warm_start=self.config.warm_start,
                verbose=self.config.osqp_verbose,
                max_iter=self.config.osqp_max_iter,
                eps_abs=self.config.osqp_eps_abs,
                eps_rel=self.config.osqp_eps_rel,
                polish=self.config.osqp_polish,
            )
        except Exception as e:
            warnings.warn(f"OSQP solve exception: {e}")
            return np.tile(u_prev, (self.M, 1))

        if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            warnings.warn(f"OSQP solve failed: {prob.status}")
            self._u_seq_prev = None
            self._x_seq_prev = None
            return np.tile(u_prev, (self.M, 1))

        # Cache solution for warm start
        self._u_seq_prev = u_seq.value.copy() if u_seq.value is not None else None
        self._x_seq_prev = x_seq.value.copy() if x_seq.value is not None else None

        return u_seq.value if u_seq.value is not None else np.tile(u_prev, (self.M, 1))

    def reset(self):
        """Reset warm start cache.

        重置热启动缓存
        """
        self._u_seq_prev = None
        self._x_seq_prev = None
