# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Projected Gradient Descent (PGD) Solver.

投影梯度下降求解器 - 使用 Numba JIT 加速的 PGD 方法求解带约束 MPC QP 问题

This module implements a PGD solver for constrained MPC QP problems, optimized
for real-time control scenarios (< 1ms per step) using Numba JIT compilation.

Constraint Support:
    Implemented:
        - Input bounds (box): `u_min <= u <= u_max`
        - Input rate bounds: `|Δu| <= du_max`

    Not supported:
        - State bounds (PGD cannot efficiently handle state-coupled constraints)
        - Output bounds (same reason as state bounds)

Algorithm Description:
    PGD solves constrained optimization by alternating between gradient descent
    and projection onto the constraint set:

    1. Gradient step: `u ← u - α * ∇J(u)`
    2. Projection: `u ← proj_C(u)`

    For input bounds `u_min <= u <= u_max` and rate bounds `|Δu| <= du_max`,
    the projection can be computed analytically, making PGD highly efficient.

    State constraints `x_min <= x <= x_max` involve coupling between states
    and inputs through dynamics, requiring iterative sub-problem solving for
    projection, which significantly increases computational complexity.
    For such constraints, use OSQP or Quadprog solvers instead.

Example:
    Basic usage::

        config = QPConfig(A=A, B=B, N=20, M=5, u_max=100, du_max=10)
        solver = PGDSolver(config)
        u_seq = solver.solve(x0, x_ref, u_prev)
"""

import time
import warnings
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from .base_solver import QPSolverBase, QPSolverFactory, QPConfig, ConstraintType


# ============================================================================
# Numba JIT-Accelerated Core Functions
# ============================================================================

@njit(cache=True, fastmath=True)
def _pgd_forward(A, B, x0, u_seq, N, M, x_out):
    """Forward propagation: compute state trajectory.

    前向传播：计算状态轨迹

    Computes the state sequence using dynamics:
        `x[k+1] = A * x[k] + B * u[k]`

    Args:
        A: State transition matrix, shape (n, n).
        B: Input matrix, shape (n, m).
        x0: Initial state, shape (n,).
        u_seq: Control sequence, shape (M, m).
        N: Prediction horizon.
        M: Control horizon.
        x_out: Output state sequence buffer, shape (N+1, n). Modified in-place.
    """
    x_out[0, :] = x0
    for k in range(N):
        uk_idx = k if k < M else (M - 1)
        x_out[k + 1, :] = A @ x_out[k, :] + B @ u_seq[uk_idx, :]


@njit(cache=True, fastmath=True)
def _pgd_backward(A_T, B_T, C, C_T, Q, Qy, x_ref, y_ref, x_seq, N, M, grad_out, lam_out):
    """Backward propagation: compute gradient via adjoint method.

    反向传播：通过伴随法计算梯度

    Uses the adjoint method to efficiently compute gradients:
        - State cost gradient: `∂/∂x [x'Qx] = 2Qx`
        - Output cost gradient: `∂/∂x [(Cx-y)'Qy(Cx-y)] = C'Qy(Cx-y)`
        - Backward recursion: `λ[k] = A' * λ[k+1]`
        - Input gradient: `∂J/∂u = B' * λ`

    Args:
        A_T: Transposed state matrix, shape (n, n).
        B_T: Transposed input matrix, shape (m, n).
        C: Output matrix, shape (p, n).
        C_T: Transposed output matrix, shape (n, p).
        Q: State cost weight, shape (n, n).
        Qy: Output cost weight, shape (p, p).
        x_ref: State reference, shape (n,).
        y_ref: Output reference, shape (N+1, p) or (p,).
        x_seq: State sequence, shape (N+1, n).
        N: Prediction horizon.
        M: Control horizon.
        grad_out: Output gradient buffer, shape (M, m). Modified in-place.
        lam_out: Adjoint variable buffer, shape (N+1, n). Modified in-place.
    """
    grad_out[:, :] = 0.0
    lam_out[:, :] = 0.0

    for k in range(N - 1, -1, -1):
        xk1 = x_seq[k + 1, :]

        # State cost gradient
        lam_out[k + 1, :] += Q @ (xk1 - x_ref)

        # Output cost gradient
        yk1 = C @ xk1
        y_ref_k = y_ref[k + 1, :] if y_ref.ndim == 2 else y_ref
        dy = yk1 - y_ref_k
        lam_out[k + 1, :] += C_T @ (Qy @ dy)

        # Backward recursion
        lam_out[k, :] = A_T @ lam_out[k + 1, :]

        # Input gradient
        gi = k if k < M else (M - 1)
        grad_out[gi, :] += B_T @ lam_out[k + 1, :]


@njit(cache=True, fastmath=True)
def _pgd_project_box(u_seq, u_min, u_max, M):
    """Project onto input bounds box constraint.

    投影到输入约束 box

    Projects each element to satisfy: `u_min <= u <= u_max`

    Args:
        u_seq: Control sequence, shape (M, m). Modified in-place.
        u_min: Input lower bounds, shape (m,).
        u_max: Input upper bounds, shape (m,).
        M: Control horizon.
    """
    for k in range(M):
        for j in range(u_seq.shape[1]):
            v = u_seq[k, j]
            if v > u_max[j]:
                u_seq[k, j] = u_max[j]
            elif v < u_min[j]:
                u_seq[k, j] = u_min[j]


@njit(cache=True, fastmath=True)
def _pgd_project_rate(u_seq, u_prev, du_max, M):
    """Project onto input rate constraint.

    投影到变化率约束

    Projects to satisfy: `|u[k] - u[k-1]| <= du_max`

    Args:
        u_seq: Control sequence, shape (M, m). Modified in-place.
        u_prev: Previous control, shape (m,).
        du_max: Rate bounds, shape (m,).
        M: Control horizon.
    """
    for j in range(u_seq.shape[1]):
        u_last = u_prev[j]
        for k in range(M):
            du = u_seq[k, j] - u_last
            if du > du_max[j]:
                du = du_max[j]
            elif du < -du_max[j]:
                du = -du_max[j]
            u_seq[k, j] = u_last + du
            u_last = u_seq[k, j]


@njit(cache=True, fastmath=True)
def _pgd_solve_core(A, B, A_T, B_T, C, C_T, Q, Qy, x_ref, y_ref,
                    x0, u_prev, u_min, u_max, du_max,
                    N, M, max_iter, alpha,
                    u_seq, x_buf, grad_buf, lam_buf):
    """Core PGD solver loop.

    PGD 求解核心循环

    Performs the main PGD iteration:
        1. Forward propagation to compute states
        2. Backward propagation to compute gradients
        3. Gradient descent step
        4. Projection onto constraint set

    Args:
        A: State transition matrix, shape (n, n).
        B: Input matrix, shape (n, m).
        A_T: Transposed A matrix.
        B_T: Transposed B matrix.
        C: Output matrix, shape (p, n).
        C_T: Transposed C matrix.
        Q: State cost weight, shape (n, n).
        Qy: Output cost weight, shape (p, p).
        x_ref: State reference, shape (n,).
        y_ref: Output reference, shape (N+1, p).
        x0: Initial state, shape (n,).
        u_prev: Previous control, shape (m,).
        u_min: Input lower bounds, shape (m,).
        u_max: Input upper bounds, shape (m,).
        du_max: Rate bounds, shape (m,).
        N: Prediction horizon.
        M: Control horizon.
        max_iter: Maximum iterations.
        alpha: Step size.
        u_seq: Control sequence, shape (M, m). Input/output, modified in-place.
        x_buf: State buffer, shape (N+1, n). Pre-allocated.
        grad_buf: Gradient buffer, shape (M, m). Pre-allocated.
        lam_buf: Adjoint buffer, shape (N+1, n). Pre-allocated.
    """
    for _ in range(max_iter):
        # Forward propagation
        _pgd_forward(A, B, x0, u_seq, N, M, x_buf)

        # Backward propagation for gradient
        _pgd_backward(A_T, B_T, C, C_T, Q, Qy, x_ref, y_ref, x_buf, N, M, grad_buf, lam_buf)

        # Gradient descent step
        for k in range(M):
            for j in range(u_seq.shape[1]):
                u_seq[k, j] -= alpha * grad_buf[k, j]

        # Projection onto constraint set
        _pgd_project_box(u_seq, u_min, u_max, M)
        _pgd_project_rate(u_seq, u_prev, du_max, M)


# ============================================================================
# PGD Solver Class
# ============================================================================

@QPSolverFactory.register('pgd')
class PGDSolver(QPSolverBase):
    """Projected Gradient Descent (PGD) Solver.

    投影梯度下降求解器

    Features:
        - Numba JIT acceleration for real-time performance (< 1ms/step)
        - Supports box constraints and rate constraints
        - Suitable for small to medium problems (N <= 50, n <= 50)

    Constraint Support:
        Implemented: INPUT_BOUNDS, INPUT_RATE
        Not supported: STATE_BOUNDS, OUTPUT_BOUNDS (use OSQP/Quadprog)

    Attributes:
        SUPPORTED_CONSTRAINTS: List of supported constraint types.

    Example:
        Basic usage::

            config = QPConfig(A=A, B=B, N=20, M=5, u_max=100, du_max=10)
            solver = PGDSolver(config)
            u_seq = solver.solve(x0, x_ref, u_prev)
    """

    SUPPORTED_CONSTRAINTS = [
        ConstraintType.INPUT_BOUNDS,
        ConstraintType.INPUT_RATE,
    ]

    def __init__(self, config: QPConfig):
        """Initialize PGD solver.

        初始化 PGD 求解器

        Args:
            config: QP solver configuration.
        """
        super().__init__(config)

        if not HAS_NUMBA:
            warnings.warn(
                "Numba is not installed. PGD solver will use pure Python (slower performance)."
            )

        # Precompute transposed matrices
        self._A = config.A
        self._B = config.B
        self._A_T = config.A.T.copy()
        self._B_T = config.B.T.copy()
        self._C = config.C
        self._C_T = config.C.T.copy()

        # Pre-allocate buffers
        self._x_buf = np.zeros((config.N + 1, self.n), dtype=config.dtype)
        self._grad_buf = np.zeros((config.M, self.m), dtype=config.dtype)
        self._lam_buf = np.zeros((config.N + 1, self.n), dtype=config.dtype)

        # JIT warm-up flag
        self._warmed = False

    def _prewarm(self):
        """Warm up Numba JIT (on first call).

        预热 Numba JIT（首次调用时）
        """
        if self._warmed or not HAS_NUMBA:
            return

        # Use dummy data to trigger JIT compilation
        dummy_u = np.zeros((self.M, self.m), dtype=self.config.dtype)
        dummy_x = np.zeros(self.n, dtype=self.config.dtype)
        dummy_y = np.zeros((self.N + 1, self.p), dtype=self.config.dtype)

        _pgd_solve_core(
            self._A, self._B, self._A_T, self._B_T,
            self._C, self._C_T, self.config.Q, self.config.Qy,
            dummy_x, dummy_y, dummy_x, np.zeros(self.m),
            self.config.u_min, self.config.u_max, self.config.du_max,
            self.N, self.M, 1, 0.0,
            dummy_u, self._x_buf, self._grad_buf, self._lam_buf
        )
        self._warmed = True

    def solve(self,
              x0: np.ndarray,
              x_ref: np.ndarray,
              u_prev: np.ndarray,
              y_ref: np.ndarray = None) -> np.ndarray:
        """Solve the MPC QP problem using PGD.

        使用 PGD 求解 MPC QP 问题

        Args:
            x0: Current state, shape (n,).
            x_ref: State reference, shape (n,).
            u_prev: Previous control input, shape (m,).
            y_ref: Output reference, shape (p,) or (N+1, p). Optional.

        Returns:
            Control sequence, shape (M, m).
        """
        self._prewarm()

        x0 = np.asarray(x0, dtype=self.config.dtype).flatten()
        x_ref = np.asarray(x_ref, dtype=self.config.dtype).flatten()
        u_prev = np.asarray(u_prev, dtype=self.config.dtype).flatten()

        # Handle output reference
        if y_ref is None:
            y_ref = self._C @ x_ref
        y_ref = np.asarray(y_ref, dtype=self.config.dtype)
        if y_ref.ndim == 1:
            y_ref = np.tile(y_ref, (self.N + 1, 1))

        # Initialize control sequence (warm start: use previous control)
        u_seq = np.tile(u_prev, (self.M, 1)).astype(self.config.dtype)

        t_start = time.perf_counter()

        _pgd_solve_core(
            self._A, self._B, self._A_T, self._B_T,
            self._C, self._C_T, self.config.Q, self.config.Qy,
            x_ref, y_ref, x0, u_prev,
            self.config.u_min, self.config.u_max, self.config.du_max,
            self.N, self.M, self.config.max_iter, self.config.alpha,
            u_seq, self._x_buf, self._grad_buf, self._lam_buf
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        if elapsed_ms > 5.0:
            warnings.warn(f"PGD solve took {elapsed_ms:.2f}ms, may affect real-time performance.")

        return u_seq

    def reset(self):
        """Reset buffers.

        重置缓冲区
        """
        self._x_buf.fill(0)
        self._grad_buf.fill(0)
        self._lam_buf.fill(0)
