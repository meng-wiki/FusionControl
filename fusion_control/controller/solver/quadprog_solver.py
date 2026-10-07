# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Quadprog Dense QP Solver.

Quadprog 求解器 - 使用 quadprog 库求解密集 QP 问题

This module implements a dense QP solver for MPC problems using the quadprog
library. It is suitable for small-scale problems (M*m < 100).

Constraint Support:
    Implemented:
        - Input bounds: `u_min <= u <= u_max`
        - Input rate bounds: `|Δu| <= du_max`

    Extendable (interface reserved):
        - State bounds: `x_min <= x <= x_max`
        - Output bounds: `y_min <= y <= y_max`

Extension Notes:
    Quadprog solves the standard form QP:
        `min  0.5 * U' * H * U + g' * U`
        `s.t. C' * U >= b`

    State/output constraints can be implemented by expressing predicted
    states/outputs as linear functions of control inputs and adding the
    corresponding inequality constraints.

Example:
    Basic usage::

        config = QPConfig(A=A, B=B, N=10, M=3, u_max=100, du_max=10)
        solver = QuadprogSolver(config)
        u_seq = solver.solve(x0, x_ref, u_prev)
"""

import warnings
import numpy as np

try:
    import quadprog
    HAS_QUADPROG = True
except ImportError:
    HAS_QUADPROG = False
    quadprog = None

from .base_solver import QPSolverBase, QPSolverFactory, QPConfig, ConstraintType


@QPSolverFactory.register('quadprog')
class QuadprogSolver(QPSolverBase):
    """Quadprog Dense QP Solver.

    Quadprog 密集 QP 求解器

    Transforms the MPC problem into standard QP form and solves using quadprog:
        `min  0.5 * U' * H * U + g' * U`
        `s.t. C' * U >= b`

    Features:
        - High accuracy (direct solve)
        - Suitable for small-scale problems
        - No warm start

    Constraint Support:
        Implemented: INPUT_BOUNDS, INPUT_RATE
        Extendable: STATE_BOUNDS, OUTPUT_BOUNDS (via constraint matrix extension)

    Attributes:
        SUPPORTED_CONSTRAINTS: List of supported constraint types.

    Example:
        Basic usage::

            config = QPConfig(A=A, B=B, N=10, M=3, u_max=100, du_max=10)
            solver = QuadprogSolver(config)
            u_seq = solver.solve(x0, x_ref, u_prev)
    """

    SUPPORTED_CONSTRAINTS = [
        ConstraintType.INPUT_BOUNDS,
        ConstraintType.INPUT_RATE,
        # The following constraints are interface reserved for future implementation
        # ConstraintType.STATE_BOUNDS,
        # ConstraintType.OUTPUT_BOUNDS,
    ]

    def __init__(self, config: QPConfig):
        """Initialize Quadprog solver.

        初始化 Quadprog 求解器

        Args:
            config: QP solver configuration.

        Raises:
            ImportError: If quadprog is not installed.
        """
        super().__init__(config)

        if not HAS_QUADPROG:
            raise ImportError(
                "quadprog is not installed. Cannot use this solver. "
                "Please run: pip install quadprog"
            )

        # System matrices
        self._A = config.A
        self._B = config.B
        self._C = config.C

        # Precompute powers of A
        self._A_pows = [np.eye(self.n, dtype=config.dtype)]
        for k in range(1, config.N + 1):
            self._A_pows.append(self._A @ self._A_pows[-1])

    def _build_prediction_matrices(self, x0: np.ndarray):
        """Build prediction matrices.

        构建预测矩阵

        Computes matrices for state prediction:
            `x[k] = A^k * x0 + Σ_{j=0}^{k-1} A^{k-1-j} * B * u[j]`

        This has a Toeplitz structure.

        Args:
            x0: Initial state, shape (n,).

        Returns:
            Phi: Free response matrix, shape (N*n, 1).
                State trajectory without control input.
            Gamma: Control response matrix, shape (N*n, M*m).
                Maps control sequence to state deviations.
        """
        N, M, n, m = self.N, self.M, self.n, self.m

        # Phi: Free response (state without input)
        Phi = np.vstack([self._A_pows[k] @ x0.reshape(-1, 1) for k in range(1, N + 1)])

        # Gamma: Control response matrix (Toeplitz structure)
        Gamma_blocks = []
        for k in range(1, N + 1):
            row_blocks = []
            for j in range(M):
                if j <= k - 1:
                    row_blocks.append(self._A_pows[k - 1 - j] @ self._B)
                else:
                    row_blocks.append(np.zeros((n, m), dtype=self.config.dtype))
            Gamma_blocks.append(np.hstack(row_blocks))
        Gamma = np.vstack(Gamma_blocks)

        return Phi, Gamma

    def _build_cost_matrices(self, x_ref: np.ndarray, y_ref: np.ndarray):
        """Build cost matrices for QP formulation.

        构建代价矩阵

        Transforms the cost function into QP form:
            `J = (Gamma * U + Phi - X_ref)' * Q_big * (Gamma * U + Phi - X_ref)`
            `    + U' * R_big * U`
            `  = 0.5 * U' * H * U + g' * U + const`

        Args:
            x_ref: State reference, shape (n,).
            y_ref: Output reference, shape (N+1, p) or (p,).
        
        Returns:
            Q_big: Block diagonal state cost matrix, shape (N*n, N*n).
            f_big: Linear term vector, shape (N*n, 1).
        """
        N, n, p = self.N, self.n, self.p

        # Combined cost: Q + C' * Qy * C
        Qc = self.config.Q + self._C.T @ self.config.Qy @ self._C

        Q_list = []
        f_list = []

        for k in range(1, N + 1):
            Q_list.append(Qc)
            y_ref_k = y_ref[k] if y_ref.ndim == 2 else y_ref
            fk = -2 * (self.config.Q @ x_ref + self._C.T @ (self.config.Qy @ y_ref_k))
            f_list.append(fk.reshape(-1, 1))

        # Block diagonal matrix
        Q_big = np.block([[Q_list[i] if i == j else np.zeros_like(Q_list[0])
                          for j in range(N)] for i in range(N)])
        f_big = np.vstack(f_list)

        return Q_big, f_big

    def _build_constraint_matrices(self, u_prev: np.ndarray):
        """Build constraint matrices in quadprog format.

        构建约束矩阵（quadprog 格式）

        Transforms constraints into quadprog format: `C' * U >= b`

        Constraints:
            1. Input bounds: `u_min <= u[k] <= u_max`
            2. Rate bounds: `-du_max <= u[k] - u[k-1] <= du_max`

        Args:
            u_prev: Previous control, shape (m,).

        Returns:
            C_qp: Constraint matrix, shape (n_var, n_constr).
            b_qp: Constraint vector, shape (n_constr,).
        """
        M, m = self.M, self.m

        # Input constraints
        lb_u = np.tile(self.config.u_min, M)
        ub_u = np.tile(self.config.u_max, M)

        # Rate constraint matrix
        I_m = np.eye(m)
        D_blocks = []
        d_shift = []

        for k in range(M):
            row = np.zeros((m, M * m))
            row[:, k * m:(k + 1) * m] = I_m
            if k == 0:
                d_shift.append(-u_prev)
            else:
                row[:, (k - 1) * m:k * m] -= I_m
                d_shift.append(np.zeros(m))
            D_blocks.append(row)

        D = np.vstack(D_blocks)
        d_shift = np.concatenate(d_shift)

        # Quadprog format: C' * U >= b
        # Constraint list:
        # 1. U >= lb_u          → I * U >= lb_u
        # 2. U <= ub_u          → -I * U >= -ub_u
        # 3. D * U - d >= -du_max → D * U >= -du_max + d
        # 4. D * U - d <= du_max  → -D * U >= -du_max - d

        du_max_vec = np.tile(self.config.du_max, M)

        C_list = [
            np.eye(M * m),           # U >= lb
            -np.eye(M * m),          # -U >= -ub
            D,                       # D * U >= -du_max + d
            -D,                      # -D * U >= -du_max - d
        ]
        b_list = [
            lb_u,
            -ub_u,
            -du_max_vec + d_shift,
            -du_max_vec - d_shift,
        ]

        C_qp = np.vstack(C_list).T  # quadprog requires (n_var, n_constr)
        b_qp = np.concatenate(b_list)

        return C_qp, b_qp

    def solve(self,
              x0: np.ndarray,
              x_ref: np.ndarray,
              u_prev: np.ndarray,
              y_ref: np.ndarray = None) -> np.ndarray:
        """Solve the MPC QP problem using Quadprog.

        使用 Quadprog 求解 MPC QP 问题

        Formulates the problem as standard QP:
            `min  0.5 * U' * H * U + g' * U`
            `s.t. C' * U >= b`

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

        M, m = self.M, self.m

        # Build prediction matrices
        Phi, Gamma = self._build_prediction_matrices(x0)

        # Build cost matrices
        Q_big, f_big = self._build_cost_matrices(x_ref, y_ref)

        # Build QP: min 0.5 * U' * H * U + g' * U
        H = 2 * (Gamma.T @ Q_big @ Gamma)
        g = Gamma.T @ (2 * Q_big @ Phi + f_big)

        # Add input regularization
        R_big = np.kron(np.eye(M), self.config.R)
        H += 2 * R_big

        # Symmetrize
        H = (H + H.T) / 2.0
        g = g.flatten()

        # Build constraint matrices
        C_qp, b_qp = self._build_constraint_matrices(u_prev)

        # Filter infinite constraints
        finite_mask = np.isfinite(b_qp)
        if not finite_mask.all():
            C_qp = C_qp[:, finite_mask]
            b_qp = b_qp[finite_mask]

        # Solve - quadprog requires float64 and Fortran contiguous
        try:
            H = np.asfortranarray(H, dtype=np.float64)
            g = np.ascontiguousarray(-g, dtype=np.float64)
            C_qp = np.asfortranarray(C_qp, dtype=np.float64)
            b_qp = np.ascontiguousarray(b_qp, dtype=np.float64)

            sol = quadprog.solve_qp(H, g, C_qp, b_qp, meq=0)
            U_opt = sol[0]
            return np.array([U_opt[i * m:(i + 1) * m] for i in range(M)])
        except Exception as e:
            warnings.warn(f"Quadprog solve failed: {e}")
            return np.tile(u_prev, (M, 1))

    def reset(self):
        """Reset solver (quadprog is stateless).

        重置求解器（quadprog 无状态）
        """
        pass
