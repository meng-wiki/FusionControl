# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""QP Solver Module for MPC.

QP 求解器模块 - 为 MPC 控制器提供多种 QP 求解器实现

This module provides multiple QP solver implementations for Model Predictive Control:

- **PGDSolver**: Projected Gradient Descent (Numba accelerated)
- **OSQPSolver**: OSQP solver via cvxpy
- **QuadprogSolver**: Dense QP solver via quadprog library

Constraint Support:
    Implemented:
        - Input bounds: `u_min <= u <= u_max`
        - Input rate bounds: `|Δu| <= du_max`

    Interface reserved (not yet implemented):
        - State bounds: `x_min <= x <= x_max`
        - Output bounds: `y_min <= y <= y_max`
        - Terminal constraint: `x_N ∈ X_f`
        - Soft constraints: with slack variables

Example:
    Basic usage of the solver module::

        from fusion_control.controller.solver import QPConfig, QPSolverFactory

        config = QPConfig(
            A=A, B=B, C=C,
            Q=Q, R=R,
            N=20, M=5,
            u_max=100, u_min=-100, du_max=10,
        )
        solver = QPSolverFactory.create('pgd', config)
        u_seq = solver.solve(x0, x_ref, u_prev)
"""

from .base_solver import (
    QPSolverBase,
    QPSolverFactory,
    QPConfig,
    ConstraintType,
)
from .pgd_solver import PGDSolver
from .osqp_solver import OSQPSolver
from .quadprog_solver import QuadprogSolver

__all__ = [
    # Config and types
    'QPConfig',
    'ConstraintType',
    # Base and factory
    'QPSolverBase',
    'QPSolverFactory',
    # Solver implementations
    'PGDSolver',
    'OSQPSolver',
    'QuadprogSolver',
]
