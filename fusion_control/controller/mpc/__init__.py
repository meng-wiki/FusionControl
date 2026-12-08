# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""MPC control module for FusionControl framework.

MPC 控制模块 - FusionControl 框架的 MPC/LQR/采样优化控制器集合

This package provides multiple model-based controllers including LQR, unconstrained
MPC (Riccati form), standard constrained MPC (QP form), and sampling-based methods.

本包提供多种基于模型的控制器实现，包括 LQR、无约束 MPC（Riccati 形式）、
带约束的标准 MPC（QP 形式）以及采样类控制方法。

Class Hierarchy:
    BaseController (from fusion_control.controller)
        └── BaseMPC (MPC 统一基类)
                ├── SimpleMPCController: 有限时域 MPC（Riccati 形式，无约束）
                ├── StandardMPCController: 标准 MPC（QP 形式，带约束）
                ├── CEMController: 交叉熵方法（CEM）
                ├── MPPIController: MPPI 控制器
                ├── MPPIWilliamsController: Williams 版本 MPPI
                └── ShootingController: 打靶法控制器
        └── LQRController: 无限时域 LQR（不继承 BaseMPC）

Trajectory Support:
    All MPC controllers support flexible target formats:
    - Single point target: shape (d,) → automatically expanded to constant trajectory
    - N-step trajectory: shape (N, d) → used directly for time-varying reference tracking

Example:
    Import and use controllers::

        from fusion_control.controller.mpc import StandardMPCController, MPPIController

        # Create controller
        ctrl = StandardMPCController(name="mpc", config={...})

        # Single point target (backward compatible)
        u = ctrl.policy(x, target=x_ref)

        # N-step trajectory target (new feature)
        trajectory = np.array([...])  # shape: (N, n)
        u = ctrl.policy(x, target=trajectory)
"""

from .base_mpc import BaseMPC
from .lqr_controller import LQRController
from .simple_mpc import SimpleMPCController
from .standard_mpc import StandardMPCController
from .cem_controller import CEMController
from .mppi_controller import MPPIController, MPPIWilliamsController
from .shooting_controller import ShootingController

__all__ = [
    # Base class
    'BaseMPC',
    # LQR (infinite horizon, separate from BaseMPCController)
    'LQRController',
    # Finite-horizon MPC
    'SimpleMPCController',
    'StandardMPCController',
    # Sampling-based MPC
    'CEMController',
    'MPPIController',
    'MPPIWilliamsController',
    # Shooting-based
    'ShootingController',
]
