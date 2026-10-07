# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Controllers package for FusionControl framework.

包含多种控制算法的实现:
- PID控制器
- MPC控制器  
- 强化学习控制器
- 融合控制器

Class Hierarchy:
    BaseController (控制器基类)
        ├── BaseMPC (MPC 统一基类)
        │       ├── SimpleMPCController
        │       ├── StandardMPCController
        │       ├── CEMController
        │       ├── MPPIController / MPPIWilliamsController
        │       └── ShootingController
        ├── LQRController (无限时域 LQR)
        ├── PositionPID / DeltaPID (PID 控制器)
        ├── Sb3Controller / RayController (RL 控制器)
        └── SumController (融合控制器)
"""
from .base_controller import BaseController
from .sum_controller import SumController
from .pid.position_pid import PositionPID, MIMO_PositionPID
from .pid.increment_pid import DeltaPID, MIMO_DeltaPID
from .mpc.base_mpc import BaseMPC
from .mpc.lqr_controller import LQRController
from .mpc.cem_controller import CEMController
from .mpc.simple_mpc import SimpleMPCController
from .mpc.standard_mpc import StandardMPCController
from .mpc.mppi_controller import MPPIController, MPPIWilliamsController
from .mpc.shooting_controller import ShootingController

from .rl.sb3_controller import Sb3Controller
from .rl.ray_controller import RayController


__all__ = [
    'BaseController',
    'SumController',
    # PID
    'PositionPID',
    'MIMO_PositionPID',
    'DeltaPID',
    'MIMO_DeltaPID',
    # MPC Base
    'BaseMPC',
    # MPC Controllers
    'LQRController',
    'CEMController',
    'SimpleMPCController',
    'StandardMPCController',
    'MPPIController',
    'MPPIWilliamsController',
    'ShootingController',
    # RL
    'Sb3Controller',
    'RayController',
] 