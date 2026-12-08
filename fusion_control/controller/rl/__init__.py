# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Reinforcement learning (RL) controllers package for FusionControl framework.

强化学习控制器模块 - FusionControl 框架中的 RL 推理控制器集合

This package provides RL-based controllers that wrap inference-time policies from
different RL libraries, exposing a unified controller interface for FusionControl.

本包提供基于强化学习的推理控制器封装，面向不同 RL 生态（如 Stable-Baselines3、Ray RLlib），
并对外提供统一的控制器接口，便于在框架内替换与集成。

Available controllers:
    - Sb3Controller: Stable-Baselines3 推理控制器
    - RayController: Ray RLlib 推理控制器

Example:
    Import controllers from this package::

        from fusion_control.controller.rl import Sb3Controller, RayController
"""

from .sb3_controller import Sb3Controller
from .ray_controller import RayController

__all__ = [
    'Sb3Controller',
    'RayController',
]
