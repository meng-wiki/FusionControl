# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""System configuration module.

系统组态模块 - 实现整体系统的配置、管理和协调

This module provides the UnitSystem class, which integrates DataLoader, Controller,
and Simulator components for unified training, verification, testing, and deployment.

本模块提供了 UnitSystem 类，该类集成了 DataLoader、Controller 和 Simulator 组件，
用于统一的训练、验证、测试和部署。
"""

from .base_system import UnitSystem

__all__ = [
    'UnitSystem',
]
