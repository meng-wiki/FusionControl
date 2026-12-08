# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""Visualization module for FusionControl framework.

可视化模块 - FusionControl框架的绘图与可视化组件

This module provides visualization utilities for the FusionControl framework,
including simple plotting primitives and control-system specific visualizers.

本模块提供了FusionControl框架的可视化工具，包括简单的绘图原语和控制系统专用的可视化器。
"""

from .visual import SimpleVisual
from .control_visual import ControlVisualizer
from .color import (
    DEFAULT_COLORS,
    CLASSIC_COLORS,
    BRIGHT_COLORS,
    PASTEL_COLORS,
    DARK_COLORS,
    get_color_palette,
)


__all__ = [
    'SimpleVisual',
    'ControlVisualizer',
    # Color palettes
    'DEFAULT_COLORS',
    'CLASSIC_COLORS',
    'BRIGHT_COLORS',
    'PASTEL_COLORS',
    'DARK_COLORS',
    'get_color_palette',
]
