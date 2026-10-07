# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Filters package for FusionControl framework.

滤波器模块 - FusionControl 框架中的滤波/噪声处理组件集合

This package contains filtering components used to smooth signals, reduce measurement
noise, and estimate system state. In the current codebase it exports:

    - `KalmanFilter`: Kalman filtering / state estimation
    - `NoisyFilter`: simple noise injection / noise processing filter

本包包含用于信号平滑、测量噪声抑制与状态估计的滤波组件。目前对外导出：

    - `KalmanFilter`：卡尔曼滤波/状态估计
    - `NoisyFilter`：简单噪声注入/噪声处理滤波器

Example:
    Import filters from this package::

        from fusion_control.filter import KalmanFilter, NoisyFilter

"""

from .kalman_filter import KalmanFilter
from .noisy_filter import NoisyFilter

__all__ = [
    'KalmanFilter',
    'NoisyFilter',
] 