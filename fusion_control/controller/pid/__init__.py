# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""PID controllers package for FusionControl framework.

PID 控制模块 - FusionControl 框架中的 PID 控制器集合

This package provides classic PID controllers in both single-input-single-output (SISO)
and multi-input-multi-output (MIMO) forms, including incremental (delta) PID and
position PID variants.

本包提供经典 PID 控制器实现，覆盖 SISO/MIMO 两类场景，并包含增量式（Delta/Incremental）
与位置式（Position）两种常见形式。

Available controllers:
    - DeltaPID: 增量式 PID（SISO）
    - MIMO_DeltaPID: 增量式 PID（MIMO）
    - PositionPID: 位置式 PID（SISO）
    - MIMO_PositionPID: 位置式 PID（MIMO）

Example:
    Import controllers from this package::

        from fusion_control.controller.pid import PositionPID, DeltaPID
"""

from .increment_pid import DeltaPID, MIMO_DeltaPID
from .position_pid import PositionPID, MIMO_PositionPID

__all__ = [
    'DeltaPID',
    'MIMO_DeltaPID',
    'PositionPID',
    'MIMO_PositionPID',
]
