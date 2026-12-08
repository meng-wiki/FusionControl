#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Filter base class definitions for FusionControl framework.

滤波器基类模块 - FusionControl 框架中滤波/状态估计组件的抽象定义

This module defines the abstract base class for filters in FusionControl. Filters are
framework components (`ComponentBase`) of type `ComponentType.FILTER` and are responsible
for processing measurements and producing an estimated system state.

本模块定义 FusionControl 中滤波器/状态估计器的抽象基类。滤波器属于框架组件（`ComponentBase`），
类型为 `ComponentType.FILTER`，通常用于对测量值进行处理并输出估计的系统状态（`SystemState`）。

Concrete filters should implement:
    - `update(measurement) -> SystemState`: update internal estimation based on measurement

具体滤波器需要实现：
    - `update(measurement) -> SystemState`：基于测量更新内部估计并返回估计状态
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from ..core import ComponentBase, ComponentType, SystemState, ComponentStatus
import numpy as np

class FilterBase(ComponentBase):
    """Abstract filter base class.

    滤波器基类（抽象类）。

    A filter maintains an estimated state (`estimated_state`) and updates it from incoming
    measurements via `update()`.

    滤波器通过 `update()` 基于测量更新内部估计，并将结果存储在 `estimated_state` 中。
    """
    
    def __init__(self, name: str, filter_type: str, config: Dict[str, Any] = None):
        """Initialize filter base.

        初始化滤波器基类。

        Args:
            name: Filter instance name.
            filter_type: A descriptive filter type identifier (e.g., "kalman", "noisy").
            config: Optional configuration dictionary.
        """
        super().__init__(name, ComponentType.FILTER, config)
        self.filter_type = filter_type
        self.estimated_state: Optional[SystemState] = None
        
    @abstractmethod
    def update(self, measurement: np.ndarray) -> SystemState:
        """Update estimated state from a new measurement.

        使用新的测量更新状态估计。

        Args:
            measurement: Measurement vector/array from sensors or simulator.

        Returns:
            estimated_state: Updated estimated system state (`SystemState`).

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        pass
        
    def get_estimated_state(self) -> Optional[SystemState]:
        """Get the latest estimated state.

        获取最新的估计状态。

        Returns:
            The latest `SystemState` if available, otherwise None.
        """
        return self.estimated_state