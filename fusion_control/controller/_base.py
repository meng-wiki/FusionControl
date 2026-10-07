#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Controller base class definitions for FusionControl framework.

控制器基类模块 - FusionControl 框架中控制器接口的抽象定义

This module defines the abstract base class for controllers in FusionControl.
Controllers are framework components (`ComponentBase`) of type `ComponentType.CONTROL`
and must implement a policy for computing actions, as well as reset/status interfaces.

本模块定义 FusionControl 中控制器的抽象基类。控制器属于框架组件（`ComponentBase`），
类型为 `ComponentType.CONTROL`，并需要实现用于计算控制量的 `policy()` 方法，以及
`reset()`、`get_status()` 等标准接口。

Note:
    The abstract signature uses `SystemState` as the observation type. Concrete controllers
    in this repository may accept numpy arrays for convenience, but should conceptually map
    to system state observations.

    抽象接口以 `SystemState` 作为观测输入类型；本仓库中的具体控制器实现可能为了易用性
    接受 numpy 数组，但概念上应对应系统状态观测。
"""

from ..core import ComponentBase, ComponentType, SystemState
from typing import Dict, Any, List, Optional, Tuple, Union
from abc import abstractmethod
import numpy as np
import pandas as pd

class ControllerBase(ComponentBase):
    """Abstract controller base class.

    控制器基类（抽象类）。

    Subclasses must implement:
        - `policy`: compute control action from observation (and optional info)
        - `reset`: reset internal controller state
        - `get_status`: return a status snapshot (name/status/metrics etc.)
        - `get_control_performance`: return performance indicators if applicable
    """
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        """Initialize the controller base.

        初始化控制器基类。

        Args:
            name: Controller instance name.
            config: Optional configuration dictionary.
        """
        super().__init__(name, ComponentType.CONTROL, config)
        self.config = config
        
    @abstractmethod
    def policy(self, observation: SystemState,  info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action from observation.

        根据观测计算控制指令。

        Args:
            observation: Current system observation/state (`SystemState`).
            info: Optional extra information for the policy (e.g., reference signals, constraints).

        Returns:
            action: Control action as a numpy array. Shape depends on the controller/action space.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        pass
    
    @abstractmethod
    def reset(self):
        """Reset controller internal state.

        重置控制器内部状态。

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        pass

    def get_status(self) -> Dict[str, Any]:
        """Get controller status snapshot.

        获取控制器状态信息。

        Returns:
            A dictionary containing controller status fields. Typical keys include
            name/status and controller-specific metrics.
        """
        pass


    def get_control_performance(self) -> Dict[str, float]:
        """Get controller performance indicators.

        获取控制器性能指标（如有）。

        Returns:
            A dictionary of scalar performance indicators.
        """
        pass
    
    def __call__(self, *args: Any, **kwds: Any) -> Any:
        """Call controller like a function (delegates to `step`).

        允许将控制器实例当作函数调用，本质上会转发到 `step()` 方法。
        """
        return self.step(*args, **kwds)
