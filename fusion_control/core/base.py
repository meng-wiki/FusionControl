# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Base component class for FusionControl framework.

组件基类模块 - 所有框架组件的根基类

This module defines the abstract base class for all components in the FusionControl
framework. It provides a standardized interface for component initialization, reset,
status management, and step execution.

本模块定义了FusionControl框架中所有组件的抽象基类。它提供了组件初始化、重置、
状态管理和步进执行的标准化接口。

Example:
    Creating a custom component by inheriting from ComponentBase::

        from fusion_control.core import ComponentBase, ComponentType

        class MyController(ComponentBase):
            def __init__(self, name: str, config: dict = None):
                super().__init__(name, ComponentType.CONTROL, config)

            def initialize(self) -> bool:
                # Custom initialization logic
                return True

            def reset(self) -> None:
                # Reset component state
                pass

            def get_status(self) -> dict:
                return {'name': self.name, 'status': self.status}
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union

import numpy as np

from fusion_control.utils.logger import init_logger
from fusion_control.core.datatypes import ComponentType, ComponentStatus


class ComponentBase(ABC):
    """Abstract base class for all framework components.

    组件基类 - 所有框架组件的根基类

    This class provides the foundational interface that all components in the
    FusionControl framework must implement. It handles common functionality
    such as configuration management, logging, and status tracking.

    本类提供了FusionControl框架中所有组件必须实现的基础接口。它处理配置管理、
    日志记录和状态跟踪等通用功能。

    Attributes:
        name: The unique identifier for the component instance.
        component_type: The type of the component (e.g., CONTROL, SIMULATOR).
        config: Configuration dictionary for the component.
        status: Current status of the component (e.g., READY, RUNNING).
        logger: Logger instance for the component.
        time_step: The time step interval for the component's operations.
        dtype: NumPy data type used for numerical operations.

    Example:
        Subclassing ComponentBase::

            class PIDController(ComponentBase):
                def __init__(self, name: str, kp: float, ki: float, kd: float):
                    config = {'kp': kp, 'ki': ki, 'kd': kd, 'dt': 0.01}
                    super().__init__(name, ComponentType.CONTROL, config)

                def initialize(self) -> bool:
                    self.status = ComponentStatus.READY
                    return True

                def reset(self) -> None:
                    self._integral = 0.0
                    self._prev_error = 0.0

                def get_status(self) -> dict:
                    return {'name': self.name, 'status': self.status.value}
    """

    def __init__(
        self,
        name: str,
        component_type: ComponentType,
        config: Dict[str, Any] = None
    ):
        """Initialize the component base.

        Args:
            name: A unique identifier for the component instance.
            component_type: The type category of the component, defined by
                ComponentType enum.
            config: Optional configuration dictionary. Supports 'time_step' or
                'dt' for time interval, and 'dtype' for numerical precision.
                Defaults to None.
        """
        self.name = name
        self.component_type = component_type
        self.config = config or {}
        self.status = ComponentStatus.UNINITIALIZED
        self.logger = init_logger(f"{self.__class__.__name__}.{name}")
        self.time_step = self.config.get('time_step', None) or self.config.get('dt', None)
        self.dtype = self.config.get('dtype', np.float32)

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the component and prepare it for operation.

        初始化组件并准备其运行

        This method should perform any necessary setup operations, such as
        allocating resources, loading models, or establishing connections.

        Returns:
            True if initialization was successful, False otherwise.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset the component to its initial state.

        重置组件到初始状态

        This method should clear any internal state accumulated during operation
        and restore the component to a clean starting condition.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        pass

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """Get the current status information of the component.

        获取组件的当前状态信息

        Returns:
            A dictionary containing status information. The exact contents
            depend on the specific component implementation, but typically
            includes 'name', 'status', and component-specific metrics.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        pass

    @property
    def dt(self) -> float:
        """Get the time step interval of the component.

        获取组件的时间步长

        Returns:
            The time step interval in seconds, or None if not set.
        """
        return self.time_step

    @dt.setter
    def dt(self, value: float):
        """Set the time step interval of the component.

        设置组件的时间步长

        Args:
            value: The time step interval in seconds.
        """
        self.time_step = value

    def step(self, *args: Any, **kwds: Any) -> Any:
        """Execute one step of the component's operation.

        执行组件的一步操作

        This is an optional method that can be overridden by subclasses to
        implement step-by-step execution logic. The default implementation
        does nothing.

        Args:
            *args: Variable positional arguments passed to the step operation.
            **kwds: Variable keyword arguments passed to the step operation.

        Returns:
            The result of the step operation, if any. The return type depends
            on the specific component implementation.
        """
        pass
