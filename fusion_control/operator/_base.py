# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Abstract base class for operators in FusionControl framework.

算子抽象基类模块 - 所有算子的根基类

This module defines the abstract base class for all operators in the FusionControl
framework. Operators are callable components that transform input data arrays,
similar to filter architectures in signal processing.

本模块定义了FusionControl框架中所有算子的抽象基类。算子是可调用的组件，
用于转换输入数据数组，类似于信号处理中的滤波器架构。

Example:
    Creating a custom operator by inheriting from OperatorBase::

        from fusion_control.operator import OperatorBase
        import numpy as np

        class MyOperator(OperatorBase):
            def __init__(self, name: str, scale: float = 1.0):
                super().__init__(name, "my_operator", {"scale": scale})
                self.scale = scale

            def __call__(self, data: np.ndarray, context=None) -> np.ndarray:
                return data * self.scale
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from ..core import ComponentBase, ComponentType, ComponentStatus


class OperatorBase(ComponentBase, ABC):
    """Abstract base class for all operators, similar to filter architecture.

    算子基类 - 所有算子的根基类，类似于滤波器架构

    This class provides the foundational interface that all operators in the
    FusionControl framework must implement. It inherits from ComponentBase
    and adds operator-specific functionality.

    本类提供了FusionControl框架中所有算子必须实现的基础接口。它继承自ComponentBase
    并添加了算子特定的功能。

    Attributes:
        name: The unique identifier for the operator instance.
        operator_type: The type of the operator (e.g., "noise", "filter").
        config: Configuration dictionary for the operator.
        status: Current status of the operator.

    Example:
        Subclassing OperatorBase::

            class ScaleOperator(OperatorBase):
                def __init__(self, name: str, factor: float):
                    super().__init__(name, "scale", {"factor": factor})
                    self.factor = factor

                def __call__(self, data: np.ndarray, context=None) -> np.ndarray:
                    return data * self.factor
    """

    def __init__(self, name: str, operator_type: str, config: Optional[Dict[str, Any]] = None):
        """Initialize the operator base.

        初始化算子基类

        Args:
            name: A unique identifier for the operator instance.
            operator_type: The type category of the operator (e.g., "noise",
                "filter", "transform").
            config: Optional configuration dictionary for the operator.
                Defaults to None.
        """
        super().__init__(name, ComponentType.OPERATOR, config or {})
        self.operator_type = operator_type

    def initialize(self) -> bool:
        """Initialize the operator and prepare it for operation.

        初始化算子并准备其运行

        This method resets the operator state and sets the status to READY.

        Returns:
            True if initialization was successful.
        """
        self.reset()
        self.status = ComponentStatus.READY
        return True

    def reset(self) -> None:
        """Reset the operator to its initial state.

        重置算子到初始状态

        Override this method in subclasses if the operator is stateful
        and needs to clear accumulated state.

        如果算子是有状态的并且需要清除累积状态，请在子类中重写此方法。
        """
        pass

    def get_status(self) -> Dict[str, Any]:
        """Get the current status information of the operator.

        获取算子的当前状态信息

        Returns:
            A dictionary containing:
                - name: The operator instance name
                - operator_type: The type of the operator
                - status: Current status value
        """
        return {
            "name": self.name,
            "operator_type": self.operator_type,
            "status": self.status.value,
        }

    @abstractmethod
    def __call__(self, data: np.ndarray, context: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Apply the operator to input data.

        将算子应用于输入数据

        Args:
            data: Input numpy array to be processed.
            context: Optional dictionary containing additional context
                information for the operation.

        Returns:
            Processed numpy array.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        pass