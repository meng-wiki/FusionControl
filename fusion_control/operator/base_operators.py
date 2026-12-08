# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Base operator classes and pipeline infrastructure for FusionControl framework.

基础算子模块 - 算子基类和管道基础设施

Each operator is a callable object that accepts a numpy array (action or 
observation) and optionally a context dictionary, returning a processed array.

每个算子都是一个可调用对象，接受numpy数组（动作或观测）和可选的上下文字典，
返回处理后的数组。

The module includes:
    - BaseOperator: Extended base class with channel selection and clipping
    - OperatorPipeline: Sequential container for multiple operators
    - Operator registry and factory functions for dynamic operator creation

模块包含：
    - BaseOperator: 带有通道选择和裁剪功能的扩展基类
    - OperatorPipeline: 多个算子的顺序容器
    - 算子注册表和用于动态创建算子的工厂函数

Example:
    Creating and using operators::

        from fusion_control.operator import BaseOperator, OperatorPipeline

        class MyScaler(BaseOperator):
            def __init__(self, scale: float, **kwargs):
                super().__init__(**kwargs)
                self.scale = scale

            def step(self, data, context=None):
                return data * self.scale

        pipeline = OperatorPipeline([MyScaler(scale=2.0), MyScaler(scale=0.5)])
        output = pipeline(input_data)
"""

from __future__ import annotations
from abc import abstractmethod
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from copy import deepcopy
from ._base import OperatorBase


class BaseOperator(OperatorBase):
    """Base class for all operators with channel selection and clipping support.

    带有通道选择和裁剪支持的所有算子的基类

    This class extends OperatorBase with common functionality including:
    - Channel selection: Apply operations to specific data channels only
    - Output clipping: Automatically clip output values to a specified range
    - Tag support: Human-readable identifier for the operator
    - 2D trajectory support: Correctly handles both 1D (d,) and 2D (N, d) arrays

    本类扩展了OperatorBase，包含以下通用功能：
    - 通道选择：仅对特定数据通道应用操作
    - 输出裁剪：自动将输出值裁剪到指定范围
    - 标签支持：算子的人类可读标识符
    - 2D轨迹支持：正确处理1D (d,) 和 2D (N, d) 数组

    Attributes:
        channels: Sequence of channel indices to process, or None for all channels.
        clip: Tuple of (min, max) values for output clipping.
        tag: Human-readable tag for the operator.

    Example:
        Creating a custom operator::

            class DoubleOperator(BaseOperator):
                def step(self, data, context=None):
                    return data * 2

            # 1D data
            op = DoubleOperator(channels=[0, 1], clip=(-1.0, 1.0))
            output = op(np.array([1.0, 2.0, 3.0]))  # shape (3,)

            # 2D trajectory data
            trajectory = np.array([[1.0, 2.0, 3.0],
                                   [4.0, 5.0, 6.0]])  # shape (2, 3)
            output = op(trajectory)  # shape (2, 3)
    """

    def __init__(self, name: Optional[str] = None,
                 operator_type: Optional[str] = None,
                 config: Optional[Dict] = None,
                 clip: Optional[Tuple[float, float]] = None,
                 channels: Optional[Sequence[int]] = None,
                 tag: Optional[str] = None,
                 **kwargs):
        """Initialize the base operator.

        初始化基础算子

        Args:
            name: Unique identifier for the operator instance. Defaults to
                the class name if not provided.
            operator_type: Type category of the operator. Defaults to the
                lowercase class name if not provided.
            config: Optional configuration dictionary.
            clip: Tuple of (min, max) values for output clipping.
                Defaults to (-inf, inf) if not provided.
            channels: Sequence of channel indices to process. If None,
                all channels are processed.
            tag: Human-readable tag for the operator. Defaults to the
                class name with "Operator" suffix removed.
            **kwargs: Additional keyword arguments (ignored).

        Raises:
            ValueError: If channels is an empty sequence.
            ValueError: If clip is not a tuple of exactly two floats.
        """
        super().__init__(name or self.__class__.__name__, operator_type or self.__class__.__name__.lower(), config)

        if channels is not None and len(channels) == 0:
            raise ValueError("channels must be a non-empty sequence")
        if clip is not None and len(clip) != 2:
            raise ValueError("clip must be a tuple of two floats")
        
        self.channels = channels
        self.clip = clip if clip is not None else (-np.inf, np.inf)
        self.tag = tag if tag is not None else self.__class__.__name__.replace("Operator", "").lower()

    def _extract_channels(self, data: np.ndarray) -> np.ndarray:
        """Extract data for specified channels, handling both 1D and 2D arrays.
        
        根据通道提取数据，支持1D和2D数组
        
        For 1D arrays (d,), this selects elements at channel indices.
        For 2D arrays (N, d), this selects columns (features) at channel indices.
        
        Args:
            data: Input data, either 1D (d,) or 2D (N, d)
            
        Returns:
            Extracted data for specified channels.
            - 1D input (d,) -> 1D output (len(channels),)
            - 2D input (N, d) -> 2D output (N, len(channels))
        """
        if self.channels is None:
            return data
        
        if data.ndim == 1:
            # 1D array: direct indexing on elements
            return data[list(self.channels)]
        else:
            # 2D array: index along feature axis (last axis)
            # data[..., channels] selects columns
            return data[..., list(self.channels)]
    
    def _insert_channels(self, full_data: np.ndarray, processed_data: np.ndarray) -> np.ndarray:
        """Insert processed data back into full array at specified channels.
        
        将处理后的数据插回原数组的指定通道
        
        Args:
            full_data: Original full data array (will be copied)
            processed_data: Processed data for specified channels
            
        Returns:
            Full data with processed values inserted at channel positions
        """
        output = full_data.copy()
        
        if full_data.ndim == 1:
            output[list(self.channels)] = processed_data
        else:
            output[..., list(self.channels)] = processed_data
        
        return output

    def __call__(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Apply the operator to input data with channel selection and clipping.

        将算子应用于输入数据，支持通道选择和裁剪

        This method handles channel extraction, processes the data through
        the step() method, applies clipping, and reassembles the output.
        Supports both 1D (d,) and 2D trajectory (N, d) arrays.

        此方法处理通道提取，通过step()方法处理数据，应用裁剪，并重新组装输出。
        支持1D (d,) 和 2D轨迹 (N, d) 数组。

        Args:
            data: Input numpy array to be processed. Can be:
                - 1D array of shape (d,) for single-point data
                - 2D array of shape (N, d) for trajectory data
            context: Optional dictionary containing additional context
                information for the operation.

        Returns:
            Processed numpy array with the same shape as input.
        """
        # Extract target data based on channels (handles 1D and 2D)
        target_data = self._extract_channels(data)
        
        # Process the target data
        processed_data = self.step(target_data, context)

        if self.clip is not None and isinstance(processed_data, np.ndarray):
            processed_data = np.clip(processed_data, self.clip[0], self.clip[1])
        
        # If no channels specified, return processed data directly
        # note when data is a Dict or DataFrame, the channel will be None
        if self.channels is None:
            return processed_data
        
        # Insert processed data back into full array (handles 1D and 2D)
        return self._insert_channels(data, processed_data)

    @abstractmethod
    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Implementation of the operator logic.

        算子逻辑的实现

        Subclasses should override this method instead of __call__.
        This method receives pre-processed data (channel-selected) and
        should return the transformed data.

        子类应该重写此方法而不是__call__。此方法接收预处理的数据（通道选择后）
        并应返回转换后的数据。

        Args:
            data: The data to process (either full data or selected channels).
            context: Optional context dictionary with additional information.

        Returns:
            Processed data array.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError


class OperatorPipeline(OperatorBase):
    """Container that sequentially applies a list of operators.

    顺序应用算子列表的容器

    This class allows chaining multiple operators together into a single
    callable that applies each operator in sequence.

    本类允许将多个算子链接成一个可调用对象，按顺序应用每个算子。

    Attributes:
        operators: List of operators to apply in sequence.

    Example:
        Creating an operator pipeline::

            from fusion_control.operator import OperatorPipeline, GaussianNoise, ClampOperator

            pipeline = OperatorPipeline([
                GaussianNoise(std=0.1),
                ClampOperator(min_value=-1, max_value=1)
            ])
            output = pipeline(input_data)
    """

    def __init__(self, operators: Optional[Sequence[BaseOperator]] = None):
        """Initialize the operator pipeline.

        初始化算子管道

        Args:
            operators: Sequence of operators to apply in order.
                Defaults to an empty list if not provided.
        """
        super().__init__(name="pipeline", operator_type="pipeline")
        self.operators: List[BaseOperator] = list(operators or [])

    def reset(self) -> None:
        """Reset all operators in the pipeline to their initial states.

        重置管道中的所有算子到初始状态
        """
        for op in self.operators:
            op.reset()

    def __call__(self, data: Union[np.ndarray, Dict, pd.DataFrame], context: Optional[Dict] = None) -> np.ndarray:
        """Apply all operators in sequence to the input data.

        按顺序将所有算子应用于输入数据

        Args:
            data: Input data to be processed. Can be numpy array, dict,
                or pandas DataFrame.
            context: Optional dictionary containing additional context
                information passed to each operator.

        Returns:
            Processed data after all operators have been applied.
        """
        output = deepcopy(data)
        for op in self.operators:
            output = op(output, context)
        return output


# Global operator registry for dynamic operator creation
OPERATOR_REGISTRY: Dict[str, Callable[..., BaseOperator]] = {}


def register_operator(name: str):
    """Decorator to register an operator class in the global registry.

    将算子类注册到全局注册表的装饰器

    Args:
        name: The unique name to register the operator under.

    Returns:
        Decorator function that registers the class and returns it unchanged.

    Example:
        Registering a custom operator::

            @register_operator("my_operator")
            class MyOperator(BaseOperator):
                def step(self, data, context=None):
                    return data * 2
    """

    def decorator(cls):
        OPERATOR_REGISTRY[name] = cls
        return cls

    return decorator


def build_operator(config) -> Optional[OperatorBase]:
    """Build a single operator from configuration or return existing instance.

    从配置构建单个算子或返回现有实例

    This factory function creates operator instances from configuration
    dictionaries. If an already instantiated operator is passed, it is
    returned directly.

    此工厂函数从配置字典创建算子实例。如果传入已实例化的算子，则直接返回。

    Args:
        config: Either a configuration dictionary with 'name' key and
            optional 'params' dict, or an already instantiated OperatorBase.
            Can also be None.

    Returns:
        Instantiated and initialized operator, or None if config is None.

    Raises:
        ValueError: If config is a dict but missing the required 'name' key.
        KeyError: If the operator name is not found in the registry.

    Example:
        Building an operator from config::

            config = {
                "name": "gaussian_noise",
                "params": {"std": 0.1, "instance_name": "my_noise"}
            }
            operator = build_operator(config)
    """
    if config is None:
        return None
    # If it's already an instantiated operator (BaseOperator or Pipeline), return it directly
    if isinstance(config, OperatorBase):
        return config
    if not isinstance(config, dict) or "name" not in config:
        raise ValueError(f"Operator config must be dict with key 'name', got: {config}")
    name = config["name"]
    params = dict(config.get("params", {}))
    instance_name = params.pop("instance_name", None)
    if name not in OPERATOR_REGISTRY:
        raise KeyError(f"Operator '{name}' is not registered.")
    operator = OPERATOR_REGISTRY[name](name=instance_name, **params)
    operator.initialize()
    return operator


def build_operator_pipeline(config_list: Optional[Iterable]) -> Optional[OperatorPipeline]:
    """Build an operator pipeline from a list of operator configurations.

    从算子配置列表构建算子管道

    This factory function creates an OperatorPipeline from a list of
    operator configuration dictionaries.

    此工厂函数从算子配置字典列表创建OperatorPipeline。

    Args:
        config_list: Iterable of operator configurations. Each item can be
            a configuration dictionary or an already instantiated operator.
            Can be None or empty.

    Returns:
        OperatorPipeline containing all successfully built operators,
        or None if config_list is empty or all configs failed.

    Example:
        Building a pipeline from config::

            configs = [
                {"name": "gaussian_noise", "params": {"std": 0.1}},
                {"name": "clamp", "params": {"min_value": -1, "max_value": 1}}
            ]
            pipeline = build_operator_pipeline(configs)
    """
    if not config_list:
        return None
    operators: List[BaseOperator] = []
    for cfg in config_list:
        op = build_operator(cfg)
        if op is not None:
            operators.append(op)
    if not operators:
        return None
    return OperatorPipeline(operators)
