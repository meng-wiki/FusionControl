# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Simple data transformation operators for FusionControl framework.

简单数据变换算子模块 - 用于数据提取、缩放和归一化

This module provides simple but commonly used operators for data extraction,
scaling, normalization, and error computation. These operators form the
foundation for more complex data processing pipelines.

本模块提供简单但常用的数据提取、缩放、归一化和误差计算算子。
这些算子构成了更复杂数据处理管道的基础。

The module includes:
    - Extract2numpyOperator: Extract data from dict/DataFrame to numpy array
    - ErrorPenaltyOperator: Compute error relative to target
    - RescaleOperator: Rescale data between ranges
    - ScaleOperator: Simple scaling by a factor
    - MeanStdOperator: Z-score normalization

模块包含：
    - Extract2numpyOperator: 从dict/DataFrame提取数据到numpy数组
    - ErrorPenaltyOperator: 计算相对于目标的误差
    - RescaleOperator: 在范围间重新缩放数据
    - ScaleOperator: 简单的因子缩放
    - MeanStdOperator: Z-score归一化

Example:
    Using simple operators::

        from fusion_control.operator import RescaleOperator, MeanStdOperator

        # Rescale data from [0, 100] to [-1, 1]
        rescale_op = RescaleOperator(
            min_value=[0], max_value=[100],
            min_scale=[-1], max_scale=[1]
        )
        scaled_data = rescale_op(raw_data)

        # Z-score normalization
        normalize_op = MeanStdOperator(mean=[50], std=[20])
        normalized = normalize_op(raw_data)
"""

from typing import Optional, Dict, Sequence, List, Tuple
import numpy as np
from collections import deque

from pandas import DataFrame
from typing import Union
from .base_operators import BaseOperator, register_operator


@register_operator("extract2numpy")
class Extract2numpyOperator(BaseOperator):
    """Operator to extract data from dictionary or DataFrame to numpy array.

    从字典或DataFrame提取数据到numpy数组的算子

    This operator converts various data formats (dict, DataFrame) into
    numpy arrays for downstream processing. If the input is already a
    numpy array, it is returned unchanged.

    此算子将各种数据格式（dict、DataFrame）转换为numpy数组以供下游处理。
    如果输入已经是numpy数组，则原样返回。

    Attributes:
        keys: Optional sequence of keys to extract. If None, extracts all.
    """

    def __init__(self, keys: Optional[Sequence[str]] = None,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the extract to numpy operator.

        初始化提取到numpy算子

        Args:
            keys: Sequence of keys to extract from dict/DataFrame.
                If None, all keys/columns are extracted.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="extract2numpy", **kwargs)
        self.keys = keys

    def step(self, data: Union[np.ndarray, Dict, DataFrame], context: Optional[Dict] = None) -> np.ndarray:
        """Extract data to numpy array format.

        将数据提取为numpy数组格式

        Args:
            data: Input data (numpy array, dict, or DataFrame).
            context: Optional context dictionary (unused).

        Returns:
            Numpy array containing the extracted data.

        Raises:
            ValueError: If data type is not supported.
        """
        if isinstance(data, np.ndarray):
            return data
        elif isinstance(data, Dict):
            if self.keys:
                return np.array([data[key] for key in self.keys], dtype=np.float32)
            else:
                return np.array(list(data.values()), dtype=np.float32)
        elif isinstance(data, DataFrame):
            if self.keys:
                return np.array([data[key].values for key in self.keys], dtype=np.float32)
            else:
                return np.array(data.values, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")


@register_operator("error_penalty")
class ErrorPenaltyOperator(BaseOperator):
    """Error penalty computation operator with trajectory support.

    支持轨迹的误差惩罚计算算子

    This operator computes the error between input data and a target value.
    Optionally normalizes the error by the target value. Supports both static
    target (set at initialization) and dynamic target (from context).

    此算子计算输入数据与目标值之间的误差。可选择按目标值归一化误差。
    支持静态目标（初始化时设置）和动态目标（从context获取）。

    Formula:
        - If penalty_flag: output = (data - target) / target
        - Else: output = data - target

    公式：
        - 如果penalty_flag: 输出 = (data - target) / target
        - 否则: 输出 = data - target

    Attributes:
        default_target: Default target values for error computation.
        penalty_flag: Whether to normalize error by target.
        eps_value: Small value to prevent division by zero.

    Example:
        # Static target (1D data)
        op = ErrorPenaltyOperator(target=[10.0, 20.0], channels=[0, 1])
        error = op(np.array([12.0, 25.0]))

        # Dynamic target via context (2D trajectory)
        op = ErrorPenaltyOperator(target=[10.0, 20.0], channels=[0, 1])
        trajectory = np.array([[12.0, 25.0], [15.0, 22.0]])  # (N, d)
        target_traj = np.array([[10.0, 20.0], [10.0, 20.0]])  # (N, d)
        error = op(trajectory, context={'target': target_traj})
    """

    def __init__(self, target: Sequence[float], penalty_flag: Optional[bool] = True,
                 channels: Optional[Sequence[int]] = None, name: Optional[str] = None,
                 eps_value: float = 1e-10, **kwargs):
        """Initialize the error penalty operator.

        初始化误差惩罚算子

        Args:
            target: Default target values for error computation.
            penalty_flag: If True, normalizes error by target.
                Defaults to True.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            eps_value: Small value for numerical stability in division.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="error_penalty", **kwargs)
        target_arr = np.array(target, dtype=np.float32)
        # Store default target for the selected channels
        if self.channels is not None:
            self.default_target = target_arr[list(self.channels)]
        else:
            self.default_target = target_arr
        self.penalty_flag = penalty_flag
        self.eps_value = eps_value

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Compute error relative to target.

        计算相对于目标的误差

        Supports both 1D (d,) and 2D trajectory (N, d) data. If context
        contains 'target' key, uses that instead of default target.

        支持1D (d,) 和 2D轨迹 (N, d) 数据。如果context包含'target'键，
        则使用context中的target而非默认target。

        Args:
            data: Input data array. Can be 1D (d,) or 2D (N, d).
            context: Optional context dictionary. If contains 'target' key,
                uses that target (can be trajectory-shaped).

        Returns:
            Error array with same shape as input, optionally normalized.
        """
        # Get target: prefer context target, fallback to default
        if context and 'target' in context and context['target'] is not None:
            target = np.asarray(context['target'], dtype=np.float32)
            # If channels specified and target is full-dimensional, extract channels
            if self.channels is not None:
                if target.ndim == 1:
                    target = target[list(self.channels)]
                else:
                    target = target[..., list(self.channels)]
        else:
            target = self.default_target
        
        error = data - target
        if self.penalty_flag:
            return error / (target + self.eps_value)
        else:
            return error


@register_operator("rescale")
class RescaleOperator(BaseOperator):
    """Data rescaling operator between arbitrary ranges.

    任意范围间的数据重缩放算子

    This operator rescales data from one range [min_value, max_value] to
    another range [min_scale, max_scale]. Supports both forward and
    inverse transformations.

    此算子将数据从一个范围[min_value, max_value]重缩放到另一个范围
    [min_scale, max_scale]。支持正向和反向变换。

    Formula (forward):
        output = (data - min_value) / (max_value - min_value) * (max_scale - min_scale) + min_scale

    公式（正向）：
        输出 = (data - min_value) / (max_value - min_value) * (max_scale - min_scale) + min_scale

    Attributes:
        min_value: Source range lower bound.
        max_value: Source range upper bound.
        min_scale: Target range lower bound.
        max_scale: Target range upper bound.
        forward_mode: If True, scales from data range to scale range.
        eps_value: Small value to prevent division by zero.
    """

    def __init__(self,
                 min_value: Sequence[float], max_value: Sequence[float],
                 min_scale: Sequence[float] = [-1.0, ], max_scale: Sequence[float] = [1.0, ],
                 forward_mode: Optional[bool] = True,
                 eps_value: float = 1e-10, channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the rescale operator.

        初始化重缩放算子

        Args:
            min_value: Source range lower bound(s).
            max_value: Source range upper bound(s).
            min_scale: Target range lower bound(s). Defaults to [-1.0].
            max_scale: Target range upper bound(s). Defaults to [1.0].
            forward_mode: If True, scales data to scale range.
                If False, scales from scale range back to data range.
                Defaults to True.
            eps_value: Small value for numerical stability. Defaults to 1e-10.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If min_value and max_value have different lengths.
        """
        super().__init__(name=name, channels=channels, operator_type="rescale", **kwargs)
        self.min_value = np.array(min_value, dtype=np.float32)
        self.max_value = np.array(max_value, dtype=np.float32)
        self.data_range = self.max_value - self.min_value
        self.forward_mode = forward_mode
        self.min_scale = np.array(min_scale, dtype=np.float32)
        self.max_scale = np.array(max_scale, dtype=np.float32)
        self.scale_range = self.max_scale - self.min_scale
        self.eps_value = eps_value

        # Validation
        if len(self.min_value) != len(self.max_value):
            raise ValueError("min_value and max_value must have the same length")

    def step(self, data: np.ndarray, context: Optional[Dict] = {}) -> np.ndarray:
        """Rescale data between ranges.

        在范围间重缩放数据

        Args:
            data: Input data array.
            context: Optional context dictionary (unused).

        Returns:
            Rescaled data array.
        """
        data = np.array(data, dtype=np.float32)

        if self.forward_mode:
            # Avoid division by zero
            norm_data = (data - self.min_value) / (self.data_range + self.eps_value)
            norm_data = norm_data * self.scale_range + self.min_scale
        else:
            norm_data = (data - self.min_scale) / (self.scale_range + self.eps_value)
            norm_data = norm_data * self.data_range + self.min_value
        return norm_data
    
@register_operator("scale")
class ScaleOperator(RescaleOperator):
    """Simple scale operator that multiplies input by a factor.

    简单缩放算子 - 将输入乘以因子

    This operator is a simplified version of RescaleOperator that
    performs a simple multiplication by a scale factor.

    此算子是RescaleOperator的简化版本，执行简单的因子乘法。

    Formula: output = data * scale_factor
    公式：输出 = data * scale_factor

    Note:
        The bias_value parameter is defined but not currently used.
        此bias_value参数已定义但目前未使用。
    """

    def __init__(self, scale_factor: float, bias_value: float = 0.0,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the scale operator.

        初始化缩放算子

        Args:
            scale_factor: Multiplication factor for scaling.
            bias_value: Bias value (currently unused). Defaults to 0.0.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(
            min_value=[0.0],
            max_value=[1.0],
            min_scale=0.0,
            max_scale=scale_factor,
            forward_mode=True,
            eps_value=0.0,
            channels=channels,
            name=name,
            **kwargs
        )


@register_operator("mean_std")
class MeanStdOperator(BaseOperator):
    """Z-score normalization operator using mean and standard deviation.

    使用均值和标准差的Z-score归一化算子

    This operator performs Z-score normalization (standardization) on
    the input data. Supports both forward (normalize) and inverse
    (denormalize) transformations.

    此算子对输入数据执行Z-score归一化（标准化）。支持正向（归一化）
    和反向（反归一化）变换。

    Formula (forward): output = (data - mean) / std
    Formula (inverse): output = data * std + mean

    公式（正向）：输出 = (data - mean) / std
    公式（反向）：输出 = data * std + mean

    Attributes:
        mean: Mean values for normalization.
        std: Standard deviation values for normalization.
        forward_mode: If True, normalizes; if False, denormalizes.
        eps_value: Small value to prevent division by zero.
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float],
                 eps_value: float = 1e-10, forward_mode: Optional[bool] = True,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the mean-std normalization operator.

        初始化均值-标准差归一化算子

        Args:
            mean: Mean values for each dimension.
            std: Standard deviation values for each dimension.
            eps_value: Small value for numerical stability. Defaults to 1e-10.
            forward_mode: If True, normalizes (subtract mean, divide by std).
                If False, denormalizes (multiply by std, add mean).
                Defaults to True.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="mean_std", **kwargs)
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.forward_mode = forward_mode
        self.eps_value = eps_value

    def step(self, data: np.ndarray, context: Optional[Dict] = {}) -> np.ndarray:
        """Apply Z-score normalization or denormalization.

        应用Z-score归一化或反归一化

        Args:
            data: Input data array.
            context: Optional context dictionary (unused).

        Returns:
            Normalized or denormalized data array.
        """
        data = np.array(data, dtype=np.float32)
        if self.forward_mode:
            norm_data = (data - self.mean) / (self.std + self.eps_value)
        else:
            norm_data = data * self.std + self.mean
        return norm_data

