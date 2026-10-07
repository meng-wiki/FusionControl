# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn, dingsiqi@enn.cn
#
"""Signal processing operators for FusionControl framework.

信号处理算子模块 - 用于信号变换和处理

This module provides signal processing operators including noise injection,
filtering, rate limiting, and derivative/integral calculations. These operators
are commonly used in control systems for signal conditioning and augmentation.

本模块提供信号处理算子，包括噪声注入、滤波、速率限制和微分/积分计算。
这些算子通常用于控制系统中的信号调理和增强。

The module includes:
    - Noise operators: GaussianNoise, UniformNoise
    - Signal conditioning: ClampOperator, RateLimiter, LowPassFilter
    - Time-domain: DelaySignal, IntegralOperator, DerivativeOperator
    - Advanced filtering: NoisyFilter (wraps filter module)

模块包含：
    - 噪声算子：GaussianNoise、UniformNoise
    - 信号调理：ClampOperator、RateLimiter、LowPassFilter
    - 时域处理：DelaySignal、IntegralOperator、DerivativeOperator
    - 高级滤波：NoisyFilter（封装滤波器模块）

Example:
    Using signal operators::

        from fusion_control.operator import GaussianNoise, LowPassFilter

        # Add Gaussian noise to signal
        noise_op = GaussianNoise(mean=0.0, std=0.01)
        noisy_signal = noise_op(clean_signal)

        # Apply low-pass filtering
        filter_op = LowPassFilter(alpha=0.8)
        filtered_signal = filter_op(noisy_signal)
"""

from typing import Dict, Optional, Sequence
from collections import deque
import numpy as np

from .base_operators import BaseOperator, register_operator
from ..filter.noisy_filter import NoisyFilter as NoisyFilterImpl


@register_operator("gaussian_noise")
class GaussianNoise(BaseOperator):
    """Gaussian noise injection operator.

    高斯噪声注入算子

    This operator adds Gaussian-distributed random noise to the input signal.
    Useful for data augmentation and robustness testing.

    此算子向输入信号添加高斯分布的随机噪声。适用于数据增强和鲁棒性测试。

    Attributes:
        mean: Mean value of the Gaussian distribution.
        std: Standard deviation of the Gaussian distribution.
    """

    def __init__(self, mean: float = 0.0, std: float = 0.01,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the Gaussian noise operator.

        初始化高斯噪声算子

        Args:
            mean: Mean of the Gaussian noise. Defaults to 0.0.
            std: Standard deviation of the noise. Defaults to 0.01.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="gaussian_noise", **kwargs)
        self.mean = mean
        self.std = std

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Add Gaussian noise to input data.

        向输入数据添加高斯噪声

        Args:
            data: Input array to add noise to.
            context: Optional context dictionary (unused).

        Returns:
            Array with added Gaussian noise.
        """
        noise = np.random.normal(self.mean, self.std, size=data.shape).astype(np.float32)
        output = data + noise
        return output

@register_operator("uniform_noise")
class UniformNoise(BaseOperator):
    """Uniform noise injection operator.

    均匀噪声注入算子

    This operator adds uniformly-distributed random noise to the input signal.
    Useful for bounded noise simulation.

    此算子向输入信号添加均匀分布的随机噪声。适用于有界噪声模拟。

    Attributes:
        low: Lower bound of the uniform distribution.
        high: Upper bound of the uniform distribution.
    """

    def __init__(self, low: float = -0.01, high: float = 0.01,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the uniform noise operator.

        初始化均匀噪声算子

        Args:
            low: Lower bound of noise range. Defaults to -0.01.
            high: Upper bound of noise range. Defaults to 0.01.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="uniform_noise", **kwargs)
        self.low = low
        self.high = high

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Add uniform noise to input data.

        向输入数据添加均匀噪声

        Args:
            data: Input array to add noise to.
            context: Optional context dictionary (unused).

        Returns:
            Array with added uniform noise.
        """
        noise = np.random.uniform(self.low, self.high, size=data.shape).astype(np.float32)
        output = data + noise
        return output


@register_operator("clamp")
class ClampOperator(BaseOperator):
    """Value clamping operator.

    值裁剪算子

    This operator clips input values to a specified range [min_value, max_value].

    此算子将输入值裁剪到指定范围[min_value, max_value]。

    Attributes:
        min_value: Minimum allowed value.
        max_value: Maximum allowed value.
    """

    def __init__(self, min_value: float = -1.0, max_value: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the clamp operator.

        初始化裁剪算子

        Args:
            min_value: Minimum allowed value. Defaults to -1.0.
            max_value: Maximum allowed value. Defaults to 1.0.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="clamp", **kwargs)
        self.min_value = min_value
        self.max_value = max_value

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Clamp input values to specified range.

        将输入值裁剪到指定范围

        Args:
            data: Input array to clamp.
            context: Optional context dictionary (unused).

        Returns:
            Array with values clamped to [min_value, max_value].
        """
        output = np.clip(data, self.min_value, self.max_value)
        return output


@register_operator("rate_limiter")
class RateLimiter(BaseOperator):
    """Rate limiting operator for signal smoothing.

    速率限制算子 - 用于信号平滑

    This operator limits the maximum change (delta) between consecutive
    values, preventing sudden jumps in the signal. Useful for smooth
    control transitions.

    此算子限制连续值之间的最大变化（增量），防止信号突然跳变。
    适用于平滑控制过渡。

    Attributes:
        max_delta: Maximum allowed change per step.
        prev: Previous output value (stateful).
    """

    def __init__(self, max_delta: float = 0.1,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the rate limiter operator.

        初始化速率限制算子

        Args:
            max_delta: Maximum allowed change per step. Defaults to 0.1.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="rate_limiter", **kwargs)
        self.max_delta = float(max_delta)
        self.prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset the rate limiter state.

        重置速率限制器状态
        """
        self.prev = None

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Apply rate limiting to input data.

        对输入数据应用速率限制

        Args:
            data: Input array.
            context: Optional context dictionary (unused).

        Returns:
            Rate-limited output array.
        """
        if self.prev is None:
            self.prev = np.array(data, copy=True)
            return data

        delta = data - self.prev
        delta = np.clip(delta, -self.max_delta, self.max_delta)
        self.prev = self.prev + delta
        output = self.prev
        return output


@register_operator("delay")
class DelaySignal(BaseOperator):
    """Signal delay operator.

    信号延迟算子

    This operator inserts a fixed step delay in the signal path. Useful for
    simulating communication delays or system latency.

    此算子在信号路径中插入固定步长的延迟。适用于模拟通信延迟或系统延迟。

    Attributes:
        delay_steps_fixed: Fixed number of delay steps.
        delay_steps_range: Optional range for random delay selection.
        delay_steps: Current active delay steps.
        fill_value: Value to fill the initial buffer, or None to use input.
        buffer: Internal delay buffer (stateful).
    """

    def __init__(self, delay_steps: int = 1,
                 delay_steps_range: Optional[Sequence[int]] = None,
                 fill_value: Optional[float] = None,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the delay signal operator.

        初始化信号延迟算子

        Args:
            delay_steps: Number of steps to delay. Defaults to 1.
            delay_steps_range: Optional [min, max] range for random delay.
                If provided, delay is randomly selected from this range
                on each reset.
            fill_value: Value to fill initial buffer. If None, uses
                the first input value.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="delay", **kwargs)
        self.delay_steps_fixed = max(int(delay_steps), 0)
        self.delay_steps_range = delay_steps_range
        self.delay_steps = self.delay_steps_fixed
        self.fill_value = fill_value
        self.buffer: Optional[deque] = None

    def reset(self) -> None:
        """Reset the delay buffer and optionally randomize delay.

        重置延迟缓冲区并可选地随机化延迟
        """
        self.buffer = None
        if self.delay_steps_range is not None and len(self.delay_steps_range) == 2:
            self.delay_steps = np.random.randint(self.delay_steps_range[0], self.delay_steps_range[1] + 1)
        else:
            self.delay_steps = self.delay_steps_fixed

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Apply delay to input signal.

        对输入信号应用延迟

        Args:
            data: Input array.
            context: Optional context dictionary (unused).

        Returns:
            Delayed output array.
        """
        if self.delay_steps == 0:
            return data

        if self.buffer is None:
            if self.fill_value is None:
                # Use current data values to fill buffer
                self.buffer = deque([np.array(data, copy=True) for _ in range(self.delay_steps)], maxlen=self.delay_steps)
            else:
                # Use fill_value to fill buffer
                fill_arr = np.full_like(data, self.fill_value, dtype=data.dtype)
                self.buffer = deque([np.array(fill_arr, copy=True) for _ in range(self.delay_steps)], maxlen=self.delay_steps)

        output = np.array(self.buffer.popleft(), copy=True)
        self.buffer.append(np.array(data, copy=True))

        return output


@register_operator("low_pass")
class LowPassFilter(BaseOperator):
    """Simple exponential moving average (EMA) low-pass filter.

    简单指数移动平均（EMA）低通滤波器

    This operator implements a first-order low-pass filter using exponential
    moving average. Higher alpha values make the filter more responsive but
    less smooth.

    此算子使用指数移动平均实现一阶低通滤波器。较高的alpha值使滤波器更灵敏但
    平滑度较低。

    Formula: output = alpha * input + (1 - alpha) * previous_output
    公式：输出 = alpha * 输入 + (1 - alpha) * 上一输出

    Attributes:
        alpha: Smoothing factor in range (0, 1].
        state: Current filter state (stateful).
    """

    def __init__(self, alpha: float = 0.8,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the low-pass filter operator.

        初始化低通滤波器算子

        Args:
            alpha: Smoothing factor. Must be in (0, 1]. Higher values
                give more weight to new inputs. Defaults to 0.8.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.

        Raises:
            ValueError: If alpha is not in range (0, 1].
        """
        super().__init__(name=name, channels=channels, operator_type="low_pass", **kwargs)
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.state: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset the filter state.

        重置滤波器状态
        """
        self.state = None

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Apply low-pass filtering to input data.

        对输入数据应用低通滤波

        Args:
            data: Input array to filter.
            context: Optional context dictionary (unused).

        Returns:
            Filtered output array.
        """
        if self.state is None:
            self.state = np.array(data, copy=True)
        else:
            self.state = self.alpha * data + (1.0 - self.alpha) * self.state

        output = self.state

        return output


@register_operator("noisy_filter")
class NoisyFilter(BaseOperator):
    """Adapter for the NoisyFilter from filter module.

    滤波器模块NoisyFilter的适配器

    This operator wraps the NoisyFilter implementation from the filter
    module, providing access to advanced filtering capabilities through
    the operator interface.

    此算子封装了滤波器模块中的NoisyFilter实现，通过算子接口提供对高级
    滤波功能的访问。

    Attributes:
        _filter: Internal NoisyFilter instance.
    """

    def __init__(self, filter_name: str = "noisy_filter",
                 filter_kind: str = "lowpass",
                 filter_config: Optional[Dict] = None,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        """Initialize the noisy filter operator.

        初始化噪声滤波器算子

        Args:
            filter_name: Name for the internal filter. Defaults to "noisy_filter".
            filter_kind: Type of filter (e.g., "lowpass"). Defaults to "lowpass".
            filter_config: Configuration dictionary for the filter.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        config = {"filter_kind": filter_kind, "filter_config": filter_config or {}}
        super().__init__(name=name or filter_name, channels=channels, operator_type="noisy_filter", config=config, **kwargs)
        self._filter = NoisyFilterImpl(name or filter_name, filter_kind=filter_kind, config=filter_config)
        self._filter.initialize()

    def reset(self) -> None:
        """Reset the internal filter state.

        重置内部滤波器状态
        """
        self._filter.reset()

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Apply the noisy filter to input data.

        对输入数据应用噪声滤波器

        Args:
            data: Input array to filter.
            context: Optional context dictionary (unused).

        Returns:
            Filtered output array.
        """
        filtered = self._filter.update(data)
        output = np.asarray(filtered, dtype=np.float32)
        return output


@register_operator("integral")
class IntegralOperator(BaseOperator):
    """Integral operator using exponential moving average accumulation.

    使用指数移动平均累积的积分算子

    This operator accumulates the signal over time using EMA, similar to
    the integral term in PID control. Useful for observation processing
    in control systems.

    此算子使用EMA随时间累积信号，类似于PID控制中的积分项。
    适用于控制系统中的观测处理。

    Formula: output = decay * accumulated + (1 - decay) * input
    公式：输出 = decay * 累积值 + (1 - decay) * 输入

    Attributes:
        decay: EMA decay factor controlling accumulation rate.
        _accumulated: Current accumulated value (stateful).

    Example:
        Can be followed by reward operators in a pipeline::

            pipeline = OperatorPipeline([
                IntegralOperator(decay=0.9),
                SoftplusReward(good=0.0, bad=0.1)
            ])
    """

    def __init__(self,
                 decay: float = 0.9,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the integral operator.

        初始化积分算子

        Args:
            decay: EMA decay factor. Higher values give more weight to
                historical accumulated values. Defaults to 0.9.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="integral", **kwargs)
        self.decay = decay
        self._accumulated = None

    def reset(self) -> None:
        """Reset the accumulated state.

        重置累积状态
        """
        self._accumulated = None

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Compute EMA-based integral of input signal.

        计算输入信号的基于EMA的积分

        Args:
            data: Input array.
            context: Optional context dictionary (unused).

        Returns:
            Accumulated output array.
        """
        data = np.asarray(data)
        if self._accumulated is None:
            self._accumulated = data.copy()
        else:
            self._accumulated = self.decay * self._accumulated + (1 - self.decay) * data
        return self._accumulated.copy()


@register_operator("derivative")
class DerivativeOperator(BaseOperator):
    """Derivative operator for computing rate of change.

    用于计算变化率的微分算子

    This operator computes the discrete derivative (rate of change) of
    the input signal, similar to the derivative term in PID control.
    Optionally applies EMA smoothing to reduce noise.

    此算子计算输入信号的离散导数（变化率），类似于PID控制中的微分项。
    可选择应用EMA平滑以减少噪声。

    Formula: output = (current - previous) / dt
    公式：输出 = (当前 - 上一个) / dt

    Attributes:
        dt: Time step for derivative calculation.
        smooth_factor: Optional EMA smoothing factor (0 = no smoothing).
        _prev: Previous input value (stateful).
        _smoothed_derivative: Smoothed derivative value (stateful).

    Example:
        Can be followed by reward operators in a pipeline::

            pipeline = OperatorPipeline([
                DerivativeOperator(dt=0.1, smooth_factor=0.5),
                SoftplusReward(good=0.0, bad=0.1)
            ])
    """

    def __init__(self,
                 dt: float = 1.0,
                 smooth_factor: float = 0.0,
                 channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the derivative operator.

        初始化微分算子

        Args:
            dt: Time step for derivative calculation. Defaults to 1.0.
            smooth_factor: EMA smoothing factor for the derivative.
                0 means no smoothing. Defaults to 0.0.
            channels: Sequence of channel indices to process.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, operator_type="derivative", **kwargs)
        self.dt = dt
        self.smooth_factor = smooth_factor
        self._prev = None
        self._smoothed_derivative = None

    def reset(self) -> None:
        """Reset the derivative state.

        重置微分状态
        """
        self._prev = None
        self._smoothed_derivative = None

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Compute derivative of input signal.

        计算输入信号的导数

        Args:
            data: Input array.
            context: Optional context dictionary (unused).

        Returns:
            Derivative (optionally smoothed) output array.
        """
        data = np.asarray(data)

        if self._prev is None:
            self._prev = data.copy()
            self._smoothed_derivative = np.zeros_like(data)
            return self._smoothed_derivative.copy()

        derivative = (data - self._prev) / self.dt
        self._prev = data.copy()

        # Optional smoothing
        if self.smooth_factor > 0:
            if self._smoothed_derivative is None:
                self._smoothed_derivative = derivative.copy()
            else:
                self._smoothed_derivative = (
                    self.smooth_factor * self._smoothed_derivative +
                    (1 - self.smooth_factor) * derivative
                )
            return self._smoothed_derivative.copy()

        return derivative