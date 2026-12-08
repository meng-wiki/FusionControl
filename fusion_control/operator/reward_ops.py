# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: shiguoyang@enn.cn, dingsiqi@enn.cn
#
"""Reward transformation operators for FusionControl framework.

奖励变换算子模块 - 将误差值转换为奖励分量

This module provides reward transformation operators using the unified operator
pattern. Each operator transforms error values (difference between observation
and target) into reward components for reinforcement learning applications.

本模块提供使用统一算子模式的奖励变换算子。每个算子将误差值（观测值与目标值
之间的差异）转换为用于强化学习应用的奖励分量。

The module includes:
    - BaseRewardOperator: Base class for all reward operators
    - Various reward functions: Softplus, Sigmoid, Squared, Absolute, etc.
    - Penalty operators: Variable penalty for smooth control
    - Combiner operators: Combine multiple rewards into a single value

模块包含：
    - BaseRewardOperator: 所有奖励算子的基类
    - 多种奖励函数: Softplus、Sigmoid、平方、绝对值等
    - 惩罚算子: 用于平滑控制的变量惩罚
    - 组合算子: 将多个奖励合并为单个值

Example:
    Using reward operators::

        from fusion_control.operator import SoftplusReward, ExponentialReward

        # Softplus reward for tracking error
        reward_op = SoftplusReward(good=0.0, bad=0.1, weight=1.0)
        reward = reward_op(observation, context={'target': target})

        # Exponential reward for Gaussian-like penalty
        exp_reward = ExponentialReward(beta=1.0)
        reward = exp_reward(error_value)
"""

from typing import Optional, Dict, Sequence, Union, List
import numpy as np
import math
from scipy import special

from .base_operators import BaseOperator, register_operator


def _clip(value: float, low: float, high: float) -> float:
    """Clip a value to [low, high], handling NaN.

    将值裁剪到[low, high]范围，处理NaN情况

    Args:
        value: The value to clip.
        low: Lower bound.
        high: Upper bound.

    Returns:
        Clipped value, or original value if NaN.
    """
    if math.isnan(value):
        return value
    return max(low, min(high, value))

def _scale(v: float, a: float, b: float, c: float, d: float) -> float:
    """Scale value v from range [a, b] to range [c, d].

    将值v从范围[a, b]缩放到范围[c, d]

    Args:
        v: The value to scale.
        a: Source range lower bound.
        b: Source range upper bound.
        c: Target range lower bound.
        d: Target range upper bound.

    Returns:
        Scaled value in the target range.
    """
    v01 = (v - a) / (b - a + 1e-10)
    return c - v01 * (c - d)

def _logistic(v: float) -> float:
    """Standard logistic (sigmoid) function.

    标准逻辑（sigmoid）函数

    Args:
        v: Input value.

    Returns:
        Logistic function output in range (0, 1).
    """
    v = _clip(v, -50, 50)
    return 1 / (1 + math.exp(-v))

# ============================================================================
# Base Reward Operator
# ============================================================================
class BaseRewardOperator(BaseOperator):
    """Base class for reward transformation operators with trajectory support.

    支持轨迹的奖励变换算子基类

    This class transforms error values (observation - target) into reward
    components. The context dictionary should contain a 'target' key for
    computing the error. Supports both 1D (d,) and 2D trajectory (N, d) data.

    本类将误差值（观测值 - 目标值）转换为奖励分量。上下文字典应包含
    用于计算误差的'target'键。支持1D (d,) 和 2D轨迹 (N, d) 数据。

    Attributes:
        weight: Multiplier applied to the final reward value.
        channels: Sequence of channel indices to process.

    Example:
        Creating a custom reward operator::

            class MyReward(BaseRewardOperator):
                def transform_error(self, error: float) -> float:
                    return 1.0 / (1.0 + error)

            reward_op = MyReward(weight=2.0)
            
            # 1D data
            reward = reward_op(obs, context={'target': target})
            
            # 2D trajectory data
            obs_traj = np.array([[1.0, 2.0], [3.0, 4.0]])  # (N, d)
            target_traj = np.array([[0.0, 0.0], [0.0, 0.0]])  # (N, d)
            reward = reward_op(obs_traj, context={'target': target_traj})
    """

    def __init__(self,
                 name: Optional[str] = None,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 **kwargs):
        """Initialize the base reward operator.

        初始化奖励算子基类

        Args:
            name: Unique identifier for the operator instance.
            channels: Sequence of channel indices to process.
            weight: Multiplier applied to the final reward. Defaults to 1.0.
            **kwargs: Additional keyword arguments passed to BaseOperator.
        """
        super().__init__(name=name, channels=channels, **kwargs)
        self.weight = weight
    
    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Transform error values to reward, preserving data shape.

        将误差值转换为奖励，保持数据形状

        Supports both 1D (d,) and 2D trajectory (N, d) data. The output
        shape always matches the input shape.

        支持1D (d,) 和 2D轨迹 (N, d) 数据。输出形状始终与输入形状匹配。

        Args:
            data: Error array (observation - target) or observation if
                target is provided in context. Can be 1D (d,) or 2D (N, d).
            context: Optional dictionary with 'target' key containing
                the target values for error computation.

        Returns:
            Weighted reward array with the same shape as input.
        """
        if context and 'target' in context and context['target'] is not None:
            target = np.asarray(context['target'])
            # Handle channel extraction for target
            if self.channels is not None:
                if target.ndim == 1 and len(target) > max(self.channels):
                    target = target[list(self.channels)]
                elif target.ndim > 1 and target.shape[-1] > max(self.channels):
                    target = target[..., list(self.channels)]
            error = np.abs(data - target)
        else:
            error = np.abs(data)
        
        # Use vectorized transform for efficiency and shape preservation
        rewards = self._transform_error_vectorized(error)
        return self.weight * rewards
    
    def _transform_error_vectorized(self, error: np.ndarray) -> np.ndarray:
        """Transform error array to rewards, preserving shape.
        
        向量化误差转换，保持形状
        
        This method applies transform_error element-wise while preserving
        the original array shape (1D or 2D).
        
        Args:
            error: Error array of any shape.
            
        Returns:
            Reward array with same shape as error.
        """
        # Store original shape
        original_shape = error.shape
        # Flatten, transform, reshape
        flat_error = error.ravel()
        flat_rewards = np.array([self.transform_error(e) for e in flat_error])
        return flat_rewards.reshape(original_shape)
    
    def transform_error(self, error: float) -> float:
        """Transform a single error value to reward.

        将单个误差值转换为奖励

        Override this method in subclasses to implement specific
        reward transformation logic.

        在子类中重写此方法以实现特定的奖励转换逻辑。

        Args:
            error: The absolute error value to transform.

        Returns:
            The reward value corresponding to the error.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError


# ============================================================================
# Reward Transform Operators
# ============================================================================
@register_operator("reward_softplus")
class SoftplusReward(BaseRewardOperator):
    """Softplus-based reward transformation.

    基于Softplus的奖励变换

    This reward function is good for unbounded positive errors (e.g., Ip tracking).
    It provides a smooth transition from good to bad error values.

    此奖励函数适用于无界正误差（如Ip跟踪）。它提供从好到坏误差值的平滑过渡。

    Attributes:
        good: Error value considered "good" (maps to high reward).
        bad: Error value considered "bad" (maps to low reward).
        low: Internal parameter for scaling.

    Output range: [0, 1]
    输出范围：[0, 1]
    """

    def __init__(self,
                 good: float = 0.0,
                 bad: float = 0.1,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the softplus reward operator.

        初始化Softplus奖励算子

        Args:
            good: Error threshold for "good" performance. Defaults to 0.0.
            bad: Error threshold for "bad" performance. Defaults to 0.1.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.good = good
        self.bad = bad
        self.low = -np.log(19)
    
    def transform_error(self, error: float) -> float:
        """Transform error using softplus function.

        使用Softplus函数转换误差

        Args:
            error: The absolute error value.

        Returns:
            Reward value in range [0, 1].
        """
        scaled = _scale(error, self.bad, self.good, self.low, 0)
        return _clip(2 * _logistic(scaled), 0, 1)


@register_operator("reward_sigmoid")
class SigmoidReward(BaseRewardOperator):
    """Sigmoid-based reward transformation.

    基于Sigmoid的奖励变换

    This reward function is good for bounded errors (e.g., position tracking).
    It provides an S-shaped transition between good and bad error values.

    此奖励函数适用于有界误差（如位置跟踪）。它在好和坏误差值之间提供S形过渡。

    Attributes:
        good: Error value considered "good" (maps to high reward).
        bad: Error value considered "bad" (maps to low reward).
        high: Internal upper bound for scaling.
        low: Internal lower bound for scaling.

    Output range: [0, 1]
    输出范围：[0, 1]
    """

    def __init__(self,
                 good: float = 0.0,
                 bad: float = 0.1,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the sigmoid reward operator.

        初始化Sigmoid奖励算子

        Args:
            good: Error threshold for "good" performance. Defaults to 0.0.
            bad: Error threshold for "bad" performance. Defaults to 0.1.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.good = good
        self.bad = bad
        self.high = np.log(19)
        self.low = -self.high
    
    def transform_error(self, error: float) -> float:
        """Transform error using sigmoid function.

        使用Sigmoid函数转换误差

        Args:
            error: The absolute error value.

        Returns:
            Reward value in range [0, 1].
        """
        scaled = _scale(error, self.bad, self.good, self.low, self.high)
        return _logistic(scaled)


@register_operator("reward_squared")
class SquaredErrorReward(BaseRewardOperator):
    """Squared error penalty (negative reward).

    平方误差惩罚（负奖励）

    This reward function penalizes errors quadratically, making it more
    sensitive to large errors than small ones.

    此奖励函数以二次方惩罚误差，使其对大误差比小误差更敏感。

    Formula: output = -scale * error^2
    公式：输出 = -scale * error^2

    Attributes:
        scale_factor: Multiplier for the squared error penalty.
    """

    def __init__(self,
                 scale: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the squared error reward operator.

        初始化平方误差奖励算子

        Args:
            scale: Scale factor for the squared error. Defaults to 1.0.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.scale_factor = scale
    
    def transform_error(self, error: float) -> float:
        """Transform error using squared penalty.

        使用平方惩罚转换误差

        Args:
            error: The absolute error value.

        Returns:
            Negative reward proportional to error squared.
        """
        return -self.scale_factor * (error ** 2)


@register_operator("reward_absolute")
class AbsoluteErrorReward(BaseRewardOperator):
    """Absolute error penalty (negative reward).

    绝对误差惩罚（负奖励）

    This reward function penalizes errors linearly based on their
    absolute value.

    此奖励函数根据误差的绝对值线性惩罚误差。

    Formula: math:`output = -scale * |error|`
    公式：math:`输出 = -scale * |error|`

    Attributes:
        scale_factor: Multiplier for the absolute error penalty.
    """

    def __init__(self,
                 scale: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the absolute error reward operator.

        初始化绝对误差奖励算子

        Args:
            scale: Scale factor for the absolute error. Defaults to 1.0.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.scale_factor = scale
    
    def transform_error(self, error: float) -> float:
        """Transform error using absolute penalty.

        使用绝对值惩罚转换误差

        Args:
            error: The absolute error value.

        Returns:
            Negative reward proportional to absolute error.
        """
        return -self.scale_factor * error


@register_operator("reward_exponential")
class ExponentialReward(BaseRewardOperator):
    """Exponential reward transformation (Gaussian-like).

    指数奖励变换（类高斯）

    This reward function provides a Gaussian-like bell curve centered at
    zero error. It decays exponentially as error increases.

    此奖励函数提供以零误差为中心的类高斯钟形曲线。随着误差增加，奖励呈指数衰减。

    Formula: output = exp(-beta * error^2)
    公式：输出 = exp(-beta * error^2)

    Attributes:
        beta: Decay rate parameter. Higher values make the curve narrower.

    Output range: [0, 1]
    输出范围：[0, 1]
    """

    def __init__(self,
                 beta: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the exponential reward operator.

        初始化指数奖励算子

        Args:
            beta: Decay rate for the exponential. Higher values make the
                reward drop faster with error. Defaults to 1.0.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.beta = beta

    def transform_error(self, error: float) -> float:
        """Transform error using exponential decay.

        使用指数衰减转换误差

        Args:
            error: The absolute error value.

        Returns:
            Reward value in range [0, 1], highest at zero error.
        """
        return math.exp(-self.beta * (error ** 2))


@register_operator("reward_huber")
class HuberReward(BaseRewardOperator):
    """Huber loss transformation (smooth L1).

    Huber损失变换（平滑L1）

    This reward function combines the best of squared and absolute error.
    It is quadratic for small errors and linear for large errors, making
    it less sensitive to outliers than pure squared error.

    此奖励函数结合了平方误差和绝对误差的优点。对于小误差是二次的，对于大误差
    是线性的，使其比纯平方误差对异常值更不敏感。

    Attributes:
        delta: Threshold where the function transitions from quadratic
            to linear behavior.
    """

    def __init__(self,
                 delta: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the Huber reward operator.

        初始化Huber奖励算子

        Args:
            delta: Threshold for quadratic-to-linear transition.
                Defaults to 1.0.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.delta = delta

    def transform_error(self, error: float) -> float:
        """Transform error using Huber loss.

        使用Huber损失转换误差

        Args:
            error: The absolute error value.

        Returns:
            Negative reward: quadratic for error < delta, linear otherwise.
        """
        if error < self.delta:
            return -0.5 * (error ** 2)
        else:
            return -self.delta * (error - 0.5 * self.delta)


@register_operator("reward_linear")
class LinearReward(BaseRewardOperator):
    """Linear reward transformation.

    线性奖励变换

    This reward function decreases linearly from 1 (at zero error) to 0
    (at threshold error). Values outside [0, 1] are clamped.

    此奖励函数从1（零误差时）线性减少到0（阈值误差时）。超出[0, 1]范围的值会被裁剪。

    Formula: output = 1 - error / threshold (clamped to [0, 1])
    公式：输出 = 1 - error / threshold（裁剪到[0, 1]）

    Attributes:
        threshold: Error value at which reward becomes zero.

    Output range: [0, 1]
    输出范围：[0, 1]
    """

    def __init__(self,
                 threshold: float = 1.0,
                 channels: Optional[Sequence[int]] = None,
                 weight: float = 1.0,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the linear reward operator.

        初始化线性奖励算子

        Args:
            threshold: Error value where reward reaches zero.
                Defaults to 1.0.
            channels: Sequence of channel indices to process.
            weight: Multiplier for the final reward. Defaults to 1.0.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, weight=weight, **kwargs)
        self.threshold = threshold

    def transform_error(self, error: float) -> float:
        """Transform error using linear interpolation.

        使用线性插值转换误差

        Args:
            error: The absolute error value.

        Returns:
            Reward value in range [0, 1], decreasing linearly with error.
        """
        return max(0.0, min(1.0, 1.0 - error / self.threshold))


# ============================================================================
# Action Penalty Operator
# ============================================================================
@register_operator("variable_penalty")
class VariablePenalty(BaseOperator):
    """Variable penalty operator for smooth control.

    变量惩罚算子 - 用于平滑控制

    This operator penalizes large variable values to encourage smooth control
    actions. It only applies penalty to values that exceed a specified threshold.

    此算子惩罚较大的变量值以鼓励平滑的控制动作。它只对超过指定阈值的值应用惩罚。

    Formula: :math:`output = -weight * norm(max(0, |data| - threshold))`
    公式： :math:`输出 = -weight * norm(max(0, |data| - threshold))`

    Attributes:
        weight: Penalty weight (scalar or per-channel array).
        threshold: Threshold below which no penalty is applied.
        norm_order: Order of the norm used for penalty calculation.
    """

    def __init__(self,
                 weight: Union[float, np.ndarray] = 0.01,
                 threshold: Union[float, np.ndarray] = 0.0,
                 channels: Optional[Sequence[int]] = None,
                 norm_order: int = 2,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the variable penalty operator.

        初始化变量惩罚算子

        Args:
            weight: Penalty weight. Can be a scalar or array matching
                data dimensions. Defaults to 0.01.
            threshold: Threshold below which no penalty is applied.
                Can be scalar or array. Defaults to 0.0.
            channels: Sequence of channel indices to process.
            norm_order: Order of the norm (e.g., 1 for L1, 2 for L2).
                Defaults to 2.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(name=name, channels=channels, **kwargs)
        self.weight = weight
        self.threshold = threshold
        self.norm_order = norm_order

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Compute variable penalty for values exceeding threshold.

        计算超过阈值的值的变量惩罚

        Args:
            data: Input data array.
            context: Optional context dictionary (unused).

        Returns:
            Negative penalty value (scalar).

        Raises:
            ValueError: If weight array length doesn't match data length.
            ValueError: If weight type is not supported.
        """
        excess = np.maximum(0, np.abs(data) - self.threshold)
        if np.all(excess == 0):
            return 0.0
        if isinstance(self.weight, np.ndarray):
            if len(self.weight) != len(data):
                raise ValueError(f"Weight and data must have the same length: {len(self.weight)} != {len(data)}")
            penalty = -np.linalg.norm(excess * self.weight, ord=self.norm_order)
        elif isinstance(self.weight, float):
            penalty = -self.weight * np.linalg.norm(excess, ord=self.norm_order)
        else:
            raise ValueError(f"Unsupported weight type: {type(self.weight)}")
        return penalty


# ============================================================================
# Base Combiner Operator
# ============================================================================
class BaseCombinerOperator(BaseOperator):
    """Base class for reward combiner operators.

    奖励组合算子基类

    This class combines multiple reward values into a single scalar value.
    It handles NaN filtering and weight normalization automatically.

    本类将多个奖励值合并为单个标量值。它自动处理NaN过滤和权重归一化。

    Attributes:
        weights: Optional list of weights for each reward component.

    Example:
        Creating a custom combiner::

            class MeanCombiner(BaseCombinerOperator):
                def combine(self, values, weights):
                    return sum(v * w for v, w in zip(values, weights)) / sum(weights)
    """

    def __init__(self,
                 weights: Optional[List[float]] = None,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the base combiner operator.

        初始化组合算子基类

        Args:
            weights: Optional list of weights for each reward component.
                If None, equal weights are used.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        # combiner 不使用 channels，它处理整个数组
        super().__init__(name=name, channels=None, **kwargs)
        self.weights = weights
    
    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        """Combine reward array into a single scalar.

        将奖励数组合并为单个标量

        Args:
            data: Array of reward values to combine.
            context: Optional context dictionary (unused).

        Returns:
            Single-element array containing the combined reward.
        """
        values = list(data.flatten())
        weights = self.weights if self.weights else [1.0] * len(values)
        
        # 过滤 NaN 和权重为 0 的值
        clean = [(v, w) for v, w in zip(values, weights) 
                 if not np.isnan(v) and w > 0]
        if not clean:
            return np.array([0.0])
        
        values, weights = zip(*clean)
        result = self.combine(list(values), list(weights))
        return np.array([result])
    
    def combine(self, values: List[float], weights: List[float]) -> float:
        """Combine values with weights into a single scalar.

        将值与权重合并为单个标量

        Override this method in subclasses to implement specific
        combination logic.

        在子类中重写此方法以实现特定的组合逻辑。

        Args:
            values: List of reward values (NaN-filtered).
            weights: List of corresponding weights (zero-filtered).

        Returns:
            Combined scalar reward value.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError

@register_operator("combiner_smooth_max")
class SmoothMaxCombiner(BaseCombinerOperator):
    """Smooth maximum combiner (DeepMind style).

    平滑最大值组合器（DeepMind风格）

    This combiner interpolates between min, mean, and max operations
    using a temperature parameter alpha.

    此组合器使用温度参数alpha在最小值、平均值和最大值操作之间进行插值。

    Alpha controls the combination behavior:
    
    alpha控制合并行为：

        - alpha → +∞: Returns max / 返回最大值
        - alpha = 0: Returns weighted mean / 返回加权平均
        - alpha → -∞: Returns min / 返回最小值

    Recommended usage:

    推荐用法：
    
        - alpha >= 0: For raw errors (before nonlinear transform)
                     用于原始误差（非线性变换前）
        - alpha <= 0: For [0,1] rewards (after nonlinear transform)
                     用于[0,1]范围的奖励（非线性变换后）

    Attributes:
        alpha: Temperature parameter controlling the combination behavior.
    """

    def __init__(self,
                 alpha: float = 0.0,
                 weights: Optional[List[float]] = None,
                 name: Optional[str] = None,
                 **kwargs):
        """Initialize the smooth max combiner.

        初始化平滑最大值组合器

        Args:
            alpha: Temperature parameter. 0 gives weighted mean,
                positive values bias toward max, negative toward min.
                Defaults to 0.0.
            weights: Optional list of weights for each component.
            name: Unique identifier for the operator instance.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(weights=weights, name=name, **kwargs)
        self.alpha = alpha

    def combine(self, values: List[float], weights: List[float]) -> float:
        """Combine values using smooth max operation.

        使用平滑最大值操作合并值

        Args:
            values: List of reward values to combine.
            weights: List of corresponding weights.

        Returns:
            Combined scalar value interpolated between min/mean/max.
        """
        if math.isinf(self.alpha):
            return max(values) if self.alpha > 0 else min(values)
        
        if self.alpha == 0:
            # 直接返回加权平均
            return sum(v * w for v, w in zip(values, weights)) / sum(weights)
        
        # 数值稳定的 smooth max 计算
        log_soft_weights = np.array([
            np.log(w) + v * self.alpha
            for w, v in zip(weights, values)
        ])
        log_soft_weights -= special.logsumexp(log_soft_weights)
        soft_weights = np.exp(log_soft_weights)
        
        return sum(v * w for v, w in zip(values, soft_weights))
