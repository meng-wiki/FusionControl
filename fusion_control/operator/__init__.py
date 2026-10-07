# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Operator module for FusionControl framework.

算子模块 - FusionControl框架的数据处理算子

This module provides a collection of operators for signal processing, data
transformation, and reward computation in the FusionControl framework. Operators
follow a unified pattern inspired by torchvision-style transforms.

本模块提供了FusionControl框架中用于信号处理、数据变换和奖励计算的算子集合。
算子遵循类似torchvision变换的统一模式。

The module includes:
    - Base operators: Core operator classes and pipeline infrastructure
    - Signal operators: Noise injection, filtering, rate limiting, etc.
    - Simple operators: Data extraction, scaling, normalization
    - Reward operators: Error-to-reward transformation functions

模块包含：
    - 基础算子：核心算子类和管道基础设施
    - 信号算子：噪声注入、滤波、速率限制等
    - 简单算子：数据提取、缩放、归一化
    - 奖励算子：误差到奖励的转换函数

Example:
    Building an operator pipeline::

        from fusion_control.operator import (
            OperatorPipeline, GaussianNoise, ClampOperator
        )

        pipeline = OperatorPipeline([
            GaussianNoise(mean=0.0, std=0.01),
            ClampOperator(min_value=-1.0, max_value=1.0)
        ])
        output = pipeline(input_data)

    Using reward operators::

        from fusion_control.operator import SoftplusReward

        reward_op = SoftplusReward(good=0.0, bad=0.1)
        reward = reward_op(error_value, context={'target': target_value})
"""

from ._base import OperatorBase
from .base_operators import (
    BaseOperator,
    OperatorPipeline,
    build_operator,
    build_operator_pipeline,
    register_operator,
)


from .signal_ops import (
    GaussianNoise,
    UniformNoise,
    ClampOperator,
    RateLimiter,
    DelaySignal,
    LowPassFilter,
    NoisyFilter,
    IntegralOperator,
    DerivativeOperator,
)

from .simple_ops import (
    Extract2numpyOperator,
    ErrorPenaltyOperator,
    RescaleOperator,
    ScaleOperator,
    MeanStdOperator,
)

from .reward_ops import (
    BaseRewardOperator,
    SoftplusReward,
    SigmoidReward,
    SquaredErrorReward,
    AbsoluteErrorReward,
    ExponentialReward,
    HuberReward,
    LinearReward,
    VariablePenalty,
)

__all__ = [
    "OperatorBase",
    "BaseOperator",
    "OperatorPipeline",
    "register_operator",
    "build_operator",
    "build_operator_pipeline",
    # Simple operators
    "Extract2numpyOperator",
    "ErrorPenaltyOperator",
    "ScaleOperator",
    # Signal operators
    "GaussianNoise",
    "UniformNoise",
    "ClampOperator",
    "RateLimiter",
    "DelaySignal",
    "LowPassFilter",
    "NoisyFilter",
    "RescaleOperator",
    "ScaleOperator",
    "MeanStdOperator",
    "IntegralOperator",
    "DerivativeOperator",
    # Reward operators
    "BaseRewardOperator",
    "SoftplusReward",
    "SigmoidReward",
    "SquaredErrorReward",
    "AbsoluteErrorReward",
    "ExponentialReward",
    "HuberReward",
    "LinearReward",
    "VariablePenalty",
]
