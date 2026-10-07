#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: dingsiqi@enn.cn
#
"""Tuner module for FusionControl framework.

调参器模块 - FusionControl 框架的参数优化组件

This module provides hyperparameter tuning capabilities for various components
in the FusionControl framework, including controllers (PID, MPC), simulators,
and predictors. It leverages Ray Tune for distributed hyperparameter
optimization with support for multiple search algorithms and trial schedulers.

本模块为 FusionControl 框架中的各种组件提供超参数调优能力，包括控制器、预测器和仿真器。它利用 Ray Tune 进行分布式超参数优化，支持多种搜索算法和试验调度器。

Architecture:
    Similar to the Trainer module:
    - TunerBase: Abstract base class defining the interface
    - TunerRay: Concrete implementation using Ray Tune

    与 Trainer 模块类似：
    - TunerBase: 定义接口的抽象基类
    - TunerRay: 使用 Ray Tune 的具体实现

Key Features:
    - Flexible trainable functions: Define your own evaluation logic
    - Multiple search algorithms: Optuna, HyperOpt, Bayesian, Random
    - Trial schedulers: ASHA, HyperBand for early stopping
    - WandB integration for experiment tracking
    - Result persistence and analysis

    - 灵活的trainable函数：定义自己的评估逻辑
    - 多种搜索算法：Optuna、HyperOpt、贝叶斯、随机
    - 试验调度器：ASHA、HyperBand 用于早停
    - WandB集成用于实验追踪
    - 结果持久化和分析

Note:
    Objective functions and evaluation metrics are intentionally NOT included
    in this module. Users should define their own trainable functions based
    on their specific use case.

    目标函数和评估指标故意未包含在此模块中。用户应根据其具体用例定义自己的
    trainable函数。

Example:
    Basic PID tuning with TunerRay::

        from ray import tune
        from fusion_control.tuner import TunerRay

        # Define trainable function (creates objects internally)
        def make_trainable(model_path, dt, target):
            def trainable(config):
                # Create controller/simulator inside to avoid serialization
                controller = create_controller(kp=config['kp'], ...)
                simulator = create_simulator(model_path, dt)

                # Run evaluation and return metrics
                result = run_simulation(controller, simulator, target)
                return {'ise': result['ise'], 'overshoot': result['overshoot']}
            return trainable

        trainable = make_trainable(model_path, dt, target)

        # Create and run tuner
        tuner = TunerRay(
            name='pid_tuner',
            search_space={
                'kp': tune.loguniform(0.01, 100),
                'ki': tune.loguniform(0.001, 10),
                'kd': tune.loguniform(0.001, 10),
            },
            trainable=trainable,
            config={
                'num_samples': 50,
                'metric': 'ise',
                'mode': 'min',
                'search_algorithm': 'optuna',
                'wandb': {'project': 'pid_tuning'}
            }
        )

        result = tuner.tune()
        print(result.summary())
"""

from ._base import TunerBase
from .callbacks import WandbTuneCallback
from .datatypes import TuneResult
from .tuner_ray import TunerRay

__all__ = [
    # Base class
    "TunerBase",
    # Ray implementation
    "TunerRay",
    # Callbacks
    "WandbTuneCallback",
    # Data types
    "TuneResult",
]
