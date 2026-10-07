# -*- coding: utf-8 -*-
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/19
# @maintainer: zhangyapenge@enn.cn
#
"""
Optimizer Module
================

优化器模块

Encapsulates optimization logic (primarily Optuna) for controller tuning.
封装控制器调参的优化逻辑（主要基于 Optuna）。

This module provides:
- An abstract optimizer base class.
- An Optuna-based implementation for parameter search.
- A factory helper to construct optimizers by name or type.

Example:
    Create and run an optimizer::

        import numpy as np

        def objective_fn(metrics):
            return metrics.get("iae", 0.0)

        param_space = {
            "kp": ("float", 0.1, 2.0),
            "ki": ("float", 0.0, 1.0),
            "kd": ("float", 0.0, 0.5),
        }
        config = {
            "objective_fn": objective_fn,
            "param_space": param_space,
            "n_trials": 10,
        }
        #TODO: Build a UnitSystem instance
        system = ...  
        optimizer = get_optimizer("optuna", system, config)
        best_params = optimizer.optimize()
"""

from typing import Any, Dict, Callable, Tuple, Optional, Type, Union
import optuna
from ..utils.logger import init_logger
from ..core.datatypes import TaskConfig
from ..system.base_system import UnitSystem

logger = init_logger("Optimizer")

class Optimizer(object):
    """Base class for optimization strategies.

    优化策略基类。
    
    Attributes:
        system (UnitSystem): Control system instance.
        config (Dict[str, Any]): Optimizer configuration.
    """
    def __init__(self, system: UnitSystem, config: Dict[str, Any]):
        """Initialize the optimizer.

        初始化优化器。

        Args:
            system (UnitSystem): Control system instance.
            config (Dict[str, Any]): Optimizer configuration.

        Returns:
            None: This function does not return a value.
        """
        self.system = system
        self.config = config

    def optimize(self) -> Dict[str, Any]:
        """Run optimization and return the best parameters.

        执行优化并返回最佳参数。

        Returns:
            Dict[str, Any]: Best parameter dictionary.
        """
        raise NotImplementedError

class OptunaOptimizer(Optimizer):
    """Optuna-based parameter tuning.

    基于 Optuna 的参数调优器。
    
    Attributes:
        system (UnitSystem): Control system instance.
        config (Dict[str, Any]): Optimizer configuration.
    """
    def optimize(self) -> Dict[str, Any]:
        """Run Optuna search and return the best parameters.

        运行 Optuna 参数搜索并返回最佳参数。

        Returns:
            Dict[str, Any]: Best parameter dictionary.
        """
        # Extract configuration
        objective_fn = self.config.get('objective_fn')
        param_space = self.config.get('param_space')
        n_trials = self.config.get('n_trials', 50)
        task_config = self.config.get('task_config')
        
        if not objective_fn or not param_space:
            raise ValueError("OptunaOptimizer requires 'objective_fn' and 'param_space' in config.")

        logger.info(f"Starting Optuna optimization ({n_trials} trials)...")

        def _objective(trial):
            # 1. Suggest Parameters
            params = {}
            for name, spec in param_space.items():
                ptype = spec[0]
                if ptype == 'float':
                    params[name] = trial.suggest_float(name, spec[1], spec[2])
                elif ptype == 'int':
                    params[name] = trial.suggest_int(name, spec[1], spec[2])
                elif ptype == 'categorical':
                    params[name] = trial.suggest_categorical(name, spec[1])
            
            # 2. Apply Parameters
            if hasattr(self.system.controller, 'update_params'):
                self.system.controller.update_params(params)
            else:
                self.system.controller.config.update(params)
                if hasattr(self.system.controller, 'reset'):
                    self.system.controller.reset()

            # 3. Run Closed-Loop
            try:
                result = self.system.run_closed_loop(
                    max_steps=task_config.max_steps if task_config else 1000,
                    target_obs=task_config.target_obs if task_config else None,
                    plot=False
                )
                return objective_fn(result.metrics or {})
            except Exception as e:
                logger.warning(f"Trial failed: {e}")
                return float('inf')

        study = optuna.create_study(direction="minimize")
        study.optimize(_objective, n_trials=n_trials)
        
        logger.success(f"Optimization Complete. Best Params: {study.best_params}")
        return study.best_params

def get_optimizer(
    optimizer_cls: Union[str, Type], 
    system: UnitSystem, 
    config: Dict[str, Any]
) -> Optimizer:
    """Create an optimizer instance.

    创建优化器实例。

    Args:
        optimizer_cls (Union[str, Type]): Optimizer type or class.
        system (UnitSystem): Control system instance.
        config (Dict[str, Any]): Optimizer configuration.

    Returns:
        Optimizer: Optimizer instance.
    """
    if isinstance(optimizer_cls, str):
        if optimizer_cls.lower() == 'optuna':
            return OptunaOptimizer(system, config)
        else:
            raise ValueError(f"Unknown optimizer backend: {optimizer_cls}")
    elif isinstance(optimizer_cls, type):
        return optimizer_cls(system=system, config=config)
    else:
        # Assume it is an instance
        return optimizer_cls
