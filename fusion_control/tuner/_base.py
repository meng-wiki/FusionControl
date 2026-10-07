#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: dingsiqi@enn.cn
#
"""Base tuner class for FusionControl framework.

调参器基类模块 - 所有调参器的抽象接口

This module defines the abstract base class for all tuners in the FusionControl
framework. It provides a standardized interface for hyperparameter optimization,
managing tuning sessions, and handling result persistence.

本模块定义了FusionControl框架中所有调参器的抽象基类。它提供了超参数优化、
管理调参会话和处理结果持久化的标准化接口。

Architecture:
    - TunerBase: Abstract base class defining the interface
    - TunerRay: Concrete implementation using Ray Tune

Example:
    Creating a custom tuner by inheriting from TunerBase::

        from fusion_control.tuner import TunerBase

        class MyCustomTuner(TunerBase):
            def tune(self, **kwargs):
                # Tuning logic
                return TuneResult(...)
"""

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime
from typing import Any

from ..core import ComponentBase, ComponentStatus, ComponentType
from .datatypes import TuneResult


class TunerBase(ComponentBase, ABC):
    """Abstract base class for all tuners in FusionControl framework.

    调参器基类 - 所有调参器的根基类

    This class provides the foundational interface for hyperparameter optimization.
    It handles common functionality such as directory management, result persistence,
    and tuning session management.

    本类提供了超参数优化的基础接口。它处理目录管理、结果持久化和调参会话管理等通用功能。

    Attributes:
        name: The unique identifier for the tuner instance.
        search_space: Parameter search space definition.
        trainable: The trainable function for optimization.
        config: Configuration dictionary for the tuner.
        save_dir: Directory path for saving tuning artifacts.
        best_config: Best parameter configuration found.
        best_metrics: Metrics for the best configuration.
        result: TuneResult object containing all results.

    Example:
        Using TunerBase in a tuning pipeline::

            tuner = MyTuner(
                name='pid_tuner',
                search_space={'kp': tune.uniform(0.1, 10)},
                trainable=evaluate_fn,
                config={
                    'num_samples': 50,
                    'metric': 'ise',
                    'mode': 'min'
                }
            )

            result = tuner.tune()
            print(result.summary())
    """

    def __init__(
        self,
        name: str,
        search_space: dict[str, Any],
        trainable: Callable[[dict[str, Any]], dict[str, float]],
        config: dict[str, Any] = None,
    ):
        """Initialize the tuner base.

        Args:
            name: A unique identifier for the tuner instance.
            search_space: Parameter search space definition using Ray Tune syntax.
                Example: {'kp': tune.uniform(0.1, 10)}
            trainable: The trainable function with signature:
                (config: Dict[str, Any]) -> Dict[str, float]
                Should return a dictionary of metric names to values.
            config: Configuration dictionary for the tuner. Supports:
                - 'save_dir': Base directory for saving artifacts. Default: './tune_results'
                - 'num_samples': Number of trials to run. Default: 50
                - 'metric': Primary metric to optimize. Default: 'loss'
                - 'mode': Optimization direction ('min' or 'max'). Default: 'min'
                - Additional tuner-specific options.
        """
        super().__init__(name, ComponentType.TUNER, config or {})

        self.search_space = search_space
        self.trainable = trainable

        # Parse basic configuration
        self.num_samples = self.config.get("num_samples", 50)
        self.metric = self.config.get("metric", "loss")
        self.mode = self.config.get("mode", "min")
        self.verbose = self.config.get("verbose", 1)

        # Timestamped save directory
        base_dir = self.config.get("save_dir", "./tune_results")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        self.save_dir = os.path.join(base_dir, f"{name}_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)

        # State
        self._best_config: dict[str, Any] = {}
        self._best_metrics: dict[str, float] = {}
        self._result: TuneResult | None = None
        self.is_tuning = False
        self.total_trials = 0

        self.logger.info(f"TunerBase '{name}' initialized, save_dir: {self.save_dir}")

    @property
    def best_config(self) -> dict[str, Any]:
        """Get the best parameter configuration found."""
        return self._best_config.copy()

    @property
    def best_metrics(self) -> dict[str, float]:
        """Get the metrics for the best configuration."""
        return self._best_metrics.copy()

    @property
    def result(self) -> TuneResult | None:
        """Get the TuneResult object."""
        return self._result

    def initialize(self) -> bool:
        """Initialize the tuner.

        初始化调参器

        Returns:
            bool: True if initialization is successful.
        """
        self.status = ComponentStatus.READY
        return True

    @abstractmethod
    def tune(self, **kwargs) -> TuneResult:
        """Execute the tuning process.

        执行调参过程

        Args:
            **kwargs: Additional tuning parameters.

        Returns:
            TuneResult containing best configuration and metrics.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError

    def __call__(self, **kwargs) -> TuneResult:
        """Execute tuning process (callable interface).

        执行调参过程（可调用接口）
        """
        return self.tune(**kwargs)

    def apply_best_config(self, target: Any, updater: Callable = None) -> None:
        """Apply the best configuration to a target object.

        将最佳配置应用到目标对象

        Args:
            target: The target object to update.
            updater: Optional function to apply config. If None, tries target.update_params.

        Raises:
            RuntimeError: If no best configuration found.
        """
        if not self._best_config:
            raise RuntimeError("No best config found. Run tune() first.")

        if updater:
            updater(target, self._best_config)
        elif hasattr(target, "update_params"):
            target.update_params(self._best_config)
        else:
            self.logger.warning("Target has no 'update_params' method and no updater provided.")

        if hasattr(target, "reset"):
            target.reset()

    def save_results(self, filepath: str = None) -> bool:
        """Save tuning results to disk.

        保存调参结果

        Args:
            filepath: Path to save results. If None, uses default save_dir.

        Returns:
            bool: True if save is successful.
        """
        if self._result is None:
            self.logger.warning("No results to save.")
            return False
        target = filepath or os.path.join(self.save_dir, "results.json")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write(self._result.to_json())
        self.logger.info(f"Results saved to: {target}")
        return True

    def load_results(self, filepath: str) -> bool:
        """Load tuning results from disk.

        加载调参结果

        Args:
            filepath: Path to the saved results.

        Returns:
            bool: True if load is successful.
        """
        try:
            import json

            with open(filepath) as f:
                data = json.load(f)
            self._best_config = data.get("best_config", {})
            self._best_metrics = data.get("best_metrics", {})
            return True
        except Exception as e:
            self.logger.error(f"Failed to load: {e}")
            return False

    def reset(self) -> None:
        """Reset tuner state."""
        self._best_config, self._best_metrics, self._result = {}, {}, None
        self.is_tuning, self.total_trials = False, 0
        self.status = ComponentStatus.READY

    def get_status(self) -> dict[str, Any]:
        """Get tuner status."""
        return {
            "is_tuning": self.is_tuning,
            "total_trials": self.total_trials,
            "num_samples": self.num_samples,
            "metric": self.metric,
            "mode": self.mode,
            "has_results": bool(self._best_config),
            "best_metric_value": self._best_metrics.get(self.metric) if isinstance(self.metric, str) else None,
        }

    def stop(self) -> None:
        """Stop the tuner and clean up resources.

        停止调参器并清理资源
        """
        self.is_tuning = False
