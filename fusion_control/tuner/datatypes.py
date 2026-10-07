#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: dingsiqi@enn.cn
#
"""Data types and structures for Tuner module.

调参器数据类型模块 - Tuner 模块的核心数据结构

This module defines the data structures used by the Tuner module, including
tuning configuration, tuning results, and search space parameter definitions.

本模块定义了 Tuner 模块使用的数据结构，包括调参配置、调参结果和搜索空间参数定义。

Example:
    Creating and using tuning data structures::

        from fusion_control.tuner.datatypes import TuneConfig, TuneResult

        # Create tuning configuration
        config = TuneConfig(
            num_samples=100,
            metric='ise',
            mode='min'
        )

        # Access tuning results
        result = TuneResult(
            best_config={'kp': 1.0, 'ki': 0.1, 'kd': 0.01},
            best_metrics={'ise': 0.05, 'settling_time': 1.2}
        )
"""

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TuneResult:
    """Data structure for storing parameter tuning results.

    调参结果数据结构 - 存储参数调优的完整结果

    This dataclass stores the complete results of a parameter tuning session,
    including the best configuration found, performance metrics, and metadata.

    本数据类存储参数调优会话的完整结果，包括找到的最优配置、性能指标和元数据。

    Attributes:
        best_config: The best parameter configuration found.
        best_metrics: Performance metrics for the best configuration.
        tuner_name: Name of the tuner that produced this result.
        target_name: Name of the tuning target (e.g., controller name).
        num_trials: Total number of trials executed.
        total_time: Total time taken for tuning in seconds.
        all_results: DataFrame containing all trial results (optional).
        pareto_front: List of Pareto-optimal configurations for multi-objective.
        search_space: The search space definition used.
        config: The tuning configuration used.

    Example:
        Creating and using a tuning result::

            result = TuneResult(
                best_config={'kp': 2.5, 'ki': 0.15, 'kd': 0.05},
                best_metrics={'ise': 0.023, 'settling_time': 0.8},
                tuner_name='pid_tuner',
                target_name='position_pid',
                num_trials=100,
                total_time=125.6
            )

            print(f"Best Kp: {result.best_config['kp']}")
            print(f"Best ISE: {result.best_metrics['ise']}")
    """

    best_config: dict[str, Any] = field(default_factory=dict)
    best_metrics: dict[str, float] = field(default_factory=dict)
    tuner_name: str = ""
    target_name: str = ""
    num_trials: int = 0
    total_time: float = 0.0
    all_results: Any | None = None  # pd.DataFrame, but avoid import
    pareto_front: list[dict[str, Any]] | None = None
    search_space: dict[str, Any] | None = None
    config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the tuning result to a dictionary.

        将调参结果转换为字典

        Returns:
            A dictionary representation of the tuning result.
        """
        return {
            "best_config": self.best_config,
            "best_metrics": self.best_metrics,
            "tuner_name": self.tuner_name,
            "target_name": self.target_name,
            "num_trials": self.num_trials,
            "total_time": self.total_time,
            "pareto_front": self.pareto_front,
        }

    def to_json(self) -> str:
        """Convert the tuning result to a JSON string.

        将调参结果转换为JSON字符串

        Returns:
            A JSON string representation of the tuning result.
        """
        return json.dumps(self.to_dict(), indent=2)

    def summary(self) -> str:
        """Generate a human-readable summary of the tuning result.

        生成调参结果的可读摘要

        Returns:
            A formatted string summarizing the tuning results.
        """
        lines = [
            f"{'=' * 60}",
            "Tuning Result Summary",
            f"{'=' * 60}",
            f"Tuner: {self.tuner_name}",
            f"Target: {self.target_name}",
            f"Trials: {self.num_trials}",
            f"Time: {self.total_time:.2f}s",
            "",
            "Best Configuration:",
        ]
        for k, v in self.best_config.items():
            lines.append(f"  {k}: {v:.6g}" if isinstance(v, float) else f"  {k}: {v}")
        lines.append("")
        lines.append("Best Metrics:")
        for k, v in self.best_metrics.items():
            lines.append(f"  {k}: {v:.6g}" if isinstance(v, float) else f"  {k}: {v}")
        lines.append(f"{'=' * 60}")
        return "\n".join(lines)
