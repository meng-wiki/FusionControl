#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: dingsiqi@enn.cn
#
"""Ray Tune based tuner for FusionControl framework.

Ray Tune调参器 - 分布式超参数优化

This module provides a distributed hyperparameter optimization implementation
using Ray Tune library. It supports various search algorithms, schedulers,
and integrates with WandB for experiment tracking.

本模块提供基于Ray Tune库的分布式超参数优化实现。支持多种搜索算法、调度器，
并集成WandB进行实验追踪。

Supported Search Algorithms:
    - Optuna (default): Efficient TPE-based optimization
    - HyperOpt: Tree-structured Parzen Estimators
    - BayesOpt: Gaussian Process based optimization
    - Random: Random search baseline

Supported Schedulers:
    - ASHA: Asynchronous Successive Halving Algorithm
    - HyperBand: Multi-fidelity optimization
    - PBT: Population Based Training

Key Features:
    - Distributed optimization with Ray
    - WandB integration for experiment tracking (single run per tuning session)
    - Automatic checkpointing and result persistence
    - CLI progress reporter
    - Support for custom search spaces



Example:
    Basic PID tuning with Ray Tune::

        from ray import tune
        from fusion_control.tuner import TunerRay

        def evaluate_pid(config):
            # Create and evaluate controller with config params
            return {'ise': ..., 'overshoot': ...}

        tuner = TunerRay(
            name='pid_tuner',
            search_space={
                'kp': tune.loguniform(0.1, 100),
                'ki': tune.loguniform(0.01, 10),
                'kd': tune.loguniform(0.001, 1),
            },
            trainable=evaluate_pid,
            config={
                'num_samples': 50,
                'metric': 'ise',
                'mode': 'min',
                'search_algorithm': 'optuna',
                # WandB: creates one run for entire tuning session
                'wandb': {
                    'project': 'pid_tuning',
                    'group': 'experiment_group',
                    'tags': ['PID', 'tuning']
                }
            }
        )

        result = tuner.tune()
        print(result.summary())
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import ray
import wandb
from ray.air import RunConfig
from ray.tune import CLIReporter, TuneConfig as RayTuneConfig, Tuner
from ray.tune.schedulers import ASHAScheduler, HyperBandScheduler, PopulationBasedTraining
from ray.tune.search.bayesopt import BayesOptSearch
from ray.tune.search.hyperopt import HyperOptSearch
from ray.tune.search.optuna import OptunaSearch

from ..core import ComponentStatus
from ._base import TunerBase
from .callbacks import WandbTuneCallback
from .datatypes import TuneResult

SEARCH_ALGORITHMS = {
    "optuna": OptunaSearch,
    "hyperopt": HyperOptSearch,
    "bayesopt": BayesOptSearch,
}

# Scheduler registry
SCHEDULERS = {
    "asha": lambda cfg: ASHAScheduler(
        max_t=cfg["max_iterations"],
        grace_period=cfg["grace_period"],
        reduction_factor=cfg["reduction_factor"],
    ),
    "hyperband": lambda cfg: HyperBandScheduler(),
    "pbt": lambda cfg: PopulationBasedTraining(),
}


class TunerRay(TunerBase):
    """Ray Tune based hyperparameter tuner.

    Ray Tune调参器 - 基于Ray Tune的超参数优化实现

    This tuner leverages Ray Tune's distributed hyperparameter search capabilities
    for efficient optimization. It supports various search algorithms and schedulers,
    and integrates with WandB for experiment tracking.

    本调参器利用Ray Tune的分布式超参数搜索能力进行高效优化。支持多种搜索算法和
    调度器，并集成WandB进行实验追踪。

    WandB Integration:
        Creates ONE run for the entire tuning session with real-time logging:
        - Real-time: Each trial result logged immediately (interrupt-safe)
        - Convergence: Best metric tracked after each trial
        - Summary: trials_table, param scatter plots, Pareto front

    Attributes:
        search_algorithm: Search algorithm name ('optuna', 'hyperopt', 'bayesopt', 'random').
        scheduler_name: Scheduler name ('asha', 'hyperband', 'pbt', None).
        max_concurrent_trials: Maximum number of concurrent trials.
        wandb_enabled: Whether WandB logging is enabled.
        result_grid: Ray Tune ResultGrid from tuning.

    Example:
        Tuning with WandB logging::

            tuner = TunerRay(
                name='mpc_tuner',
                search_space={
                    'horizon': tune.choice([10, 20, 30]),
                    'Q_scale': tune.loguniform(0.1, 10)
                },
                trainable=evaluate_mpc,
                config={
                    'num_samples': 100,
                    'metric': 'cost',
                    'mode': 'min',
                    'wandb': {
                        'project': 'mpc_tuning',
                        'group': 'experiment_group',
                        'tags': ['MPC', 'tuning']
                    }
                }
            )
            result = tuner.tune()
            # View at: https://wandb.ai/<user>/<project>
    """

    def __init__(
        self,
        name: str,
        search_space: dict[str, Any],
        trainable: Callable[[dict[str, Any]], dict[str, float]],
        config: dict[str, Any] = None,
    ):
        """Initialize the Ray Tune tuner.

        初始化 Ray Tune 调优器

        Args:
            name: Unique identifier for this tuner instance.
            search_space: Parameter search space using Ray Tune syntax.
            trainable: Trainable function returning metrics dict.
            config: Configuration dictionary. Supports:
                - num_samples: Number of trials. Default: 50
                - max_concurrent_trials: Parallel trials. Default: 4
                - metric: Metric to optimize. Default: 'loss'
                - mode: 'min' or 'max'. Default: 'min'
                - search_algorithm: Algorithm name. Default: 'optuna'
                - scheduler: Scheduler name. Default: None
                - grace_period: For ASHA scheduler. Default: 10
                - reduction_factor: For ASHA scheduler. Default: 3
                - wandb: WandB configuration dict. Supports:
                    - project: WandB project name (required)
                    - group: Group name for organizing runs
                    - name: Custom run name (default: tuner_name_timestamp)
                    - tags: List of tags
                    Creates ONE run for entire tuning session.
                - verbose: Verbosity level (0-2). Default: 1
        """
        super().__init__(name, search_space, trainable, config)

        # Ray Tune specific configuration
        self.max_concurrent_trials = self.config.get("max_concurrent_trials", 4)
        self.search_algorithm = self.config.get("search_algorithm", "optuna")
        self.scheduler_name = self.config.get("scheduler", None)

        self.is_multi_objective = isinstance(self.metric, (list, tuple))
        if self.is_multi_objective:
            self.metrics = list(self.metric)
            self.modes = list(self.mode) if isinstance(self.mode, (list, tuple)) else [self.mode] * len(self.metrics)
            # For Ray Tune config, use first metric as primary
            self._primary_metric = self.metrics[0]
            self._primary_mode = self.modes[0]
        else:
            self.metrics = [self.metric]
            self.modes = [self.mode]
            self._primary_metric = self.metric
            self._primary_mode = self.mode

        self.grace_period = self.config.get("grace_period", 10)
        self.reduction_factor = self.config.get("reduction_factor", 3)
        self.max_iterations = self.config.get("max_iterations", 100)

        self.wandb_config = self.config.get("wandb", None)
        self.wandb_enabled = False
        self._wandb_run = None

        self._tuner = None
        self._result_grid = None
        self._pareto_front = None

        algo_info = f"{self.search_algorithm} algorithm"
        if self.is_multi_objective:
            algo_info += f" (multi-objective: {self.metrics})"
        self.logger.info(f"TunerRay '{name}' initialized with {algo_info}")

    def _init_ray(self) -> None:
        """Initialize Ray if not already initialized.
        初始化 Ray
        """
        if not ray.is_initialized():
            local_mode = bool(self.config.get("local_mode", False))
            ray.init(ignore_reinit_error=True, local_mode=local_mode, log_to_driver=self.verbose >= 2)

    def _init_wandb(self) -> None:
        """Initialize WandB run for the tuning session.
        初始化 WandB
        Creates a single wandb run for the entire tuning process.
        创建一个 WandB 运行用于整个调优过程。
        """
        if not self.wandb_config:
            return

        try:
            project = self.wandb_config.get("project", "tuning")
            group = self.wandb_config.get("group")
            tags = self.wandb_config.get("tags", [])
            run_name = self.wandb_config.get("name", f"{self.name}_{time.strftime('%Y%m%d_%H%M')}")

            self._wandb_run = wandb.init(
                project=project,
                name=run_name,
                group=group,
                tags=tags,
                config={
                    "tuner_name": self.name,
                    "search_space": {k: str(v) for k, v in self.search_space.items()},
                    "num_samples": self.num_samples,
                    "metric": self.metric,
                    "mode": self.mode,
                    "algorithm": self.search_algorithm,
                    "scheduler": self.scheduler_name,
                    "max_concurrent_trials": self.max_concurrent_trials,
                },
                reinit=True,
            )
            self.wandb_enabled = True
            self.logger.info(f"✅ WandB run initialized: {self._wandb_run.url}")
        except Exception as e:
            self.logger.error(f"Failed to initialize WandB: {e}")
            self._wandb_run = None

    def _log_to_wandb(self, total_time: float) -> None:
        """Log final summary to WandB after tuning completes.

        调优完成后记录最终汇总到 WandB

        Note: Real-time trial results are logged by WandbTrialCallback.
        This method only logs final summary data that requires all trials.

        Logs:
            - trials_table: All trials for easy comparison
            - param_scatter: Parameter vs metric scatter plots
            - pareto_front: For multi-objective optimization
            - summary: Best config and metrics
        """
        if not self._wandb_run or self._result_grid is None:
            return

        try:
            df = self._result_grid.get_dataframe()
            if df is None or df.empty:
                return

            self._wandb_run.log({"trials_table": wandb.Table(dataframe=df)})
            self._log_param_scatter_plots(df)
            if self._pareto_front:
                self._log_pareto_front()

            self._wandb_run.summary.update(
                {
                    "best_config": self._best_config,
                    "best_metrics": self._best_metrics,
                    "total_trials": self.total_trials,
                    "total_time_seconds": total_time,
                }
            )

            self.logger.info(f"📊 Summary logged to WandB: {self._wandb_run.url}")

        except Exception as e:
            self.logger.warning(f"Failed to log summary to WandB: {e}")

    def _log_param_scatter_plots(self, df) -> None:
        """Log parameter and metric scatter plots.
        记录参数和指标的散点图
        """
        if self._primary_metric not in df.columns:
            return

        for param in self.search_space.keys():
            param_col = param if param in df.columns else f"config/{param}"
            if param_col not in df.columns:
                continue

            scatter_data = [[row[param_col], row[self._primary_metric]] for _, row in df.iterrows()]
            table = wandb.Table(data=scatter_data, columns=[param, self._primary_metric])

            self._wandb_run.log(
                {
                    f"param_scatter/{param}": wandb.plot.scatter(
                        table, param, self._primary_metric, title=f"{param} vs {self._primary_metric}"
                    )
                }
            )

    def _log_pareto_front(self) -> None:
        """Log Pareto front for multi-objective optimization.
        记录帕累托最优解
        """
        if not self._pareto_front or len(self.metrics) < 2:
            return

        columns = list(self.metrics) + list(self.search_space.keys())
        data = []
        for point in self._pareto_front:
            row = [point["metrics"].get(m, 0) for m in self.metrics]
            row += [point["config"].get(k, 0) for k in self.search_space.keys()]
            data.append(row)

        pareto_table = wandb.Table(data=data, columns=columns)
        self._wandb_run.log({"pareto_front": pareto_table})

        if len(self.metrics) >= 2:
            m1, m2 = self.metrics[0], self.metrics[1]
            scatter_data = [[p["metrics"][m1], p["metrics"][m2]] for p in self._pareto_front]
            scatter_table = wandb.Table(data=scatter_data, columns=[m1, m2])
            self._wandb_run.log(
                {"pareto_scatter": wandb.plot.scatter(scatter_table, m1, m2, title=f"Pareto Front: {m1} vs {m2}")}
            )

    def _finish_wandb(self) -> None:
        """Finish and close WandB run.
        完成并关闭 WandB 运行
        """
        if self._wandb_run:
            try:
                self._wandb_run.finish()
                self._wandb_run = None
                self.logger.info("WandB run finished")
            except Exception as e:
                self.logger.warning(f"Error finishing WandB run: {e}")

    def _get_search_algorithm(self):
        """Get configured search algorithm.

        获取配置的搜索算法

        Returns:
            Search algorithm instance or None for random search.
        """
        algo_name = self.search_algorithm.lower()

        if algo_name in ("random", "none"):
            return None

        algo_cls = SEARCH_ALGORITHMS.get(algo_name)
        if algo_cls is None:
            self.logger.warning(f"Unknown algorithm '{algo_name}', using random search")
            return None

        try:
            # Multi-objective only supported by Optuna
            if self.is_multi_objective and algo_name == "optuna":
                return algo_cls(metric=self.metrics, mode=self.modes)
            if self.is_multi_objective:
                self.logger.warning(f"{algo_name} does not support multi-objective. Using first metric.")
            return algo_cls(metric=self._primary_metric, mode=self._primary_mode)
        except Exception as e:
            self.logger.warning(f"Failed to create {algo_name}: {e}. Using random search.")
            return None

    def _get_scheduler(self):
        """Get configured trial scheduler.

        获取配置的试验调度器

        Returns:
            Scheduler instance or None for no scheduler.
        """
        if not self.scheduler_name:
            return None

        sched_name = self.scheduler_name.lower()
        sched_factory = SCHEDULERS.get(sched_name)

        if sched_factory is None:
            self.logger.warning(f"Unknown scheduler '{sched_name}'")
            return None

        try:
            return sched_factory(
                {
                    "max_iterations": self.max_iterations,
                    "grace_period": self.grace_period,
                    "reduction_factor": self.reduction_factor,
                    "metric": self._primary_metric,
                    "mode": self._primary_mode,
                }
            )
        except Exception as e:
            self.logger.warning(f"Failed to create scheduler: {e}")
            return None

    def _get_progress_reporter(self) -> CLIReporter:
        """Create progress reporter for CLI output.
        创建 CLI 进度报告器用于输出调优进度
        Returns:
            CLIReporter instance.
        """
        return CLIReporter(
            metric_columns=[self._primary_metric],
            parameter_columns=list(self.search_space.keys())[:5],
            metric=self._primary_metric,
            mode=self._primary_mode,
        )

    def tune(self, **kwargs) -> TuneResult:
        """Execute parameter tuning using Ray Tune.

        执行参数调优

        Args:
            **kwargs: Additional keyword arguments (not used currently).

        Returns:
            TuneResult containing best configuration and metrics.
        """
        start_time = time.time()
        self.is_tuning = True
        self.status = ComponentStatus.RUNNING

        try:
            self._init_ray()

            # Initialize WandB (single run for entire tuning session)
            self._init_wandb()

            trials_dir, best_dir = Path(self.save_dir) / "trials", Path(self.save_dir) / "best"
            for d in [trials_dir, best_dir]:
                d.mkdir(parents=True, exist_ok=True)

            self.logger.info(
                f"Starting: {self.num_samples} samples, metric={self.metric}, algo={self.search_algorithm}"
            )

            callbacks = []
            if self._wandb_run:
                callbacks.append(WandbTuneCallback(self._wandb_run, self.metrics, self.modes))

            self._tuner = Tuner(
                trainable=self.trainable,
                param_space=self.search_space,
                tune_config=RayTuneConfig(
                    num_samples=self.num_samples,
                    max_concurrent_trials=self.max_concurrent_trials,
                    metric=self._primary_metric,
                    mode=self._primary_mode,
                    search_alg=self._get_search_algorithm(),
                    scheduler=self._get_scheduler(),
                ),
                run_config=RunConfig(
                    name=self.name,
                    storage_path=str(trials_dir),
                    verbose=self.verbose,
                    callbacks=callbacks or None,
                    progress_reporter=self._get_progress_reporter(),
                ),
            )
            self._result_grid = self._tuner.fit()

            best = self._result_grid.get_best_result(metric=self._primary_metric, mode=self._primary_mode)
            self._best_config = best.config
            self._best_metrics = {
                k: v for k, v in best.metrics.items() if isinstance(v, (int, float)) and not k.startswith("_")
            }
            self.total_trials = len(self._result_grid)
            total_time = time.time() - start_time

            self._pareto_front = self._extract_pareto_front() if self.is_multi_objective else None
            if self._pareto_front:
                self.logger.info(f"📊 Found {len(self._pareto_front)} Pareto-optimal solutions")

            self._log_tuning_complete(total_time)
            self._save_best_config(best_dir)

            self._log_to_wandb(total_time)

            self._result = TuneResult(
                best_config=self._best_config,
                best_metrics=self._best_metrics,
                tuner_name=self.name,
                target_name="trainable",
                num_trials=self.total_trials,
                total_time=total_time,
                search_space={k: str(v) for k, v in self.search_space.items()},
                config=self.config,
                pareto_front=self._pareto_front,
            )
            try:
                self._result.all_results = self._result_grid.get_dataframe()
            except Exception:
                pass

            return self._result
        finally:
            self.is_tuning = False
            self.status = ComponentStatus.READY
            self._finish_wandb()

    def _log_tuning_complete(self, total_time: float) -> None:
        """Log tuning completion summary.
        记录调优完成摘要
        """
        if self.is_multi_objective:
            metric_str = ", ".join(
                f"{m}={self._best_metrics.get(m, 0):.4g}" for m in self.metrics if m in self._best_metrics
            )
        else:
            metric_str = f"{self._primary_metric}={self._best_metrics.get(self._primary_metric, 'N/A')}"

        self.logger.info(f"\n{'=' * 60}\n🏆 Tuning Complete!\n{'=' * 60}")
        self.logger.info(f"  Trials: {self.total_trials}, Time: {total_time:.2f}s, Best: {metric_str}")
        for k, v in self._best_config.items():
            self.logger.info(f"    {k}: {v:.6g}" if isinstance(v, float) else f"    {k}: {v}")

    def _save_best_config(self, best_dir: Path) -> None:
        """Save best configuration to file.
        保存最佳配置到文件
        """
        config_path = best_dir / "best_config.json"
        with open(config_path, "w") as f:
            json.dump({"config": self._best_config, "metrics": self._best_metrics}, f, indent=2, default=str)
        self.logger.info(f"Best config saved to: {config_path}")

    def _extract_pareto_front(self):
        """Extract Pareto-optimal solutions from multi-objective optimization.

        提取帕累托最优解

        Returns:
            List of dicts with 'config' and 'metrics' for each Pareto-optimal solution,
            or None if extraction fails.
        """
        if not self.is_multi_objective or self._result_grid is None:
            return None

        try:
            df = self._result_grid.get_dataframe()
            if df is None or df.empty:
                return None

            metric_cols = [m for m in self.metrics if m in df.columns]
            if len(metric_cols) < 2:
                self.logger.warning(f"Need >=2 metrics, found: {metric_cols}. Columns: {list(df.columns)[:10]}")
                return None

            # Get points and normalize for minimization
            points = df[metric_cols].values
            multipliers = np.array([1 if self.modes[self.metrics.index(m)] == "min" else -1 for m in metric_cols])
            normalized = points * multipliers

            # Find Pareto front: point i is Pareto if no other point dominates it
            n = len(points)
            is_pareto = np.ones(n, dtype=bool)
            for i in range(n):
                for j in range(n):
                    if i != j and is_pareto[i]:
                        # j dominates i if j <= i in all dims AND j < i in at least one
                        if np.all(normalized[j] <= normalized[i]) and np.any(normalized[j] < normalized[i]):
                            is_pareto[i] = False
                            break

            # Build result - handle both 'kp' and 'config/kp' column formats
            result = []
            for i in np.where(is_pareto)[0]:
                row = df.iloc[i]
                config = {}
                for key in self.search_space.keys():
                    if key in row:
                        config[key] = row[key]
                    elif f"config/{key}" in row:
                        config[key] = row[f"config/{key}"]
                metrics = {m: float(row[m]) for m in metric_cols}
                result.append({"config": config, "metrics": metrics})

            self.logger.info(f"Pareto front: {len(result)}/{n} points")
            return result if result else None
        except Exception as e:
            self.logger.warning(f"Failed to extract Pareto front: {e}")
            return None

    def get_pareto_front(self):
        """Get Pareto front from multi-objective optimization.
        拿到帕累托最优解
        Returns:
            List of Pareto-optimal solutions.
        """
        return self._pareto_front

    def get_result_dataframe(self):
        """Get DataFrame of all trial results.
        拿到所有 trial 的结果
        Returns:
            DataFrame of all trial results.
        """
        try:
            return self._result_grid.get_dataframe() if self._result_grid else None
        except Exception:
            return None

    def stop(self) -> None:
        """Stop tuner and cleanup.
        停止调优器并清理
        """
        super().stop()
        self._finish_wandb()
