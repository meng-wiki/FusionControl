#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/15
# @maintainer: dingsiqi@enn.cn
#
"""Ray Tune callbacks for FusionControl tuner.

Ray Tune 回调函数 - 用于调优过程中的实时监控和日志记录

This module provides callback classes for Ray Tune integration,
enabling real-time logging and monitoring during hyperparameter optimization.

Callbacks:
    - WandbTuneCallback: Real-time WandB logging for tuning sessions

Note:
    These callbacks are designed for Ray Tune and require the ray[tune] package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ray.tune import Callback

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run as WandbRun


class WandbTuneCallback(Callback):
    """Ray Tune callback for real-time WandB logging.

    实时 WandB 日志回调 - 每个 trial 完成时记录结果到同一个 wandb run

    This callback logs each trial's results to a single WandB run as they complete,
    ensuring data is preserved even if tuning is interrupted. Supports both
    single-objective and multi-objective optimization.

    本回调在每个 trial 完成时将结果记录到同一个 wandb run，确保即使调优中断，
    数据也能被保留。支持单目标和多目标优化。

    Features:
        - Real-time logging: Results logged immediately after each trial
        - Interrupt-safe: Completed trials preserved even if tuning stops
        - Multi-objective support: Tracks best value for each metric
        - Convergence tracking: Records current and best values per metric

    Attributes:
        metrics: List of metric names to track.
        modes: List of optimization modes ('min' or 'max') for each metric.
        trial_count: Number of completed trials.
        best_values: Dict mapping metric names to their best values.

    Example:
        Using with TunerRay (automatically configured)::

            tuner = TunerRay(
                name='pid_tuner',
                config={'wandb': {'project': 'tuning'}}
            )

        Manual usage with Ray Tune::

            import wandb
            from ray.tune import Tuner
            from ray.air import RunConfig

            run = wandb.init(project='tuning')
            callback = WandbTuneCallback(
                wandb_run=run,
                metrics=['mse', 'overshoot'],
                modes=['min', 'min']
            )

            tuner = Tuner(
                trainable,
                run_config=RunConfig(callbacks=[callback])
            )
    """

    def __init__(
        self,
        wandb_run: WandbRun,
        metrics: list[str],
        modes: list[str],
    ):
        """Initialize the callback.

        Args:
            wandb_run: Active WandB run instance.
            metrics: List of metric names to track (e.g., ['mse', 'overshoot']).
            modes: List of optimization modes for each metric ('min' or 'max').

        Raises:
            ValueError: If metrics and modes have different lengths.
        """
        if len(metrics) != len(modes):
            raise ValueError(f"metrics and modes must have same length, got {len(metrics)} vs {len(modes)}")

        self._wandb_run = wandb_run
        self._metrics = metrics
        self._modes = modes
        self._trial_count = 0

        self._best_values: dict[str, float] = {
            m: float("inf") if mode == "min" else float("-inf") for m, mode in zip(metrics, modes)
        }

    @property
    def trial_count(self) -> int:
        """Number of completed trials.
        完成的 trial 数量
        Returns:
            int: 完成的 trial 数量
        """
        return self._trial_count

    @property
    def best_values(self) -> dict[str, float]:
        """Dict mapping metric names to their best values.
        指标名称到最佳值的映射
        Returns:
            dict[str, float]: 指标名称到最佳值的映射
        """
        return self._best_values.copy()

    def on_trial_result(self, iteration: int, trials: list, trial, result: dict, **info):
        """Log trial result to WandB when a trial reports metrics.

        每次 trial 完成时记录结果到 WandB

        This method is called by Ray Tune after each trial completes.
        It logs the current metric values, updates best values, and
        records configuration parameters.

        Args:
            iteration: Current iteration number.
            trials: List of all trials.
            trial: The trial that reported.
            result: The reported metrics dict.
            **info: Additional info from Ray Tune.
        """
        if not self._wandb_run:
            return

        self._trial_count += 1

        log_dict: dict[str, float | int] = {"trial": self._trial_count}

        for metric, mode in zip(self._metrics, self._modes):
            current_value = result.get(metric)
            if current_value is not None:
                # Update best value
                if mode == "min":
                    self._best_values[metric] = min(self._best_values[metric], current_value)
                else:
                    self._best_values[metric] = max(self._best_values[metric], current_value)

                log_dict[f"current_{metric}"] = current_value
                log_dict[f"best_{metric}"] = self._best_values[metric]

        for k, v in result.items():
            if isinstance(v, (int, float)) and not k.startswith("_"):
                log_dict[f"metrics/{k}"] = v

        for k, v in trial.config.items():
            if isinstance(v, (int, float)):
                log_dict[f"config/{k}"] = v

        self._wandb_run.log(log_dict, step=self._trial_count)
