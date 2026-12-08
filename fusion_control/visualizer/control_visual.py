# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""Control-specific time-series visual utilities built on top of SimpleVisual.

基于SimpleVisual构建的控制专用时间序列可视化工具

The goal of this module is to provide a small, opinionated wrapper that reuses
the generic plotting primitives defined in ``fusion_control.visualizer.visual``
so that controller development teams can quickly visualise tracking, error,
control-input and reward curves without re-implementing Matplotlib logic.

本模块旨在提供一个小型、观点鲜明的包装器，复用 ``fusion_control.visualizer.visual``
中定义的通用绘图原语，以便控制器开发团队可以快速可视化跟踪、误差、控制输入和奖励曲线，
而无需重新实现Matplotlib逻辑。

Usage example:
    .. code-block:: python

        from fusion_control.visualizer.control_visual import ControlVisualizer

        visual = ControlVisualizer(save_dir="results")
        visual.plot_tracking(
            observations=obs, targets=ref, dt=1e-3,
            channel_names=["Ip", "R", "Z"], save_name="tracking.png"
        )

        visual.plot_actions(actions=u, dt=1e-3, channel_names=["V1", "V2"])
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union, List
from functools import partial
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fusion_control.utils.common import tensor2numpy, default
from fusion_control.visualizer.visual import SimpleVisual

try:  # Optional dependency used for convenience wrappers.
    from fusion_control.core import TaskResult  # type: ignore
except Exception:  # pragma: no cover - mypy/mocking friendly
    TaskResult = None  # type: ignore


ArrayLike = Union[np.ndarray, Sequence[float]]


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def _create_axes(channels: int, draw_error: bool, 
                 shared_x_axis: Optional[Union[bool, Sequence[Sequence[int]]]] = None, 
                 num: Optional[int] = None,
                 size: Optional[Tuple[float, float]] = None) -> tuple[plt.Figure, np.ndarray]:
    """Create figure and axes for plotting.

    创建用于绘图的图形和坐标轴

    Args:
        channels: Number of channels to plot.
        draw_error: Whether to draw error plots (adds a second column).
        shared_x_axis: Whether to share x-axis between subplots.
        num: Figure number or ID.
        size: Tuple of (width, height) for the figure.

    Returns:
        A tuple containing the figure and the array of axes.
    """
    cols = 2 if draw_error else 1
    height = size[1] if size is not None else max(3.0 * channels, 5.0)
    width = size[0] if size is not None else max(8.0 * cols, 10.0)
    
    if num is not None and plt.fignum_exists(num):
        fig = plt.figure(num=num)
        fig.set_size_inches(width, height)
        # Clear existing axes if we are reusing the figure to avoid overlap
        # relying on caller to clear is risky if we change implementation details
        # but here we match plt.subplots behavior which adds axes
        axs = fig.subplots(channels, cols, squeeze=False)
    else:
        fig, axs = plt.subplots(
            channels,
            cols,
            squeeze=False,
            figsize=(width, height),
            num=num if num is not None else plt.gcf().number + 1,
        )

    if shared_x_axis:
        # Try to disable automatic layout engines to allow manual positioning
        try:
            fig.set_layout_engine('none')
        except AttributeError:
            # Fallback for older matplotlib versions
            try:
                fig.set_constrained_layout(False)
            except AttributeError:
                pass

        if shared_x_axis is True:
            shared_sets = [list(range(channels))]
        elif isinstance(shared_x_axis, list):
            shared_sets = shared_x_axis
        else:
            shared_sets = []
        
        # Determine connectivity between rows based on shared_sets
        n_rows = channels
        is_connected = [False] * (n_rows - 1)
        
        for s_set in shared_sets:
            s_set_sorted = sorted(s_set)
            for k in range(len(s_set_sorted) - 1):
                u, v = s_set_sorted[k], s_set_sorted[k+1]
                # Only connect if they are adjacent rows
                if v == u + 1 and u < n_rows - 1:
                    is_connected[u] = True

        # Manually adjust positions
        if axs.size > 0:
            # Get the bounding box of the entire grid from the first and last axes
            # Assumes axes are ordered from top to bottom
            
            bbox_top = axs[0, 0].get_position()
            bbox_bottom = axs[-1, 0].get_position()
            
            top_y = bbox_top.y1
            bottom_y = bbox_bottom.y0
            total_height = top_y - bottom_y
            
            # Define gap size relative to axis height
            # If standard spacing is needed, gap_ratio ~ 0.2-0.3
            num_gaps = is_connected.count(False)
            gap_ratio = 0.25
            
            # Calculate uniform axis height
            # total_height = N * h + num_gaps * (gap_ratio * h)
            h_axis = total_height / (n_rows + num_gaps * gap_ratio)
            gap_height = h_axis * gap_ratio
            
            current_y = top_y
            
            for i in range(n_rows):
                row_h = h_axis
                y0 = current_y - row_h
                
                for ax in axs[i]:
                    pos = ax.get_position()
                    # Set new position: [left, bottom, width, height]
                    # Preserve original x and width
                    ax.set_position([pos.x0, y0, pos.width, row_h])
                
                current_y = y0
                # Apply gap if not connected to next row
                if i < n_rows - 1 and not is_connected[i]:
                    current_y -= gap_height

    return fig, axs

def _ensure_2d(values: ArrayLike) -> np.ndarray:
    """Convert inputs to ``(steps, channels)`` float arrays.

    将输入转换为 ``(steps, channels)`` 格式的浮点数组

    Args:
        values: Input array-like object.

    Returns:
        A 2D numpy array with shape (steps, channels).
    """

    arr = tensor2numpy(values)
    if arr is None: return arr
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr[None, None]
    elif arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _resolve_names(names: Optional[Sequence[str]], size: int, prefix: str) -> Sequence[str]:
    """Resolve channel names.

    解析通道名称

    Args:
        names: List of provided names, or None.
        size: Expected number of names.
        prefix: Prefix to use if generating default names.

    Returns:
        A list of resolved channel names.
    """

    if names is None or len(names) != size:
        return [f"{prefix} {i + 1}" for i in range(size)]
    return names


def _resolve_time_axis(
    steps: int,
    time: Optional[ArrayLike] = None,
    dt: Optional[float] = None,
) -> np.ndarray:
    """Return a 1-D time axis compatible with ``steps`` samples.

    返回与 ``steps`` 样本兼容的1-D时间轴

    Args:
        steps: Number of time steps.
        time: Optional explicit time array.
        dt: Optional time step interval.

    Returns:
        A 1D numpy array representing the time axis.

    Raises:
        ValueError: If the provided time array length does not match steps.
    """
    if time is not None:
        axis = np.asarray(tensor2numpy(time), dtype=np.float32).reshape(-1)
        if axis.shape[0] != steps:
            raise ValueError(
                f"Time axis has length {axis.shape[0]}, expected {steps} samples."
            )
        return axis

    delta_t = 1.0 if dt is None else float(dt)
    return np.arange(steps, dtype=np.float32) * delta_t

def _resolve_channel_groups(series: ArrayLike, observed: ArrayLike, groups: Optional[Dict[int, Sequence[int]]] = None) -> Tuple[Dict[int, Sequence[int]], np.ndarray, np.ndarray]:
    """Resolve channel groups from series and observed.

    从序列和观测值解析通道组

    Args:
        series: Array shaped (steps, channels), dict, or pandas DataFrame.
        observed: Array shaped (steps, channels), dict, or pandas DataFrame.
        groups: Optional dictionary defining channel groups.

    Returns:
        A tuple containing:
        - channel_groups: dict mapping group_id -> list of channel indices (0- or 1-based).
        - series: array shaped (steps, channels)
        - observed: array shaped (steps, channels)
    """
    # NOTE: series and observed can be list or tuple, but they can't be different lengths!
    # Handle list/tuple first (before dict/DataFrame conversion)
    if isinstance(series, list) or isinstance(series, tuple):
        groups = {}
        base_start = 0
        for i in range(len(series)):
            s = np.array(series[i], dtype=np.float32)
            # Ensure s is 2D (steps, channels)
            if s.ndim == 1:
                s = s[:, None]
            groups[i+1] = list(base_start + np.arange(s.shape[1]))
            base_start += s.shape[1]
            if isinstance(observed, list) or isinstance(observed, tuple):
                o = np.array(observed[i], dtype=np.float32)
                if o.ndim == 1:
                    o = o[:, None]
                if o.shape != s.shape:
                    raise ValueError("Series and observed must have the same size for all groups!")

        if isinstance(observed, list) or isinstance(observed, tuple):
            observed = np.concatenate(observed, axis=1)

        series = np.concatenate(series, axis=1)
    else:
        # Convert dict/DataFrame/array to numpy array
        series_keys = None
        if isinstance(series, dict):
            series_keys = list(series.keys())
            series = np.column_stack([np.asarray(series[k], dtype=np.float32) for k in series_keys])
        elif hasattr(series, 'values') and hasattr(series, 'columns'):
            series_keys = list(series.columns)
            series = series.values.astype(np.float32)
        else:
            series = np.asarray(series, dtype=np.float32)
        
        # Convert observed to array, aligning with series keys if available
        if observed is not None:
            if isinstance(observed, dict):
                if series_keys is not None:
                    # Align observed with series keys, fill missing with NaN
                    observed = np.column_stack([
                        np.asarray(observed[k], dtype=np.float32) if k in observed 
                        else np.full(series.shape[0], np.nan, dtype=np.float32)
                        for k in series_keys
                    ])
                else:
                    observed = np.column_stack([np.asarray(observed[k], dtype=np.float32) for k in observed.keys()])
            elif hasattr(observed, 'values') and hasattr(observed, 'columns'):
                # pandas DataFrame
                if series_keys is not None:
                    observed = np.column_stack([
                        observed[k].values.astype(np.float32) if k in observed.columns
                        else np.full(series.shape[0], np.nan, dtype=np.float32)
                        for k in series_keys
                    ])
                else:
                    observed = observed.values.astype(np.float32)
            else:
                observed = np.asarray(observed, dtype=np.float32)
        
        groups = {1: list(range(series.shape[1]))} if groups is None else groups

    return series, observed, groups

def _resolve_axis_limits(time: np.ndarray, 
                        series: np.ndarray, 
                        observed: np.ndarray, 
                        groups: Optional[Dict[int, Sequence[int]]] = None, 
                        t_limits: Optional[Tuple[float, float]] = None,
                        y_limits: Optional[Tuple[float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve axis limits from series and observed.

    从序列和观测值解析坐标轴限制

    Args:
        time: Time axis array.
        series: Array shaped (steps, channels).
        observed: Array shaped (steps, channels).
        groups: Dict mapping group_id -> list of channel indices (0- or 1-based).
        t_limits: Tuple of (tmin, tmax).
        y_limits: Tuple of (ymin, ymax).

    Returns:
        A tuple containing:
        - cmin_max: tuple of (cmin, cmax) for time axis
        - fmin_max: tuple of (fmin, fmax) for value axis
    """
    ymin = np.zeros(len(groups))
    ymax = np.zeros(len(groups))

    all_series = series if observed is None else np.concatenate([series, observed], axis=0)
    all_series_max_min = np.nanmax(all_series, axis=0) - np.nanmin(all_series, axis=0)
    delta_f = 0.05 * (all_series_max_min)
    
    if y_limits is not None:
        ymin = np.array(y_limits[0])
        ymax = np.array(y_limits[1])
        if len(ymin) != len(groups) or len(ymax) != len(groups):
            raise ValueError("y_limits must have the same length as groups.")
    else:   
        all_fmin, all_fmax = np.nanmin(all_series, axis=0) - delta_f, np.nanmax(all_series, axis=0) + delta_f
        for ind, (key, ch_list) in enumerate(groups.items()):
            ymin[ind], ymax[ind] = np.nanmin(all_fmin[ch_list]), np.nanmax(all_fmax[ch_list])

    if t_limits is None:
        delta_t = 0.05 * (time.max() - time.min())
        tmin, tmax = time.min() - delta_t, time.max() + delta_t
    else:
        tmin, tmax = t_limits[0], t_limits[1]

    return (tmin, tmax), (ymin, ymax)

def _resolve_axis_labels(x_labels: str, y_labels: Tuple[str], groups: Dict[int, Sequence[int]]) -> Tuple[str, Tuple[str], Dict[int, Sequence[int]]]:
    """Resolve axis labels.
    
    解析坐标轴标签
    
    Args:
        x_labels: X-axis label.
        y_labels: Y-axis labels.
    """

    # TODO: deal x_labels

    if y_labels is None:
        y_labels = ["Value"] * len(groups)
    else:
        if len(y_labels) != len(groups):
            raise ValueError("y_labels must have the same length as groups.")
        for ind, (key, ch_list) in enumerate(groups.items()):
            y_labels[ind] = y_labels[ind]
    return x_labels, y_labels


def _default_font_set(ax: plt.Axes, title: Optional[str] = None, xlabel: str = "Time (s)", ylabel: str = ""):
    """Apply specific font settings to axes.

    将特定字体设置应用于坐标轴

    Args:
        ax: The matplotlib Axes object.
        title: Title string.
        xlabel: Label for X-axis.
        ylabel: Label for Y-axis.
    """
    font_title = dict(
        fontsize=18,
        color='k',
        family='Times New Roman',
        weight='bold',
        style='normal',
    )

    font_dict = dict(
        fontsize=18,
        color='k',
        family='Times New Roman',
        weight='bold',
        style='normal',
    )

    font_legend = dict(
        size=16,
        family='Times New Roman',
        weight='bold',
        style='normal',
    )

    ax.set_title(default(title, ''), fontdict=font_title)
    ax.set_xlabel(default(xlabel, ''), fontdict=font_dict)
    ax.set_ylabel(default(ylabel, ''), fontdict=font_dict)
    
    # 只在有 label 时显示图例
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="best", prop=font_legend)

    ax.tick_params(axis='x', labelsize=15, pad=5, direction='out')
    ax.tick_params(axis='y', labelsize=15, pad=5, direction='out', left=True, labelleft=True)

    for tick in ax.get_xticklabels():
        tick.set_fontproperties('Times New Roman')
        tick.set_fontsize(15)
        tick.set_fontweight('bold')
    for tick in ax.get_yticklabels():
        tick.set_fontproperties('Times New Roman')
        tick.set_fontsize(15)
        tick.set_fontweight('bold')



@dataclass
class PlotArtifacts:
    """File paths returned by ``ControlVisualizer`` drawing routines.

    绘图产物数据结构 - 存储 ``ControlVisualizer`` 绘图例程返回的文件路径

    Attributes:
        tracking: Path to the tracking plot file.
        actions: Path to the actions plot file.
        rewards: Path to the rewards plot file.
    """

    tracking: Optional[str] = None
    actions: Optional[str] = None
    rewards: Optional[str] = None


class ControlVisualizer(object):
    """High-level helper dedicated to control-system time-series plots.

    控制系统可视化器 - 专用于控制系统时间序列绘图的高级助手

    The class depends exclusively on :class:`SimpleVisual` primitives, ensuring
    stylistic consistency with the rest of the visual subsystem.

    该类完全依赖于 :class:`SimpleVisual` 原语，确保与视觉子系统其余部分的风格一致性。

    Attributes:
        save_dir: Directory to save generated plots.
        visual: Instance of SimpleVisual for underlying plotting.
    """

    def __init__(
        self,
        save_dir: str,
        font_size: int = 12,
        use_tex: str = "ch-en",
    ) -> None:
        """Initialize the control visualizer.

        初始化控制可视化器

        Args:
            save_dir: Directory where plots will be saved.
            font_size: Font size for plots. Defaults to 12.
            use_tex: TeX usage mode for rendering text. Defaults to "ch-en".
        """
        self.save_dir = save_dir
        self.visual = SimpleVisual(save_path=save_dir, font_size=font_size, use_tex=use_tex)

    # --------------------------------------------------------------------- #
    # Public APIs
    # --------------------------------------------------------------------- #
    def plot_tracking(
        self,
        observations: ArrayLike,
        targets: ArrayLike,
        dt: Optional[float] = None,
        time: Optional[ArrayLike] = None,
        xylabels: Tuple[str, str] = ("Time (s)", ""),
        channel_names: Optional[Sequence[str]] = None,
        save_name: Optional[str] = "tracking.png",
    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot observation vs. target curves (plus optional error).

        绘制观测值与目标值曲线（以及可选的误差）

        Args:
            observations: Observed state trajectory.
            targets: Target state trajectory.
            dt: Time step interval.
            time: Explicit time axis array.
            xylabels: Labels for X and Y axes.
            channel_names: Names for each data channel.
            save_name: Filename to save the plot.

        Returns:
            A tuple containing the figure and axes of the plot.
        """
        return self.plot_signals_each(series=observations, observed=targets, dt=dt, time=time, save_name=save_name,  
               xylabels=xylabels, channel_names=channel_names, titles=[f"Tracking - ", "Error - "], draw_error=True)

    def plot_actions(
        self,
        actions: ArrayLike,
        dt: Optional[float] = None,
        time: Optional[ArrayLike] = None,
        xylabels: Tuple[str, str] = ("Time (s)", "Input"),
        channel_names: Optional[Sequence[str]] = None,
        save_name: Optional[str] = "actions.png",
    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot stacked control-input curves.

        绘制堆叠的控制输入曲线

        Args:
            actions: Control action trajectory.
            dt: Time step interval.
            time: Explicit time axis array.
            xylabels: Labels for X and Y axes.
            channel_names: Names for each action channel.
            save_name: Filename to save the plot.

        Returns:
            A tuple containing the figure and axes of the plot.
        """
        return self.plot_signals_each(series=actions, observed=None, dt=dt, time=time, xylabels=xylabels, channel_names=channel_names, 
                                      titles=[f"Actions - ", ""], save_name=save_name)

    def plot_rewards(
        self,
        rewards: ArrayLike,
        dt: Optional[float] = None,
        time: Optional[ArrayLike] = None,
        channel_names: Optional[Sequence[str]] = None,
        xylabels: Tuple[str, str] = ("Time (s)", "Reward"),
        title: str = "Rewards",
        save_name: str = "rewards.png",
    ) -> str:
        """Plot per-channel reward trajectories.

        绘制各通道的奖励轨迹

        Args:
            rewards: Reward trajectory.
            dt: Time step interval.
            time: Explicit time axis array.
            channel_names: Names for each reward channel.
            xylabels: Labels for X and Y axes.
            title: Title for the plot.
            save_name: Filename to save the plot.

        Returns:
            The file path where the plot was saved.
        """
        return self.plot_signals_each(series=rewards, dt=dt, time=time, xylabels=xylabels, channel_names=channel_names, 
                                      titles=[f"Rewards - ", ""], save_name=save_name)

    def plot_signals_each(
        self,
        series: ArrayLike,
        observed: ArrayLike = None,
        dt: Optional[float] = None,
        time: Optional[ArrayLike] = None,
        xylabels: Tuple[str, str]=("Time (s)", ""),
        channel_names: Optional[Sequence[str]] = None,
        titles: Optional[Sequence[str]] = None,
        draw_error: bool = False,
        save_name: str = "plot_signals_each.png",
    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot signals for each channel separately.

        分别绘制每个通道的信号

        Args:
            series: Main data series to plot.
            observed: Comparison data series (optional).
            dt: Time step interval.
            time: Explicit time axis array.
            xylabels: Labels for X and Y axes.
            channel_names: Names for each channel.
            titles: Titles for the subplots.
            draw_error: Whether to plot the error between series and observed.
            save_name: Filename to save the plot.

        Returns:
            A tuple containing the figure and axes of the plot.
        """
        
        series = _ensure_2d(series)
        observed = _ensure_2d(observed)
        default_groups = {i+1: [i] for i in range(series.shape[1])}
        t_axis = _resolve_time_axis(series.shape[0], dt=dt, time=time)
        names = _resolve_names(channel_names, series.shape[1], prefix="Channel")
        t_limit, y_limit = _resolve_axis_limits(t_axis, series, observed, default_groups)
        
        fig, axs = _create_axes(series.shape[1], draw_error=draw_error)
        self.visual.plot_signal(fig, axs, 
                                real=series, pred=observed, coord=t_axis, xylabels=xylabels, field_names=names, titles=titles,
                                cmin_max=t_limit, fmin_max=y_limit,
                                legends=["Signal", "Target", "Error"], draw_error=draw_error)
        
        for ax in axs.flatten():
            _default_font_set(ax, title=ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel())
            
        self._save(fig, save_name)
        return fig, axs

    def plot_signals_groups(
        self,
        series: Union[ArrayLike, Dict, pd.DataFrame],
        observed: Union[ArrayLike, Dict, pd.DataFrame] = None,
        dt: Optional[float] = None,
        time: Optional[ArrayLike] = None,
        channel_groups: Dict[int, Sequence[int]] = None,
        groups_names: Optional[Sequence[str]] = None,
        channel_names: Optional[Sequence[str]] = None,
        time_area: Optional[Tuple[float, float, float]] = None,
        draw_error: bool = False,
        cmaps: Optional[List[str]] = None,
        shared_x_axis: Optional[Union[bool, Sequence[Sequence[int]]]] = None,
        t_limits: Optional[Tuple[float, float]] = None,
        y_limits: Optional[Tuple[float, float]] = None,
        x_labels: str = "Time (s)",
        y_labels: Optional[Tuple[str]] = None,
        save_name: str = "groups.png",
        fig_size: Optional[Tuple[float, float]] = None,
        save_fig: bool = True,
    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot groups of real and observed signals.

        绘制真实信号和观测信号的分组图

        Args:
            series: Main data series.
            observed: Comparison data series.
            dt: Time step interval.
            time: Explicit time axis array.
            channel_groups: Dictionary defining channel groups.
            groups_names: Names for the groups.
            channel_names: Names for individual channels.
            time_area: Tuple defining a time area of interest (start, end, transition).
            draw_error: Whether to plot errors.
            cmaps: Colormaps for the plot.
            shared_x_axis: Whether to share x-axis across subplots.
            t_limits: Time axis limits.
            y_limits: Value axis limits.
            save_name: Filename to save the plot.
            fig_size: Size of the figure.

        Returns:
            A tuple containing the figure and axes of the plot.
        """
        
        series, observed, channel_groups = _resolve_channel_groups(series, observed, groups=channel_groups)
        series = _ensure_2d(series)
        observed = _ensure_2d(observed)
        t_axis = _resolve_time_axis(series.shape[0], dt=dt, time=time)
        names = _resolve_names(channel_names, series.shape[1], prefix="Channel")
        t_limits, y_limits = _resolve_axis_limits(t_axis, series, observed, channel_groups, t_limits=t_limits, y_limits=y_limits)
        x_labels, y_labels = _resolve_axis_labels(x_labels, y_labels, channel_groups)

        fig, axs = _create_axes(len(channel_groups), draw_error=draw_error, shared_x_axis=shared_x_axis, size=fig_size)
        fig, axs = self.visual.plot_groups(fig, axs, series=series, series_compare=observed, coord=t_axis, coord_area=time_area,
                                           cmin_max=t_limits, fmin_max=y_limits, cmaps=cmaps,
                                           channel_groups=channel_groups, groups_names=groups_names,
                                           channel_names=names, draw_error=draw_error, 
                                           xylabels=[x_labels, y_labels],
                                           shared_x_axis=shared_x_axis)
        
        for ax in axs.flatten():
            _default_font_set(ax, title=ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel())

        if save_fig:
            self._save(fig, save_name)
        return fig, axs
    
    
    def plot_signals_animation(self,
                       series: ArrayLike,
                       observed: ArrayLike,
                       dt: Optional[float] = None,
                       time: Optional[ArrayLike] = None,
                       channel_groups: Optional[Dict[int, Sequence[int]]] = None,
                       channel_names: Optional[Sequence[str]] = None,
                       save_name: str = "animation.gif",
                       fig_num: int = 2025,
                       axis_adapt: bool = True,
                       axis_limits: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
                       draw_error: bool = False,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plot animation of real and observed signals.

        绘制真实信号和观测信号的动画

        Args:
            series: Main data series.
            observed: Comparison data series.
            dt: Time step interval.
            time: Explicit time axis array.
            channel_groups: Dictionary defining channel groups.
            channel_names: Names for individual channels.
            save_name: Filename to save the animation.
            fig_num: Figure number.
            axis_adapt: Whether axis limits should adapt dynamically.
            axis_limits: Fixed axis limits if adapt is False.
            draw_error: Whether to plot errors.

        Returns:
            A tuple containing the figure and axes of the plot.
        """

        series_arr, observed_arr, channel_groups = _resolve_channel_groups(series, observed, groups=channel_groups)
        series_arr = _ensure_2d(series_arr)
        observed_arr = _ensure_2d(observed_arr)
        t_axis = _resolve_time_axis(series_arr.shape[0], dt=dt, time=time)
        names = _resolve_names(channel_names, series_arr.shape[1], prefix="Channel")

        if axis_adapt:
            t_limits, y_limits = _resolve_axis_limits(t_axis, series_arr, observed_arr, channel_groups)
        else:
            t_limits, y_limits = axis_limits

        def animate_func(frame):
            current_series = series_arr[:frame + 1]
            current_observed = observed_arr[:frame + 1] if observed_arr is not None else None
            t_axis = _resolve_time_axis(current_series.shape[0])

            if frame > 0 or frame < len(series_arr) - 1:
                plt.clf()
                fig, axs = _create_axes(len(channel_groups), draw_error=draw_error, num=fig_num)
            else:
                fig, axs = _create_axes(len(channel_groups), draw_error=draw_error, num=fig_num)
            self.visual.plot_groups(
                fig,
                axs,
                series=current_series,
                series_compare=current_observed,
                coord=t_axis,
                channel_groups=channel_groups,
                channel_names=names,
                draw_error=draw_error,
                cmin_max=t_limits,
                fmin_max=y_limits,
            )
            
            for ax in axs.flatten():
                _default_font_set(ax, title=ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel())

            return (axs, )

        frames = series_arr.shape[0]
        fig, axs = _create_axes(len(channel_groups), draw_error=draw_error, num=fig_num)
        fig, amr = self.visual.plot_fields_amr(fig, animate_func, frames=frames, interval=100)
        amr.save(os.path.join(self.visual.save_path, save_name), writer='pillow', dpi=200)
        plt.close(fig)
        return fig, axs

    def plot_task_result(
        self,
        result: "TaskResult",
        fig_size: Optional[Tuple[float, float]] = None,
        reward_names: Optional[Sequence[str]] = None,
        action_names: Optional[Sequence[str]] = None,
        target_names: Optional[Sequence[str]] = None,
        save_name_prefix: str = "task",
        include_rewards: bool = True,
    ) -> PlotArtifacts:
        """Convenience wrapper mirroring the higher-level interface in plotting utils.

        镜像绘图工具中高级接口的便捷包装器

        Arguments:
            result: TaskResult object containing execution data.
            fig_size: Optional figure size.
            reward_names: Names for reward channels.
            action_names: Names for action channels.
            target_names: Names for target channels.
            save_name_prefix: Prefix for saved files.
            include_rewards: Whether to include reward plots.

        Returns:
            PlotArtifacts object containing paths to generated plots.

        Raises:
            RuntimeError: If TaskResult type is unavailable.
            ValueError: If observations in result are empty.
        """
        if TaskResult is None:
            raise RuntimeError("TaskResult is unavailable; make sure fusion_control.core is importable.")

        obs = tensor2numpy(result.observations)
        if not np.any(obs):
            raise ValueError("TaskResult.observations is empty; nothing to plot.")

        tar = tensor2numpy(result.targets if result.targets is not None else result.observations)
        actions = tensor2numpy(result.actions) if result.actions is not None else None
        rewards = tensor2numpy(result.rewards) if result.rewards is not None else None

        artifacts = PlotArtifacts()
        artifacts.tracking = self.plot_tracking(
            observations=obs,
            targets=tar,
            dt=getattr(result, "dt", None),
            channel_names=target_names,
            save_name=f"{save_name_prefix}_tracking.png",
        )

        if actions is not None and np.any(actions):
            artifacts.actions = self.plot_actions(
                actions=actions,
                dt=getattr(result, "dt", None),
                channel_names=action_names,
                save_name=f"{save_name_prefix}_actions.png",
            )

        if include_rewards and rewards is not None and np.any(rewards):
            artifacts.rewards = self.plot_rewards(
                rewards=rewards,
                dt=getattr(result, "dt", None),
                channel_names=reward_names,
                save_name=f"{save_name_prefix}_rewards.png",
            )

        return artifacts



    def _save(self, fig: plt.Figure, save_name: Optional[str] = None) -> str:
        """Save figure to disk.

        将图形保存到磁盘

        Args:
            fig: Matplotlib figure to save.
            save_name: Filename.

        Returns:
            Full path to the saved file.
        """
        os.makedirs(self.visual.save_path, exist_ok=True)
        if save_name is None:
            return None
        filepath = os.path.join(self.visual.save_path, save_name)
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return filepath
