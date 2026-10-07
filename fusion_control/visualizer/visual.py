#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""Visualizer for the results.

结果可视化器 - 通用绘图与可视化组件

This module provides a generic `SimpleVisual` class for creating various types of
plots using Matplotlib, including scatter plots, curves, bar charts, box plots,
radar charts, confusion matrices, ROC curves, and field visualizations.

本模块提供了一个通用的 `SimpleVisual` 类，用于使用Matplotlib创建各种类型的图表，
包括散点图、曲线图、条形图、箱线图、雷达图、混淆矩阵、ROC曲线和场可视化。
"""

import os
import sys
import pandas as pd
import numpy as np
import seaborn as sbn
from typing import List, Optional, Tuple, Union
from scipy import stats
import matplotlib as mpl
import matplotlib.tri as tri
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import ticker, rcParams, font_manager
from matplotlib.ticker import MultipleLocator
from matplotlib.animation import FuncAnimation, ArtistAnimation
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.lines import Line2D
# mpl.use('Agg')
from matplotlib.lines import Line2D

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

from fusion_control.utils.common import tensor2numpy, default, alias, apply_aliases
from fusion_control.visualizer.color import DEFAULT_COLORS, CLASSIC_COLORS

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

def adjacent_values(vals, q1, q3):
    """Generate points for plot_violin.

    生成小提琴图的点

    Args:
        vals: Input values.
        q1: First quartile.
        q3: Third quartile.

    Returns:
        Tuple of (lower_adjacent_value, upper_adjacent_value).
    """
    upper_adjacent_value = q3 + (q3 - q1) * 1.5
    upper_adjacent_value = np.clip(upper_adjacent_value, q3, vals[-1])

    lower_adjacent_value = q1 - (q3 - q1) * 1.5
    lower_adjacent_value = np.clip(lower_adjacent_value, vals[0], q1)
    return lower_adjacent_value, upper_adjacent_value


def set_safe_legend(ax: plt.Axes, *args, **kwargs):
    """Draw legend only when there are labelled artists to avoid warnings.

    仅当有带标签的图元时才绘制图例，以避免警告

    Args:
        ax: Matplotlib Axes object.
        *args: Variable length argument list passed to ax.legend.
        **kwargs: Arbitrary keyword arguments passed to ax.legend.
    """
    handles, labels = ax.get_legend_handles_labels()
    if handles and any(label and not label.startswith('_') for label in labels):
        ax.legend(*args, **kwargs)

def resolve_groups(total_channels: int, channel_groups: Optional[dict]) -> List[List[int]]:
    """Resolve channel groups into a list of lists.

    将通道组解析为列表的列表

    Args:
        total_channels: Total number of channels.
        channel_groups: Dictionary defining groups.

    Returns:
        List of lists containing channel indices and list of group names.
    """
    if not channel_groups:
        return [list(range(total_channels))]
    group_channels = [list(group) for group in channel_groups.values()]
    group_names = [f"Group {str(group_id)}" for group_id in channel_groups.keys()]
    return group_channels, group_names

def set_axis_style(ax, labels, position=None):
    """Set the style of axis.

    设置坐标轴样式

    Args:
        ax: Matplotlib Axes object.
        labels: Axis labels.
        position: Optional tick positions.
    """
    ax.get_xaxis().set_tick_params(direction='out')
    ax.xaxis.set_ticks_position('bottom')
    if position is None:
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xlim(0.25, len(labels) + 0.75)
    else:
        ax.set_xticks(position)
        ax.set_xlim(1.5 * position[0] - 0.5 * position[1], 1.5 * position[-1] - 0.5 * position[-2])
    ax.set_xticklabels(labels)


@apply_aliases
class SimpleVisual(object):
    """Matplotlib visualizer wrapper.

    Matplotlib可视化器包装类 - 封装了常用绘图操作

    Attributes:
        save_path: Directory to save plots.
        use_tex: TeX usage mode ('ch-en' for Chinese-English mix).
        font_size: Global font size.
        font_path: Path to the font file.
        default_colors: List of default colors for plotting.
    """

    def __init__(self,
                 save_path: str,
                 use_tex: str = 'ch-en',
                 font_size: int = 12,
                 font_file: str = 'TNW_SIMSUN.TTF'):
        """Initialize the visualizer.

        初始化可视化器

        Args:
            save_path: Directory configuration or path string for saving plots.
            use_tex: Text rendering mode, 'ch-en' for mixed Chinese/English. Defaults to 'ch-en'.
            font_size: Global font size. Defaults to 12.
            font_file: Font filename located in `utils/font/`. Defaults to 'TNW_SIMSUN.TTF'.
        """
        self.use_tex = use_tex  # 中英混排/渲染模式
        self.font_size = font_size  # 全局字体大小
        self.font_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'font', font_file)  # 字体文件绝对路径
        self.default_setup(self.font_size, self.font_path, self.use_tex)
        self.save_path = save_path if isinstance(save_path, str) else os.path.join(save_path)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        
        self.default_colors = DEFAULT_COLORS.copy()
        
    @staticmethod
    def default_setup(font_size: int = 16, font_path: str = None, use_tex: str = 'ch-en'):
        """Configure global matplotlib styles.

        配置matplotlib全局样式

        Args:
            font_size: Global font size. Defaults to 16.
            font_path: Path to font file. If None, uses default SimSun font.
            use_tex: Text rendering mode ('ch-en' for mixed Chinese/English). Defaults to 'ch-en'.
        """
        font_path = default(font_path,
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'font', 'TNW_SIMSUN.TTF'))
        config = {
            "font.family": 'serif',
            "font.size": font_size,
            "mathtext.fontset": 'stix',
            "font.serif": ['Times New Roman'],
            "figure.constrained_layout.use": True,  # solve the problem that text is covered by the other text
            "figure.dpi": 300,
            # "figure.figsize": 300,
            "axes.titlesize": font_size,
            "axes.labelsize": font_size,
            # "axes.linewidth ": 1.0,
            "axes.unicode_minus": False,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "lines.linewidth": 3.0,
        }

        
        if 'ch' in use_tex.lower():
            ########################中英文混合方案一：采用中英文混合字体################################
            #  https://zhuanlan.zhihu.com/p/501395717
            # 使用简单，但是无法显示公式中的中文字符
            # 字体加载

            try:
                font_manager.fontManager.addfont(font_path)
                prop = font_manager.FontProperties(fname=font_path)
                # 字体设置
                config['font.family'] = 'sans-serif'  # 使用字体中的无衬线体
                config['font.sans-serif'] = prop.get_name()  # 根据名称设置字体
            except:
                prop = font_manager.FontProperties()

            ########################中英文混合方案二：主要为中文，而英文放入latex公式################################
            # #  https://zhuanlan.zhihu.com/p/118601703
            # # 使用内置tex,在使用英文时需要设置在公式中，且由于公式默认斜体，则正体需要使用\mathrm{text}

            # ########################中英文混合方案三：调用xelatex################################
            # #  https://zhuanlan.zhihu.com/p/118601703
            # # 外部的tex渲染
            # matplotlib.use("pgf")
            # pgf_config = {
            #     "font.family": 'serif',
            #     "font.size": 20,
            #     "pgf.rcfonts": False,
            #     "text.usetex": True,
            #     "pgf.preamble": [
            #         r"\usepackage{unicode-math}",
            #         # r"\setmathfont{XITS Math}",
            #         # 这里注释掉了公式的XITS字体，可以自行修改
            #         r"\setmainfont{Times New Roman}",
            #         r"\usepackage{xeCJK}",
            #         r"\xeCJKsetup{CJKmath=true}",
            #         r"\setCJKmainfont{SimSun}",
            #     ],
            # }
            # rcParams.update(pgf_config)

            rcParams.update(config)



    def plot_scatter(self,
                     fig,
                     axs,
                     x,
                     y,
                     title=None,
                     axis_log=None,
                     xylabels=None,
                     **kwargs):
        """Plot the scatter of x and y.

        绘制x和y的散点图

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            x: X-axis data.
            y: Y-axis data.
            title: Plot title.
            axis_log: Tuple (log_x, log_y) indicating logarithmic scaling.
            xylabels: Tuple (xlabel, ylabel).
            **kwargs: Additional keyword arguments passed to scatter.

        Returns:
            Tuple of (fig, axs).
        """
        # sbn.set(color_codes=True)

        if title is None:
            title = 'scatter plot'
        if axis_log is None:
            axis_log = (False, False)
        if xylabels is None:
            xylabels = ('x', 'y')

        axs.scatter(np.arange(x.shape[0]), x, marker='*', **kwargs)
        axs.scatter(np.arange(y.shape[0]), y, marker='.', **kwargs)

        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()

        axs.grid(True)  # 添加网格
        set_safe_legend(axs, loc="best")
        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.tick_params('both')
        axs.set_title(title)
        return fig, axs

    def plot_curve(self,
                   fig: plt.Figure,
                   axs: plt.Axes,
                   x,
                   y,
                   std=None,
                   std_factor=1.0,
                   y_min=None,
                   y_max=None,
                   axis_log=None,
                   xylabels=None,
                   label=None,
                   suffix=None,
                   title=None,
                   **kwargs
                   ):
        """Plot curve of x and y, optional with std.

        绘制x和y的曲线，可选带标准差

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            x: X-axis data.
            y: Y-axis data.
            std: Standard deviation data for error bands.
            std_factor: Factor to scale standard deviation. Defaults to 1.0.
            y_min: Minimum y values for error band.
            y_max: Maximum y values for error band.
            axis_log: Tuple (log_x, log_y) indicating logarithmic scaling.
            xylabels: Tuple (xlabel, ylabel).
            label: Legend label for the curve.
            suffix: Suffix for the error band label.
            title: Plot title.
            **kwargs: Additional keyword arguments passed to plot.

        Returns:
            Tuple of (fig, axs).
        """

        label = default(label, 'curve')
        title = default(title, 'curve plot')
        axis_log = default(axis_log, (False, False))
        xylabels = default(xylabels, ('x', 'y'))
        suffix = default(suffix, 'error')

        axs.plot(x, y, label=label, **kwargs)
        if std is not None:
            std = std * std_factor
            y_min = default(y_min, y - std)
            y_max = default(y_max, y + std)
            axs.fill_between(x, y_min.squeeze(), y_max.squeeze(), alpha=0.2, label=label + '_' + suffix, **kwargs)

        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()

        axs.grid(True)  # 添加网格
        axs.legend(loc="best")
        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.tick_params('both')
        axs.set_title(title)
        return fig, axs

    def plot_bar(self,
                 fig: plt.Figure,
                 axs: plt.Axes,
                 data: np.ndarray,
                 std=None,
                 title=None,
                 xylabels=None,
                 xticks=None,
                 legends=None,
                 axis_log=None,
                 bag_width=1.0,
                 std_factor=1.0,
                 colors_map=None,
                 set_xticks=True,
                 **kwargs):
        """Plot bar chart with optional error bars.

        绘制条形图（可选误差棒）

        Args:
            fig: Target Figure.
            axs: Target Axes.
            data: Data array, can be [n_bar], [n_bag, n_bar], or [n_sample, n_bag, n_bar].
            std: Standard deviation, same shape or broadcastable. Default None.
            title: Plot title.
            xylabels: Tuple (xlabel, ylabel).
            xticks: X-axis tick labels.
            legends: Legend labels.
            axis_log: Tuple (log_x, log_y).
            bag_width: Relative width scaling for each group of bars.
            std_factor: Error bar scaling factor.
            colors_map: List of colors, defaults to tab10.
            set_xticks: Whether to set categorical ticks.
            **kwargs: Additional arguments passed to `bar()`/`errorbar()`.

        Returns:
            Tuple of (fig, axs).

        Raises:
            ValueError: If data shape is not supported.
        """

        xylabels = default(xylabels, ("x", "y"))
        axis_log = default(axis_log, (False, False))

        # draw the box of data.
        data = tensor2numpy(data)
        colors_map = default(colors_map, plt.get_cmap('tab10').colors)

        if len(data.shape) == 1:
            data = data[:, None]

        if len(data.shape) == 2:
            n_bar = data.shape[-1]  # 每组条目个数
            n_bag = data.shape[-2]  # 组数
            data_avg = data  # 已是聚合后的均值
            data_std = default(std, None)  # 无样本维度则默认不绘制误差棒
        elif len(data.shape) == 3:
            n_bar = data.shape[-1]  # 每组条目个数
            n_bag = data.shape[-2]  # 组数
            data_avg = data.mean(axis=0)  # 样本维度聚合后的均值 [n_bag, n_bar]
            data_std = default(std, data.std(axis=0))  # 标准差 [n_bag, n_bar]
        else:
            raise ValueError('The data shape is not supported!')

        if n_bag == 1:
            positions = np.arange(1, n_bar + 1)  # 条形中心位置（单组）
            pticks = positions  # 对应的刻度位置
            xticks = default(xticks, np.arange(1, n_bar + 1))  # 刻度文本
        else:
            p = (np.linspace(0, 1, n_bar + 2) - 0.5) * bag_width  # 每组内部条的相对偏移
            positions = np.hstack([p[1:-1] + 0.5 + i for i in range(n_bag)]) * n_bar  # 展平后的中心位置
            pticks = positions[(n_bar - 1) // 2::n_bar] + np.mod(n_bag / 2, 1)  # 每组刻度位置
            xticks = default(xticks, np.arange(1, n_bag + 1))  # 组刻度文本

        bars = axs.bar(positions,
                       data_avg.reshape(-1),
                       width=bag_width * 0.6,
                       color=colors_map,
                       **kwargs)

        if data_std is not None:
            errs = axs.errorbar(positions,
                                data_avg.reshape(-1),
                                yerr=data_std.reshape(-1) * std_factor,
                                fmt='o',
                                color='black',
                                ecolor='black',
                                capsize=4,
                                capthick=1,
                                **kwargs)

        for i in range(n_bar):
            for j in range(n_bag):
                bars[i + j * n_bar].set_facecolor(colors_map[i % len(colors_map)])  # bar color
                # parts[i + j * n_bar].set_edgecolor('k')  # bar edge
                bars[i + j * n_bar].set_alpha(0.9)

        if legends is not None:
            axs.legend(legends)

        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.set_title(title)
        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()
        axs.grid()
        if set_xticks:
            set_axis_style(axs, xticks, pticks)
        return fig, axs

    def plot_box(self,
                 fig,
                 axs,
                 data,
                 title=None,
                 legends=None,
                 xylabels=None,
                 xticks=None,
                 axis_log=None,
                 bag_width=1.0,
                 colors_map=None,
                 set_xticks=False,
                 **kwargs):

        """Plot box plot (groupable).

        绘制箱线图（可分组）

        Args:
            fig: Target Figure.
            axs: Target Axes.
            data: Data array, shape [n_sample, n_box] or [n_sample, n_bag, n_box].
            title: Plot title.
            legends: Legend labels.
            xylabels: Tuple (xlabel, ylabel).
            xticks: X-axis tick labels.
            axis_log: Tuple (log_x, log_y).
            bag_width: Relative width for each group of boxes.
            colors_map: List of colors.
            set_xticks: Whether to set categorical ticks.
            **kwargs: Additional arguments passed to `boxplot()`.

        Returns:
            Tuple of (fig, axs).
        """

        xylabels = default(xylabels, ("x", "y"))
        axis_log = default(axis_log, (False, False))

        # draw the box of data.
        data = tensor2numpy(data)
        n_box = data.shape[-1]  # 每组有 n_box 个箱体
        colors_map = default(colors_map, plt.get_cmap('tab10').colors)

        if len(data.shape) == 2:
            positions = np.arange(n_box) + 1  # 单组箱体中心
            n_bag = 1  # 仅一组
            pticks = positions  # 刻度位置
            xticks = default(xticks, np.arange(1, n_box + 1))  # 刻度文本
        else:
            n_bag = data.shape[-2]  # 有 n_bag 组箱体
            p = (np.linspace(0, 1, n_box + 2) - 0.5) * bag_width  # 组内箱体偏移
            positions = np.hstack([p[1:-1] + 0.5 + i for i in range(n_bag)]) * n_box  # 展平后的中心位置
            pticks = positions[(n_box - 1) // 2::n_box] + np.mod(n_bag / 2, 1)  # 每组刻度位置
            xticks = default(xticks, np.arange(1, n_bag + 1))  # 组刻度文本
        # parts = ax.boxplot(data.reshape(data.shape[0], -1), widths=0.5 * bag_width, positions=positions, vert=True,
        #                    patch_artist=True, )
        parts = axs.boxplot(data.reshape(data.shape[0], -1),
                            widths=0.5 * bag_width, positions=positions,
                            orientation='vertical', patch_artist=True, showfliers=False,
                            showmeans=True, meanprops=dict(marker='v', markeredgecolor='white', color='white'),
                            medianprops=dict(markeredgecolor='black', color='black'))

        if legends is not None:
            axs.legend(legends)

        for i in range(n_box):
            for j in range(n_bag):
                parts['boxes'][i + j * n_box].set_facecolor(colors_map[i % len(colors_map)])  # box color
                parts['boxes'][i + j * n_box].set_edgecolor('k')  # box edge
                parts['boxes'][i + j * n_box].set_alpha(0.9)

        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.set_title(title)
        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()
        axs.grid()
        if set_xticks:
            set_axis_style(axs, xticks, pticks)
        return fig, axs

    def plot_violin(self,
                    fig,
                    axs,
                    data,
                    title=None,
                    legends=None,
                    xylabels=None,
                    axis_log=None,
                    xticks=None,
                    bag_width=1.0,
                    colors_map=None,
                    **kwargs):
        """Plot violin plot (groupable).

        绘制小提琴图（可分组）

        Args:
            fig: Target Figure.
            axs: Target Axes.
            data: Data array, shape [n_sample, n_box] or [n_sample, n_bag, n_box].
            title: Plot title.
            legends: Legend labels.
            xylabels: Tuple (xlabel, ylabel).
            axis_log: Tuple (log_x, log_y).
            xticks: X-axis tick labels.
            bag_width: Relative width for each group of violins.
            colors_map: List of colors.
            **kwargs: Additional arguments passed to `violinplot()`.

        Returns:
            Tuple of (fig, axs).
        """

        xylabels = default(xylabels, ("x", "y"))
        axis_log = default(axis_log, (False, False))

        data = tensor2numpy(data)
        n_vin = data.shape[-1]  # 每组小提琴个数
        colors_map = default(colors_map, plt.get_cmap('tab10').colors)
        # colors_map = ['#E4DACE', '#E5BB4B', '#498EAF', '#631F16']

        if len(data.shape) == 2:
            positions = np.arange(n_vin) + 1  # 单组中心位置
            n_bag = 1  # 单组
            pticks = positions  # 刻度位置
            xticks = default(xticks, np.arange(1, n_vin + 1))  # 刻度文本
        else:
            n_bag = data.shape[-2]  # 多组
            p = (np.linspace(0, 1, n_vin + 2) - 0.5) * bag_width  # 组内偏移
            positions = np.hstack([p[1:-1] + 0.5 + i for i in range(n_bag)]) * n_vin  # 展平位置
            x_pos = np.arange(n_bag) * n_vin + n_vin / 2  # 每组中心
            pticks = positions[(n_vin - 1) // 2::n_vin] + np.mod(n_bag / 2, 1)  # 组刻度位置
            xticks = default(xticks, np.arange(1, n_bag + 1))  # 组刻度文本

        parts = axs.violinplot(data.reshape(data.shape[0], -1), widths=0.5 * bag_width, positions=positions,
                               showmeans=False, showmedians=False, showextrema=False, points=90)

        for i in range(n_vin):
            for j in range(n_bag):
                parts['bodies'][i + j * n_vin].set_facecolor(colors_map[i % len(colors_map)])  # violin color
                parts['bodies'][i + j * n_vin].set_edgecolor('k')  # violin edge
                parts['bodies'][i + j * n_vin].set_alpha(0.9)

        if legends is not None:
            axs.legend(legends)

        quartile1, medians, quartile3 = np.percentile(data.reshape(data.shape[0], -1), [25, 50, 75], axis=0)
        whiskers = np.array([
            adjacent_values(sorted_array, q1, q3)
            for sorted_array, q1, q3 in zip(data.reshape(data.shape[0], -1), quartile1, quartile3)])
        whiskers_min, whiskers_max = whiskers[:, 0], whiskers[:, 1]

        axs.scatter(positions, medians, marker='o', color='white', s=5, zorder=3)
        axs.vlines(positions, quartile1, quartile3, color='black', linestyle='-', lw=5)
        # ax.vlines(positions, whiskers_min, whiskers_max, color='black', linestyle='-', lw=1)

        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.set_title(title)
        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()
        axs.grid()
        set_axis_style(axs, xticks, pticks)
        return fig, axs

    def plot_radar(self,
                   fig: plt.Figure,
                   axs: Optional[plt.Axes],
                   data: Union[List[float], List[List[float]], np.ndarray],
                   labels: List[str],
                   title: str = "Radar Chart",
                   legends: Optional[List[str]] = None,
                   colors_map: Optional[List] = None,
                   fill_alpha: float = 0.25,
                   **kwargs):
        """Plot a Radar Chart.

        绘制雷达图 (Radar Chart)

        Args:
            fig: Matplotlib figure object.
            axs: Axes object (if None, a new polar axes will be created).
            data: Data to plot. Can be a single list/array or list of lists/arrays for multiple series.
                  Each series represents values for the given labels.
            labels: List of category names (dimensions).
            title: Chart title.
            legends: List of names for each data series.
            colors_map: List of colors for each series.
            fill_alpha: Transparency for the filled area.
            **kwargs: Additional arguments passed to plot.

        Returns:
            Tuple of (fig, axs).

        Raises:
            ValueError: If number of labels does not match number of variables in data.
        """
        data = tensor2numpy(data)
        if isinstance(data, list):
            data = np.array(data)
            
        # Ensure data is 2D: [n_series, n_variables]
        if data.ndim == 1:
            data = data[None, :]
            
        n_series, n_vars = data.shape
        
        if len(labels) != n_vars:
            raise ValueError(f"Number of labels ({len(labels)}) must match number of variables ({n_vars})")

        # Compute angle for each axis
        angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
        
        # Close the loop
        data = np.concatenate((data, data[:, [0]]), axis=1)
        angles += angles[:1]
        
        # Create polar axes if not provided
        if axs is None:
            axs = fig.add_subplot(111, polar=True)
            
        # Draw one axe per variable + add labels
        # axs.set_theta_offset(np.pi / 2) # This might not be available on all Axes classes or versions, try simple property
        try:
            axs.set_theta_offset(np.pi / 2)
            axs.set_theta_direction(-1)
        except AttributeError:
            pass # Some custom axes might not support this
        
        axs.set_xticks(angles[:-1])
        axs.set_xticklabels(labels)
        
        # Draw ylabels
        # axs.set_rlabel_position(0)
        
        colors_map = default(colors_map, self.default_colors)
        legends = default(legends, [f"Series {i+1}" for i in range(n_series)])

        # Plot data
        for i in range(n_series):
            color = colors_map[i % len(colors_map)]
            axs.plot(angles, data[i], color=color, linewidth=2, linestyle='solid', label=legends[i], **kwargs)
            axs.fill(angles, data[i], color=color, alpha=fill_alpha)

        axs.set_title(title, y=1.1)
        
        if legends is not None:
             axs.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
             
        return fig, axs


    def plot_confusion_matrix(
            self,
            fig,
            axs,
            real: np.ndarray,
            pred: np.ndarray,
            labels: Optional[List[str]] = None,
            title: str = "Confusion Matrix",
            cmap: str = "Blues",
            relative: bool = True,

    ):
        """Plot the confusion matrix.

        绘制混淆矩阵

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            real: Ground truth labels.
            pred: Predicted labels.
            labels: List of label names.
            title: Plot title.
            cmap: Colormap name. Defaults to "Blues".
            relative: Whether to show relative frequencies (percentages). Defaults to True.

        Returns:
            Tuple of (fig, axs).
        """
        real = tensor2numpy(real)
        pred = tensor2numpy(pred)
        cm = confusion_matrix(real, pred)

        cmap = default(plt.get_cmap(cmap), plt.get_cmap('Blues'))
        labels = default(labels, np.arange(cm.shape[0]))

        # 计算百分比
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] if relative else cm

        # 绘制热力图
        sbn.heatmap(
            cm_percent,
            annot=True,
            fmt='.2%',
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            ax=axs,
        )

        axs.set_title(title)
        axs.set_xlabel('Predicted Label')
        axs.set_ylabel('True Label')

        axs.set_xticks(np.arange(len(labels)) + 0.5, labels, rotation=90)
        axs.set_yticks(np.arange(len(labels)) + 0.5, labels)

        return fig, axs

    def plot_roc(
            self,
            fig: plt.Figure,
            axs: plt.Axes,
            real: np.ndarray,
            prob: np.ndarray,
            cmap: str = None,
            title: str = "ROC Curve",
    ):
        """Plot the Receiver Operating Characteristic (ROC) curve.

        绘制ROC曲线

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            real: Ground truth labels.
            prob: Predicted probabilities.
            cmap: Colormap or list of colors.
            title: Plot title.

        Returns:
            Tuple of (fig, axs).
        """
        real = tensor2numpy(real)
        prob = tensor2numpy(prob)

        colors = default(cmap, sbn.color_palette("husl", 8))
        # 处理多分类情况
        if real.max() > 1 and prob.shape[1] > 2:
            for i in range(prob.shape[1]):
                fpr, tpr, _ = roc_curve(real == i, prob[:, i])
                roc_auc = auc(fpr, tpr)
                axs.plot(
                    fpr, tpr,
                    label=f'Class {i} (AUC = {roc_auc:.2f})',
                    color=colors[i % len(colors)]
                )
        else:
            # 二分类情况
            if prob.ndim > 1:
                prob = prob[:, 1]
            fpr, tpr, _ = roc_curve(real, prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(
                fpr, tpr,
                label=f'ROC (AUC = {roc_auc:.2f})',
                color=colors[0]
            )

        axs.plot([0, 1], [0, 1], 'k--')
        axs.set_xlim([0.0, 1.0])
        axs.set_ylim([0.0, 1.05])
        axs.set_xlabel('False Positive Rate')
        axs.set_ylabel('True Positive Rate')
        axs.set_title(title)
        axs.legend(loc="lower right")
        axs.grid(True)

        return fig, axs

    def plot_prc(
            self,
            fig: plt.Figure,
            axs: plt.Axes,
            real: np.ndarray,
            prob: np.ndarray,
            cmap: str = None,
            title: str = "Precision-Recall Curve",
    ):
        """Plot Precision-Recall Curve.

        绘制PR曲线

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            real: Ground truth labels.
            prob: Predicted probabilities.
            cmap: Colormap or list of colors.
            title: Plot title.

        Returns:
            Tuple of (fig, axs).
        """

        prob = tensor2numpy(prob)
        real = tensor2numpy(real)
        colors = default(cmap, sbn.color_palette("husl", 8))

        if prob.ndim > 1 and prob.shape[1] > 2:
            # 多分类情况
            for i in range(prob.shape[1]):
                precision, recall, _ = precision_recall_curve(real == i, prob[:, i])
                ap = average_precision_score(real == i, prob[:, i])
                axs.plot(
                    recall, precision,
                    label=f'Class {i} (AP = {ap:.2f})',
                    color=colors[i % len(colors)]
                )
        else:
            # 二分类情况
            if prob.ndim > 1:
                prob = prob[:, 1]
            precision, recall, _ = precision_recall_curve(real, prob)
            ap = average_precision_score(real, prob)
            axs.plot(
                recall, precision,
                label=f'PR (AP = {ap:.2f})',
                color=colors[0]
            )

        axs.set_xlabel('Recall')
        axs.set_ylabel('Precision')
        axs.set_title(title)
        axs.legend(loc='lower left')
        axs.grid(True)

        return fig, axs


    def plot_embedding(self,
                       fig: plt.Figure,
                       axs: plt.Axes,
                       origin_data: np.array,
                       origin_labels: np.array,
                       compare_data: np.array=None,
                       compare_labels: np.array=None,
                       if_class: bool=True,
                       colors_map: str = None,
                       xylabels: tuple = None,
                       title: str="Embedding",
                       ):
        """Plot the embedding of data.

        绘制数据的嵌入可视化图

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            origin_data: Original data coordinates.
            origin_labels: Labels for original data.
            compare_data: Comparison data coordinates.
            compare_labels: Labels for comparison data.
            if_class: Whether the task is classification (True) or regression (False).
            colors_map: Colormap name.
            xylabels: Tuple (xlabel, ylabel).
            title: Plot title.

        Returns:
            Tuple of (fig, axs).
        """

        origin_data = tensor2numpy(origin_data)
        origin_labels = tensor2numpy(origin_labels)
        compare_data = tensor2numpy(compare_data)
        compare_labels = tensor2numpy(compare_labels)

        sample_c = origin_data.shape[0]

        # 坐标缩放到[0,1]区间
        all_data = np.vstack((origin_data, compare_data)) if compare_data is not None else origin_data

        x_min, x_max = np.min(all_data, axis=0), np.max(all_data, axis=0)
        standard_data = (all_data - x_min) / (x_max - x_min)
        standard_labels = np.hstack((origin_labels, compare_labels)) if compare_data is not None else origin_labels
        # 可视化

        if if_class:
            num_class = int(np.max(origin_labels) + 1)
            cmap = default(colors_map, "Paired")
            draw_data = axs.scatter(standard_data[:sample_c, 0], standard_data[:sample_c, 1],
                                    c=1 + origin_labels, marker="o", s=100, edgecolors='face',
                                    alpha=1.0, linewidths=3.0, cmap=cmap, label="Train")
            # plt.plot()
            # fig.set_clim(1, num_class + 1)
            if compare_data is not None:
                # Use 'x' marker instead of '+' to avoid edgecolor warning for unfilled markers
                draw_data = axs.scatter(standard_data[sample_c:, 0], standard_data[sample_c:, 1],
                                        c=1 + compare_labels, marker="x", s=200,
                                        alpha=1.0, linewidths=3.0, cmap=cmap, label="Test")
            cb = fig.colorbar(draw_data, ax=axs)
            cb.update_ticks()
            draw_data.set_clim(int(min(standard_labels)), int(max(standard_labels)))
            cb.ax.set_title('classes', loc='center')
                # fig.set_clim(1, num_class + 1)

        else:
            cmap = default(colors_map, "RdYlBu")
            draw_data = axs.scatter(standard_data[:sample_c, 0], standard_data[:sample_c, 1],
                                    c=origin_labels[:sample_c], marker="o", s=100, edgecolors='face',
                                    alpha=1.0, linewidths=3.0, cmap=cmap, label="Train")
            # plt.clim(0, 1)
            if compare_data is not None:
                # Use 'x' marker instead of '+' to avoid edgecolor warning for unfilled markers
                draw_data = axs.scatter(standard_data[sample_c:, 0], standard_data[sample_c:, 1],
                                        c=compare_labels, marker="x", s=200,
                                        alpha=1.0, linewidths=3.0, cmap=cmap, label="Test")
            cb = fig.colorbar(draw_data, ax=axs)
            cb.update_ticks()
            draw_data.set_clim(standard_labels.min(), standard_labels.max())
            cb.ax.set_title('regression', loc='center')

        xylabels = default(xylabels, ("x", "y"))
        axs.grid(True)  # 添加网格
        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.tick_params('both')
        axs.set_title(title)
        # axs.set_xlim(xlim[0], xlim[1])
        return fig, axs



    def plot_error(self,
                   fig,
                   axs,
                   error,
                   error_ratio=0.05,
                   bins=10,
                   title=None,
                   rel_error=False,
                   xylabels=None,
                   xlim=None,
                   **kwargs):
        """Plot the distribution of errors.

        绘制误差分布图

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            error: Error data array.
            error_ratio: Threshold ratio for calculating accuracy percentage.
            bins: Number of bins for histogram.
            title: Plot title.
            rel_error: Whether the error is relative (percentage).
            xylabels: Tuple (xlabel, ylabel).
            xlim: Tuple (min, max) for x-axis.
            **kwargs: Additional arguments passed to distplot.

        Returns:
            Tuple of (fig, axs).
        """

        xylabels = default(xylabels, ('predicted error / %', 'distribution density'))

        if rel_error:
            error = pd.DataFrame(error) * 100  # 转换格式
            acc = (np.abs(np.array(error)) < error_ratio * 100).sum() / error.shape[0]
        else:
            error = pd.DataFrame(error)
            acc = (np.abs(np.array(error)) < error_ratio).sum() / error.shape[0]

        delta_xlim = 0.05 * np.array(error.max() - error.min())
        xlim = default(xlim, [np.array(error).min() - delta_xlim, np.array(error).max() + delta_xlim])

        # 绘制针对单变量的分布图 (使用 histplot 替代已废弃的 distplot)
        sbn.histplot(error, bins=bins, stat='density', kde=False,
                     color="steelblue", edgecolor="white",
                     ax=axs,
                     **kwargs)
        
        # 叠加正态分布拟合曲线
        error_arr = np.array(error).flatten()
        mu, std = stats.norm.fit(error_arr)
        x_fit = np.linspace(error_arr.min(), error_arr.max(), 100)
        y_fit = stats.norm.pdf(x_fit, mu, std)
        axs.plot(x_fit, y_fit, color="firebrick", lw=3, label=f'Normal fit (μ={mu:.3f}, σ={std:.3f})')
        # plt.xlim([-1, 1])
        if title is None:
            if rel_error:
                title = 'mean error <= {:.2f}% \n percentage is {:.2f}%'.format(error_ratio * 100, acc * 100)
            else:
                title = 'mean error <= {:.2f} \n percentage is {:.2f}%'.format(error_ratio, acc * 100)

        axs.grid(True)  # 添加网格
        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.tick_params('both')
        axs.set_title(title)
        axs.set_xlim(xlim[0], xlim[1])
        return fig, axs

    def plot_regression(self,
                        fig,
                        axs,
                        real,
                        pred,
                        error_ratio=0.05,
                        title=None,
                        axis_log=None,
                        min_max=(None, None),
                        xylabels=None):
        """Plot regression scatter plot of real vs predicted values.

        绘制真实值与预测值的回归散点图

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            real: Real values.
            pred: Predicted values.
            error_ratio: Error ratio for confidence band.
            title: Plot title.
            axis_log: Tuple (log_x, log_y).
            min_max: Tuple (min_val, max_val) for axes limits.
            xylabels: Tuple (xlabel, ylabel).

        Returns:
            Tuple of (fig, axs).
        """
        # sbn.set(color_codes=True)
        xylabels = default(xylabels, ('true value', 'pred value'))
        axis_log = default(axis_log, (False, False))

        real = tensor2numpy(real)
        pred = tensor2numpy(pred)

        max_value = default(min_max[1], max(real))  # math.ceil(max(true)/100)*100
        min_value = default(min_max[0], min(real))  # math.floor(min(true)/100)*100
        split_value = np.linspace(min_value, max_value, 11)

        split_dict = {}
        split_label = np.zeros(len(real), np.int32)
        for i in range(len(split_value)):
            split_dict[i] = str(split_value[i])
            index = real >= split_value[i]
            split_label[index] = i + 1

        axs.scatter(real, pred, marker='.', color='firebrick', linewidth=2.0)
        axs.plot([min_value, max_value], [min_value, max_value], '-', color='steelblue', linewidth=5.0)
        # 在两个曲线之间填充颜色
        axs.fill_between([min_value, max_value], [(1 - error_ratio) * min_value, (1 - error_ratio) * max_value],
                         [((1 + error_ratio)) * min_value, ((1 + error_ratio)) * max_value],
                         alpha=0.2, color='steelblue')

        if axis_log[0]:
            axs.semilogx()
        if axis_log[1]:
            axs.semilogy()

        axs.set_xlim((min_value, max_value))
        # axs.set_ylim((min_value, max_value))
        axs.grid(True)  # 添加网格
        axs.set_xlabel(xylabels[0])
        axs.set_ylabel(xylabels[1])
        axs.tick_params('both')
        axs.set_title(title)
        axs.legend(['真实-预测', 'y=x', '±{:.2f}%'.format(error_ratio * 100)])

        return fig, axs

    @alias('plot_signal')
    def plot_fields_1D(self,
                       fig,
                       axs,
                       real,
                       pred,
                       coord=None,
                       marks=None,
                       lines=None,
                       titles=None,
                       xylabels=None,
                       cmin_max=None,
                       fmin_max=None,
                       legends=None,
                       show_channel=None,
                       field_names=None,
                       draw_error=True,
                       swap_axis=False,
                       **kwargs
                       ):
        """Plot 1D physics fields (signals) of real and predicted data.

        绘制真实和预测数据的1D物理场（信号）

        Args:
            fig: Matplotlib figure object.
            axs: Matplotlib axes object.
            real: Real field data.
            pred: Predicted field data.
            coord: Coordinate array (x-axis).
            marks: List of line styles.
            lines: List of line widths.
            titles: List of titles for subplots.
            xylabels: Tuple (xlabel, ylabel).
            cmin_max: Tuple (min, max) for coordinate axis.
            fmin_max: Tuple (min, max) for field value axis.
            legends: List of legend labels.
            show_channel: Indices of channels to plot.
            field_names: Names of fields.
            draw_error: Whether to plot error.
            swap_axis: Whether to swap x and y axes.
            **kwargs: Additional arguments passed to plot.

        Returns:
            Tuple of (fig, axs).
        """
        real = tensor2numpy(real)
        pred = tensor2numpy(pred)
        coord = tensor2numpy(coord)

        if xylabels is None:
            xylabels = ('x', 'fields')


        if isinstance(axs, plt.Axes):
            axs = np.array([[axs, ]])

        if len(axs.shape) == 1:
            if real.shape[-1] == 1:
                axs = axs[None, :]
            else:
                axs = axs[:, None]

        if show_channel is None:
            show_channel = np.arange(real.shape[-1])

        marks = default(marks, ['-', '--', '-'] * len(show_channel))
        lines = default(lines, [2, 2, 2] * len(show_channel))

        if legends is None:
            if pred is not None:
                legends = ['true', 'pred', 'error']
            else:
                legends = ['true', ]

        if titles is None:
            titles = ['', 'error-']

        field_names = default(field_names, ['field ' + str(i + 1) for i in show_channel])
        if isinstance(field_names, str):
            field_names = [field_names for i in show_channel]

        if coord is None:
            coord = np.arange(real.shape[0])

        if fmin_max is None:
            faxis = tuple(range(len(real.shape) - 1))
            delta_f = 0.05 * (real.max(axis=faxis) - real.min(axis=faxis))
            fmin, fmax = real.min(axis=faxis) - delta_f, real.max(axis=faxis) + delta_f
        else:
            fmin, fmax = fmin_max[0], fmin_max[1]

        if cmin_max is None:
            delta_c = 0.05 * (coord.max() - coord.min())
            cmin, cmax = coord.min() - delta_c, coord.max() + delta_c
        else:
            cmin, cmax = cmin_max[0], cmin_max[1]
            
        for i in range(len(show_channel)):

            fi = show_channel[i]

            axs[i][0].cla()
            if pred is None:
                ff = [real[..., fi], ]
                if swap_axis:
                    axs[0][i].plot(ff[0], coord,
                                   color='steelblue', linewidth=lines[0], linestyle=marks[0],
                                   label=legends[0], **kwargs)
                else:
                    axs[i][0].plot(coord, ff[0],
                                   color='steelblue', linewidth=lines[1], linestyle=marks[0],
                                   label=legends[0], **kwargs)
            else:
                ff = [real[..., fi], pred[..., fi], real[..., fi] - pred[..., fi]]
                if swap_axis:
                    axs[i][0].plot(ff[0], coord,
                                   color='steelblue', linewidth=lines[0], linestyle=marks[0],
                                   label=legends[0], **kwargs)
                    axs[i][0].plot(ff[1], coord,
                                   color='firebrick', linewidth=lines[1], linestyle=marks[1],
                                   label=legends[1], **kwargs)
                else:
                    axs[i][0].plot(coord, ff[0],
                                   color='steelblue', linewidth=lines[0], linestyle=marks[0],
                                   label=legends[0], **kwargs)
                    axs[i][0].plot(coord, ff[1],
                                   color='firebrick', linewidth=lines[1], linestyle=marks[1],
                                   label=legends[1], **kwargs)
                    
                if draw_error:
                    axs[i][1].plot(coord, ff[2],
                                   color='forestgreen', linewidth=lines[2], linestyle=marks[2],
                                   label=legends[2], **kwargs)

            axs[i][0].set_ylim(fmin[i], fmax[i]) if not swap_axis else axs[i][0].set_xlim(fmin[i], fmax[i])
            axs[i][0].set_xlim(cmin, cmax) if not swap_axis else axs[i][0].set_ylim(cmin, cmax)

            for j in range(2):
                axs[i][j].legend(loc="best")
                axs[i][j].tick_params('both')
                axs[i][j].set_xlabel(xylabels[0]) if not swap_axis else axs[i][j].set_ylabel(xylabels[0])
                axs[i][j].set_ylabel(field_names[i] + " " + xylabels[1]) if not swap_axis else axs[i][j].set_xlabel(xylabels[1])
                axs[i][j].set_title(titles[j] + field_names[i])
                if not draw_error:
                    break

        return fig, axs

    def plot_groups(self,
                    fig: plt.Figure,
                    axs: np.ndarray,
                    series: np.ndarray,
                    series_compare: np.ndarray = None,
                    coord: Optional[np.ndarray] = None,
                    coord_area: Optional[Tuple[float, float, float]] = None,
                    channel_groups: Optional[dict] = None,
                    channel_names: Optional[List[str]] = None,
                    groups_names: Optional[List[str]] = None,
                    draw_error: bool = True,
                    legends: Optional[List[str]] = None,
                    xylabels: Optional[Tuple[str, str]] = None,
                    cmaps: Optional[List[str]] = None,
                    lines: Optional[List[int]] = None,
                    marks: Optional[List[str]] = None,
                    cmin_max: Optional[Tuple[float, float]] = None,
                    fmin_max: Optional[Tuple[float, float]] = None,
                    shared_x_axis: Optional[Union[bool, List[List[int]]]] = None,
                    ) -> Tuple[plt.Figure, np.ndarray]:
        """Plot grouped 1D time series where multiple channels can be drawn in the same subplot.

        绘制分组的1D时间序列，多个通道可以在同一个子图中绘制

        Args:
            fig: Figure to draw on.
            axs: Axes array shaped (n_groups, 1).
            series: Data array shaped (steps, channels).
            series_compare: Comparison data array shaped (steps, channels).
            coord: x-axis array shaped (steps,) or None.
            coord_area: Tuple (start, end, transition) for highlighting area.
            channel_groups: Dict mapping group_id -> list of channel indices.
            channel_names: List of channel names.
            groups_names: List of group names.
            draw_error: Whether to draw error plots.
            legends: List of legend labels.
            xylabels: Tuple (xlabel, ylabel).
            cmaps: List of colors.
            lines: List of line widths.
            marks: List of line styles.
            cmin_max: Tuple (min, max) for coordinate axis.
            fmin_max: Tuple (min, max) for value axis.
            shared_x_axis: Whether to share x-axis.

        Returns:
            Tuple of (fig, axs).

        Raises:
            ValueError: If series and series_compare shapes mismatch.
        """
        # Prepare inputs
        proc_series = tensor2numpy(series)
        proc_series_compare = tensor2numpy(series_compare)
        if len(proc_series) == 0:
            return fig, axs
        steps, channels = proc_series.shape[0], proc_series.shape[1]
        
        if series_compare is not None:
            steps_compare, channels_compare = proc_series_compare.shape[0], proc_series_compare.shape[1]
            if steps_compare != steps or channels_compare != channels:
                raise ValueError("Series and series_compare must have the same shape (steps, channels).")
    
        coord = tensor2numpy(default(coord, np.arange(steps)))

        if coord_area is not None:
            start_coord, end_coord, change_coord = coord_area if len(coord_area) == 3 else (coord_area[0], coord_area[1], None)
        else:
            start_coord, end_coord, change_coord = None, None, None

        channel_names = default(channel_names, [f"Ch {i + 1}" for i in range(channels)])
        legends = default(legends, [f"Channel {i+1}" for i in range(len(proc_series))])
        cmaps = default(cmaps, self.default_colors)
        marks = default(marks, ['-', '--', ':', '-.'])
        lines = default(lines, [2.0, 2.0, 2.0])
        groups, default_names = resolve_groups(channels, channel_groups)
        xylabels = default(xylabels, ("Time (s)", ["Value"] * len(groups)))

        # 确定共享x轴的组
        if shared_x_axis is True:
            shared_sets = [list(range(len(groups)))]
        elif isinstance(shared_x_axis, list):
            shared_sets = shared_x_axis
        else:
            shared_sets = []

        # 处理groups_names：将分组标题扩展为每个图的标题
        if groups_names is not None and shared_sets:
            expanded_names = [None] * len(groups)
            for i, s_set in enumerate(shared_sets):
                name = groups_names[i] if i < len(groups_names) else f"Group {i+1}"
                for idx in s_set:
                    expanded_names[idx] = name
            groups_names = expanded_names
        else:
            groups_names = groups_names if groups_names is not None else default_names
        
        # 根据shared_x_axis设置隐藏x轴和标题的映射
        hide_x_map = {i: False for i in range(len(groups))}
        hide_title_map = {i: False for i in range(len(groups))}
        
        # 遍历共享集合，设置绘图隐藏规则
        for s_set in shared_sets:
            if not s_set:
                continue
            bottom_idx = max(s_set)  # 共享集合的底部索引
            top_idx = min(s_set)      # 共享集合的顶部索引
            for idx in s_set:
                # 非底部的子图隐藏x轴标签
                if idx != bottom_idx:
                    hide_x_map[idx] = True
                # 非顶部的子图隐藏标题
                if idx != top_idx:
                    hide_title_map[idx] = True

        if isinstance(axs, plt.Axes): 
            axs = np.array([axs])
        if len(axs.shape) == 1:
            axs = axs[:, None]

        if len(groups) != axs.shape[0]:
            raise ValueError("Number of groups must match the number of axes rows.")

        if max([max(group) for group in groups]) >= channels:
            raise ValueError("Number of channels in each group must be less than the number of channels.")
    
        if fmin_max is None:
            all_series = proc_series if series_compare is None else np.concatenate([proc_series, proc_series_compare], axis=1)
            delta_f = 0.1 * (np.max(all_series, axis=0) - np.min(all_series, axis=0))
            all_fmin, all_fmax = all_series.min(axis=0) - delta_f, all_series.max(axis=0) + delta_f
            fmin = np.zeros(len(groups))
            fmax = np.zeros(len(groups))
            for row, ch_list in enumerate(groups):
                fmin[row], fmax[row] = all_fmin[ch_list].min(), all_fmax[ch_list].max()
        else:
            fmin, fmax = fmin_max[0], fmin_max[1]
            if len(fmin) != len(groups) or len(fmax) != len(groups):
                raise ValueError("fmin_max must have the same length as groups.")

        if cmin_max is None:
            delta_c = 0.05 * (coord.max() - coord.min())
            cmin, cmax = coord.min() - delta_c, coord.max() + delta_c
        else:
            cmin, cmax = cmin_max[0], cmin_max[1]


        # Draw
        color_id = 0 # 用于循环使用颜色
        for row, ch_list in enumerate(groups):
            # 判断是否需要显示 label（多个通道时显示，单个通道时不显示）
            show_label = len(ch_list) > 1
            for ch_id, ch in enumerate(ch_list):
                ax = axs[row][0]
                ax.plot(coord, proc_series[:, ch],
                        color=cmaps[color_id % len(cmaps)],
                        linestyle=marks[0],
                        linewidth=lines[0],
                        label=f"{'Signal'} {channel_names[ch]}" if show_label else None)
                if series_compare is not None:
                    if not np.all(np.isnan(proc_series_compare[:, ch])):
                        ax.plot(coord, proc_series_compare[:, ch],
                                color=cmaps[color_id % len(cmaps)],
                                linestyle=marks[1],
                                linewidth=lines[1],
                                label=f"{'Reference'} {channel_names[ch]}" if show_label else None)
                        if draw_error:
                            ax = axs[row][1] if len(axs.shape) > 1 else axs[row]
                            error = proc_series_compare[:, ch] - proc_series[:, ch]
                            ax.plot(coord, error,
                                    color=cmaps[color_id % len(cmaps)],
                                    linestyle=marks[2],
                                    linewidth=lines[2],
                                    label=f"{'Error'} {channel_names[ch]}" if show_label else None)

                color_id += 1
            axs[row][0].set_ylim(fmin[row], fmax[row])
            # axs[row][0].set_xlim(cmin, cmax)

            for j in range(len(axs[row])):
                ax = axs[row][j]
                ax.tick_params('both')
                if hide_x_map.get(row, False):
                    ax.set_xlabel("")
                    ax.set_xticks([])
                    ax.set_xticklabels([])
                elif row < len(axs) - 1 and shared_x_axis is not None:
                     # 如果不是最后一行，且存在 shared_x_axis（即使是断开的 group 之间的底部子图）
                     # 也隐藏 x 轴标签，只保留最底部的 x 轴标签
                     # 但保留刻度，以便区分 group
                     ax.set_xlabel("")
                else:
                    ax.set_xlabel(xylabels[0])                
                ax.set_ylabel(xylabels[1][row])
                # ax.set_ylim(fmin[row], fmax[row])
                ax.set_xlim(cmin, cmax)
                if not hide_title_map[row]:
                    ax.set_title(groups_names[row])
                ax.grid(True, alpha=0.3)

                # 采用横坐标分界线绘制控制区域
                if start_coord is not None:
                    ax.axvline(x=start_coord, color='black', linestyle='-', linewidth=1)
                if end_coord is not None:
                    ax.axvline(x=end_coord, color='black', linestyle='-', linewidth=1)
                if change_coord is not None and start_coord is not None and end_coord is not None:
                    ax.axvline(x=start_coord + change_coord, color='grey', linestyle='--', linewidth=1.5)
                    ax.axvline(x=end_coord - change_coord, color='grey', linestyle='--', linewidth=1.5)
                if start_coord is not None and end_coord is not None:
                    ax.fill_betweenx((fmin[row], fmax[row]), start_coord, end_coord, facecolor='lightgray', alpha=0.3)

        return fig, axs

    def plot_hexbin(self,
                    fig,
                    axs,
                    real_x,
                    real_y,
                    pred_x=None,
                    pred_y=None,
                    cmin_max=None,
                    fmin_max=None,
                    show_channel=None,
                    field_names=None,
                    cmaps=None,
                    titles=None,
                    xylabels=None,
                    **kwargs
                    ):
        """Plot hexbin plot of physics fields.

        绘制物理场的六边形箱图

        Args:
            fig: Matplotlib figure.
            axs: Matplotlib axes.
            real_x: Real x coordinates.
            real_y: Real y values.
            pred_x: Predicted x coordinates.
            pred_y: Predicted y values.
            cmin_max: Tuple (min, max) for coordinates.
            fmin_max: Tuple (min, max) for fields.
            show_channel: Channels to show.
            field_names: Field names.
            cmaps: Colormaps.
            titles: Subplot titles.
            xylabels: Axis labels.
            **kwargs: Additional arguments.

        Returns:
            Tuple of (fig, axs).
        """

        real_x = tensor2numpy(real_x)
        pred_x = tensor2numpy(pred_x)
        real_y = tensor2numpy(real_y)
        pred_y = tensor2numpy(pred_y)

        xylabels = default(xylabels, ('x', 'y'))
        show_channel = default(show_channel, np.arange(pred_y.shape[-1]))
        field_names = default(field_names, ['field ' + str(i + 1) for i in show_channel])
        if isinstance(field_names, str):
            field_names = [field_names for i in show_channel]

        if len(axs.shape) == 1:
            if pred_x is None:
                axs = axs[:, None]
            else:
                axs = axs[None, :]

        if fmin_max is None:
            faxis = tuple(range(len(real_y.shape) - 1))
            fmin, fmax = real_y.min(axis=faxis), real_y.max(axis=faxis)
        else:
            fmin, fmax = fmin_max[0], fmin_max[1]

        if cmin_max is None:
            caxis = tuple(range(len(real_x.shape) - 1))
            cmin, cmax = real_x.min(axis=caxis), real_x.max(axis=caxis)
        else:
            cmin, cmax = cmin_max[0], cmin_max[1]

        if titles is None:
            titles = ['truth', 'predicted', 'error']

        if cmaps is None:
            cmaps = ['RdYlBu_r', 'RdYlBu_r', 'coolwarm']

        size_channel = len(show_channel)

        if pred_x is None:
            show_width = 1
        else:
            show_width = 2

        for i in range(size_channel):
            fi = show_channel[i]
            # print(fi)
            field = axs[i][0].hexbin(real_x[:, 0], real_x[:, 1], real_y[:, fi],
                                     cmap=cmaps[0], gridsize=10, **kwargs)
            # axs[i][j].grid(zorder=0, which='both', color='grey', linewidth=1)
            axs[i][0].set_title(titles[0])
            axs[i][0].axis([cmin[0], cmax[0], cmin[1], cmax[1]])
            cb = fig.colorbar(field, ax=axs[i][0])
            cb.update_ticks()
            field.set_clim(fmin[i], fmax[i])
            cb.ax.set_title(field_names[i], loc='center')

            if pred_x is not None:
                field = axs[i][1].hexbin(pred_x[:, 0], pred_x[:, 1], pred_y[:, fi],
                                         cmap=cmaps[1], gridsize=10, **kwargs)
                # axs[i][j].grid(zorder=0, which='both', color='grey', linewidth=1)
                axs[i][1].set_title(titles[1])
                axs[i][1].axis([cmin[0], cmax[0], cmin[1], cmax[1]])
                cb = fig.colorbar(field, ax=axs[i][1])
                cb.update_ticks()
                field.set_clim(fmin[i], fmax[i])
                cb.ax.set_title(field_names[i], loc='center')

            # 设置刻度间隔
            for j in range(show_width):
                # axs[i][j].set_aspect(kwargs['axis_equal'])
                axs[i][j].set_xlabel(xylabels[0])
                axs[i][j].set_ylabel(xylabels[1])

        return fig, axs

    def plot_fields_2D(self,
                       fig,
                       axs,
                       real,
                       pred=None,
                       coord=None,
                       edges=None,
                       mask=None,
                       cmaps=None,
                       cmin_max=None,
                       fmin_max=None,
                       show_channel=None,
                       field_names=None,
                       pcolor_flag=True,
                       contourf_flag=False,
                       titles=None,
                       xylabels=None,
                       **kwargs
                       ):
        """Plot 2D physics fields.

        绘制2D物理场

        Args:
            fig: Matplotlib figure.
            axs: Matplotlib axes.
            real: Real field data, shape [batch, num_of_fields].
            pred: Predicted field data, shape [batch, num_of_fields].
            coord: Coordinate data, shape [batch, num_of_coords].
            edges: Mesh edges.
            mask: Spatial mask profile.
            cmaps: Colormaps.
            cmin_max: Coordinates boundary.
            fmin_max: Fields boundary.
            show_channel: Channels to show.
            field_names: Field names.
            pcolor_flag: Whether to use pcolormesh.
            contourf_flag: Whether to use contourf.
            titles: Subplot titles.
            xylabels: Axis labels.
            **kwargs: Additional arguments.

        Returns:
            Tuple of (fig, axs).
        """

        real = tensor2numpy(real)
        pred = tensor2numpy(pred)
        coord = tensor2numpy(coord)
        edges = tensor2numpy(edges)
        mask = tensor2numpy(mask)

        if len(real.shape) == 3:
            graph_flag = False
        else:
            graph_flag = True

        axs = np.array([axs]) if isinstance(axs, plt.Axes) else axs
        if len(axs.shape) == 1:
            if pred is None:
                axs = axs[:, None]
            else:
                axs = axs[None, :]

        show_channel = default(show_channel, np.arange(real.shape[-1]))
        field_names = default(field_names, ['field ' + str(i + 1) for i in show_channel])
        if isinstance(field_names, str):
            field_names = [field_names for i in show_channel]

        if fmin_max is None:
            faxis = tuple(range(len(real.shape) - 1))
            fmin, fmax = real.min(axis=faxis), real.max(axis=faxis)
        else:
            fmin, fmax = fmin_max[0], fmin_max[1]

        if cmin_max is None:
            caxis = tuple(range(len(coord.shape) - 1))
            cmin, cmax = coord.min(axis=caxis), coord.max(axis=caxis)
        else:
            cmin, cmax = cmin_max[0], cmin_max[1]

        xylabels = default(xylabels, ('x', 'y'))

        if titles is None:
            titles = ['truth', 'predicted', 'error']

        if cmaps is None:
            cmaps = ['RdYlBu_r', 'RdYlBu_r', 'coolwarm']

        if graph_flag and edges is None:
            triang = tri.Triangulation(coord[:, 0], coord[:, 1])
            edges = triang.edges

        x_pos = coord[..., 0]
        y_pos = coord[..., 1]
        size_channel = len(show_channel)

        if pred is None:
            show_width = 1
        else:
            show_width = 3
        for i in range(size_channel):
            fi = show_channel[i]
            if pred is None:
                ff = [real[..., fi], ]
            else:
                ff = [real[..., fi], pred[..., fi], real[..., fi] - pred[..., fi]]

            limit = max(abs(ff[-1].min()), abs(ff[-1].max()))
            for j in range(show_width):

                if graph_flag:
                    f_true = axs[i][j].tripcolor(x_pos, y_pos, ff[j],
                                                 triangles=edges, cmap=cmaps[j], shading='gouraud',
                                                 snap=True)
                else:
                    if pcolor_flag:
                        f_true = axs[i][j].pcolormesh(x_pos, y_pos, ff[j], cmap=cmaps[j], shading='gouraud',
                                                      snap=True)
                    else:
                        # contourf does not support 'shading' and 'snap' kwargs
                        f_true = axs[i][j].contourf(x_pos, y_pos, ff[j], cmap=cmaps[j],
                                                    antialiased=True)

                if contourf_flag and j < 2:
                    axs[i][j].contour(x_pos, y_pos, ff[j], colors='k', linestyles='-', linewidths=0.3)

                # f_true = axs[i][j].tricontourf(triObj, ff[j], 20, cmap=cmaps[j])
                if mask is not None:
                    axs[i][j].fill(mask[:, 0], mask[:, 1], facecolor='white')
                # f_true.set_zorder(10)

                # axs[i][j].grid(zorder=0, which='both', color='grey', linewidth=1)
                axs[i][j].set_title(titles[j])
                if len(cmin) >= 3:
                    axs[i][j].axis([cmin[0], cmax[0], cmin[1], cmax[1], cmin[2], cmax[2]])
                else:
                    axs[i][j].axis([cmin[0], cmax[0], cmin[1], cmax[1]])
                cb = fig.colorbar(f_true, ax=axs[i][j])
                # cb.ax.tick_params(labelsize=15)
                # tick_locator = ticker.MaxNLocator(nbins=6)  # colorbar上的刻度值个数
                # cb.locator = tick_locator
                cb.update_ticks()
                if j < 2:
                    f_true.set_clim(fmin[i], fmax[i])
                    cb.ax.set_title(field_names[i], loc='center')
                else:
                    f_true.set_clim(-limit, limit)
                    cb.ax.set_title(r'$\mathrm{\Delta}$' + field_names[i], loc='center')
                # 设置刻度间隔
                axs[i][j].set_aspect(kwargs.get('axis_equal', 'auto'))
                axs[i][j].set_xlabel(xylabels[0])
                axs[i][j].set_ylabel(xylabels[1])

        return fig, axs


    def plot_fields_3D(self,
                       fig,
                       axs,
                       real,
                       pred=None,
                       coord=None,
                       cmaps=None,
                       cmin_max=None,
                       fmin_max=None,
                       show_channel=None,
                       field_names=None,
                       titles=None,
                       xylabels=None,
                       **kwargs
                       ):
        """Plot 3D physics fields.

        绘制3D物理场

        Args:
            fig: Matplotlib figure.
            axs: Matplotlib axes.
            real: Real field data.
            pred: Predicted field data.
            coord: Coordinate data.
            cmaps: Colormaps.
            cmin_max: Coordinates boundary.
            fmin_max: Fields boundary.
            show_channel: Channels to show.
            field_names: Field names.
            titles: Subplot titles.
            xylabels: Axis labels.
            **kwargs: Additional arguments.

        Returns:
            Tuple of (fig, axs).
        """

        real = tensor2numpy(real)
        pred = tensor2numpy(pred)
        coord = tensor2numpy(coord)

        axs = np.array([axs]) if isinstance(axs, plt.Axes) else axs
        if len(axs.shape) == 1:
            if pred is None:
                axs = axs[:, None]
            else:
                axs = axs[None, :]

        show_channel = default(show_channel, np.arange(real.shape[-1]))
        field_names = default(field_names, ['field ' + str(i + 1) for i in show_channel])
        if isinstance(field_names, str):
            field_names = [field_names for i in show_channel]

        if fmin_max is None:
            faxis = tuple(range(len(real.shape) - 1))
            fmin, fmax = real.min(axis=faxis), real.max(axis=faxis)
        else:
            fmin, fmax = fmin_max[0], fmin_max[1]

        if cmin_max is None:
            caxis = tuple(range(len(coord.shape) - 1))
            cmin, cmax = coord.min(axis=caxis), coord.max(axis=caxis)
        else:
            cmin, cmax = cmin_max[0], cmin_max[1]

        xylabels = default(xylabels, ('x', 'y', 'z'))

        if titles is None:
            titles = ['truth', 'predicted', 'error']

        if cmaps is None:
            cmaps = ['RdYlBu_r', 'RdYlBu_r', 'coolwarm']

        x_pos = coord[..., 0]
        y_pos = coord[..., 1]
        z_pos = coord[..., 2]
        size_channel = len(show_channel)

        if pred is None:
            show_width = 1
        else:
            show_width = 3
        for i in range(size_channel):
            fi = show_channel[i]
            if pred is None:
                ff = [real[..., fi], ]
            else:
                ff = [real[..., fi], pred[..., fi], real[..., fi] - pred[..., fi]]

            limit = max(abs(ff[-1].min()), abs(ff[-1].max()))
            for j in range(show_width):

                f_true = axs[i][j].scatter(x_pos, y_pos, z_pos, c=ff[j], cmap=cmaps[j], s=20)
                # axs[i][j].grid(zorder=0, which='both', color='grey', linewidth=1)
                axs[i][j].set_title(titles[j])
                axs[i][j].set_xlim(cmin[0], cmax[0])
                axs[i][j].set_ylim(cmin[1], cmax[1])
                if np.size(cmin) >= 3 and np.size(cmax) >= 3:
                    axs[i][j].set_zlim(cmin[2], cmax[2])
                cb = fig.colorbar(f_true, ax=axs[i][j])
                # cb.ax.tick_params(labelsize=15)
                # tick_locator = ticker.MaxNLocator(nbins=6)  # colorbar上的刻度值个数
                # cb.locator = tick_locator
                cb.update_ticks()
                if j < 2:
                    f_true.set_clim(fmin[i], fmax[i])
                    cb.ax.set_title(field_names[i], loc='center')
                else:
                    f_true.set_clim(-limit, limit)
                    cb.ax.set_title(r'$\mathrm{\Delta}$' + field_names[i], loc='center')
                # 设置刻度间隔
                axs[i][j].set_aspect(kwargs.get('axis_equal', 'auto'))
                axs[i][j].set_xlabel(xylabels[0])
                axs[i][j].set_ylabel(xylabels[1])
                axs[i][j].set_zlabel(xylabels[2])
        return fig, axs
    
    def plot_fields_amr(self,
                        fig,
                        func,
                        frames,
                        interval,
                        *args,
                        **kwargs):
        """Create animation for fields.

        创建物理场动画

        Args:
            fig: Matplotlib figure.
            func: Update function for animation.
            frames: Number of frames or iterator.
            interval: Delay between frames in milliseconds.
            *args: Additional arguments passed to FuncAnimation.
            **kwargs: Additional keyword arguments passed to FuncAnimation.

        Returns:
            Tuple of (fig, animation).
        """

        if isinstance(frames, int):
            frames = list(range(frames))
        elif isinstance(frames, list) or isinstance(frames, tuple):
            frames = list(frames)
        else:
            raise ValueError("frames must be an int or a list or a tuple")

        anim = FuncAnimation(fig, func, frames=frames, interval=interval)

        return fig, anim

    def output_tecplot(self,
                       file,
                       real,
                       pred=None,
                       coord=None,
                       elems=None,
                       field_names=None,
                       zone_name='Zone',
                       append=False,
                       **kwargs):
        """Output data to a Tecplot file.

        将数据输出到Tecplot文件

        Args:
            file: Output filename.
            real: Real field data.
            pred: Predicted field data.
            coord: Coordinate data.
            elems: Element connectivity data.
            field_names: Names of the fields.
            zone_name: Name of the Tecplot zone.
            append: Whether to append to existing file.
            **kwargs: Additional arguments.
        """
        # Ensure parent directory exists
        file_dir = os.path.dirname(file)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)
        
        real = tensor2numpy(real)
        pred = tensor2numpy(pred)
        coord = tensor2numpy(coord)
        elems = tensor2numpy(elems)

        field_names = default(field_names, ['field ' + str(i + 1) for i in range(real.shape[-1])])
        if isinstance(field_names, str):
            field_names = [field_names for i in range(real.shape[-1])]

        name_real = ['True_' + name for name in field_names]
        name_pred = ['Pred_' + name for name in field_names]
        name_err = ['Err_' + name for name in field_names]
        spatial_dim = coord.shape[-1]

        if pred is None:
            output = np.concatenate((coord, real), axis=-1)
        else:
            output = np.concatenate((coord, real, pred, pred - real), axis=-1)

        df = pd.DataFrame(output.reshape(-1, output.shape[-1]))


        if append:
            f = open(file, "a")
        else:
            f = open(file, "w")
        f.write("%s\n" % ('TITLE = "Element Data"'))
        if spatial_dim == 1:
            f.write("%s" % ('VARIABLES = "X",'))
        elif spatial_dim == 2:
            f.write("%s" % ('VARIABLES = "X","Y",'))
        else:
            f.write("%s" % ('VARIABLES = "X","Y","Z",'))

        for i in range(len(name_real)):
            f.write("%s" % ('"' + name_real[i] + '",'))

        if pred is not None:
            for i in range(len(name_pred)):
                f.write("%s" % ('"' + name_pred[i] + '",'))
            for i in range(len(name_err)):
                f.write("%s" % ('"' + name_err[i] + '",'))

        if elems is None:
            f.write("\n%s" % ('ZONE T="' + zone_name + '", '))
            if len(coord.shape) == 2:
                f.write("%s" % ('I=' + str(coord.shape[0])))
            elif len(coord.shape) == 3:
                f.write("%s" % ('I=' + str(coord.shape[1]) + ', J=' + str(coord.shape[0])))
            else:
                f.write(
                    "%s" % ('I=' + str(coord.shape[2]) + ', J=' + str(coord.shape[1]) + ', K=' + str(coord.shape[0])))
            f.write("%s\n" % (', F=POINT'))
            f.close()
        else:
            # todo: add more type unstructured mesh
            # f.write("\n%s" % ('ZONE T="' + zone_name + '", '))

            df_elem = pd.DataFrame(elems).astype(int)
            f.write("\n%s" % (f'ZONE T="TETRAHEDRA", N={len(coord)}, E={len(elems)}, F=FEPOINT, ET=TETRAHEDRON\n'))
            f.close()

            # return NotImplementedError("The unstructured mesh is not implemented now!")

        df.to_csv(file, index=False, mode='a', float_format="%15.6e", sep=",", header=False)

        if elems is not None:
            df_elem.to_csv(file, index=False, mode='a', sep=" ", header=False)
