# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/25
# @maintainer: liutianyuan@enn.cn
#
"""Color palettes for visualization.

颜色配色方案 - 用于数据可视化的颜色集合

This module provides various color palettes for consistent and visually
appealing data visualization. The palettes are designed to be:
- High contrast for readability
- Color-blind friendly where possible
- Suitable for both print and screen

本模块提供了各种颜色配色方案，用于一致且美观的数据可视化。这些配色方案的设计目标是：
- 高对比度，便于阅读
- 尽可能对色盲友好
- 适用于印刷和屏幕显示
"""

from typing import List

__all__ = [
    'DEFAULT_COLORS',
    'CLASSIC_COLORS',
    'BRIGHT_COLORS',
    'PASTEL_COLORS',
    'DARK_COLORS',
    'get_color_palette',
]

# =============================================================================
# 颜色配色方案
# =============================================================================

# 默认配色方案 - 高对比度、色盲友好 (来自 Paul Tol's color schemes)
DEFAULT_COLORS: List[str] = [
    '#0173B2',  # 蓝色 (blue)
    '#DE8F05',  # 橙色 (orange)
    '#029E73',  # 绿色 (green)
    '#CC3311',  # 红色 (red)
    '#6F4C9B',  # 紫色 (purple)
    '#8C6239',  # 棕色 (brown)
    '#D55E00',  # 深橙色 (vermillion)
    '#56B4E9',  # 浅蓝色 (sky blue)
    '#009E73',  # 青绿色 (teal)
    '#CC79A7',  # 粉色 (pink)
    '#999933',  # 橄榄色 (olive)
    '#5D5D5D',  # 灰色 (gray)
]

# 经典配色方案 - Matplotlib 风格
CLASSIC_COLORS: List[str] = [
    'steelblue',    # 钢蓝色
    'firebrick',    # 砖红色
    'forestgreen',  # 森林绿
    'darkorange',   # 深橙色
    'purple',       # 紫色
    'brown',        # 棕色
    'pink',         # 粉色
    'gray',         # 灰色
    'olive',        # 橄榄色
    'cyan',         # 青色
]

# 明亮配色方案 - 适合浅色背景
BRIGHT_COLORS: List[str] = [
    '#E41A1C',  # 鲜红色
    '#377EB8',  # 亮蓝色
    '#4DAF4A',  # 草绿色
    '#984EA3',  # 亮紫色
    '#FF7F00',  # 亮橙色
    '#FFFF33',  # 黄色
    '#A65628',  # 赭石色
    '#F781BF',  # 亮粉色
    '#999999',  # 中灰色
    '#66C2A5',  # 薄荷绿
]

# 柔和配色方案 - 适合多数据系列
PASTEL_COLORS: List[str] = [
    '#8DD3C7',  # 薄荷绿
    '#FFFFB3',  # 淡黄色
    '#BEBADA',  # 淡紫色
    '#FB8072',  # 珊瑚色
    '#80B1D3',  # 淡蓝色
    '#FDB462',  # 杏色
    '#B3DE69',  # 黄绿色
    '#FCCDE5',  # 淡粉色
    '#D9D9D9',  # 淡灰色
    '#BC80BD',  # 淡紫罗兰
]

# 深色配色方案 - 适合深色背景
DARK_COLORS: List[str] = [
    '#1B9E77',  # 深青绿
    '#D95F02',  # 深橙色
    '#7570B3',  # 深紫蓝
    '#E7298A',  # 洋红色
    '#66A61E',  # 深绿色
    '#E6AB02',  # 金色
    '#A6761D',  # 深棕色
    '#666666',  # 深灰色
    '#1F78B4',  # 深蓝色
    '#33A02C',  # 深绿色
]


# =============================================================================
# 工具函数
# =============================================================================

def get_color_palette(name: str = 'default') -> List[str]:
    """Get a color palette by name.
    
    根据名称获取颜色配色方案
    
    Args:
        name: Palette name. Options: 'default', 'classic', 'bright', 'pastel', 'dark'.
              配色方案名称。选项：'default', 'classic', 'bright', 'pastel', 'dark'。
    
    Returns:
        List of color hex codes or names.
        颜色十六进制代码或名称的列表。
    
    Raises:
        ValueError: If palette name is not recognized.
    
    Example:
        >>> colors = get_color_palette('default')
        >>> plt.plot(x, y, color=colors[0])
    """
    palettes = {
        'default': DEFAULT_COLORS,
        'classic': CLASSIC_COLORS,
        'bright': BRIGHT_COLORS,
        'pastel': PASTEL_COLORS,
        'dark': DARK_COLORS,
    }
    
    if name not in palettes:
        available = ', '.join(palettes.keys())
        raise ValueError(f"Unknown palette '{name}'. Available: {available}")
    
    return palettes[name].copy()
