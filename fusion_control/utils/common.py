# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Common utility functions for FusionControl framework.

通用工具函数模块 - 提供框架通用的辅助函数

This module provides common utility functions used throughout the FusionControl
framework, including type conversions, file operations, and helper functions.

本模块提供FusionControl框架中使用的通用工具函数，包括类型转换、文件操作和辅助函数。
"""

import math
import os
import time
import tarfile
import numpy as np
import PIL.Image as Image
import torch
# from yamlinclude import YamlIncludeConstructor

from typing import Any, Callable, List, Optional, Sequence, Tuple, Union, Dict

def exists(value: Any) -> bool:
    """Check if a value is not None.

    检查值是否不为None

    Args:
        value: The value to check.

    Returns:
        True if value is not None, False otherwise.
    """
    return value is not None


def compact(value: Sequence[Any]) -> List[Any]:
    """Filter out None values from a sequence.

    从序列中过滤掉None值

    Args:
        value: A sequence that may contain None values.

    Returns:
        A list with all None values removed.
    """
    return [*filter(exists, value)]


def default(value: Any, d: Any) -> Any:
    """Return value if not None, otherwise return default.

    如果值不为None则返回该值，否则返回默认值

    Args:
        value: The value to check.
        d: The default value to return if value is None.

    Returns:
        The original value if not None, otherwise the default value.
    """
    return d if value is None else value


def identity(x: Any, *args: Any, **kwargs: Any) -> Any:
    """Identity function that returns the input unchanged.

    恒等函数，原样返回输入值

    Can be used as a default activation function or placeholder.

    可用作默认激活函数或占位符。

    Args:
        x: The input value.
        *args: Ignored positional arguments.
        **kwargs: Ignored keyword arguments.

    Returns:
        The input value unchanged.
    """
    return x


def create_dirs(dirs: Union[List[str], Tuple[str, ...], str]) -> None:
    """Create directories if they do not exist.

    如果目录不存在则创建目录

    Args:
        dirs: A single directory path or a list/tuple of directory paths.
    """
    if not isinstance(dirs, list):
        dirs = [dirs, ]
    for dir in dirs:
        if not os.path.exists(dir):
            os.makedirs(dir)

def tensor2numpy(value: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Convert a PyTorch tensor to a NumPy array.

    将PyTorch张量转换为NumPy数组

    If the input is already a NumPy array, it is returned unchanged.

    如果输入已经是NumPy数组，则原样返回。

    Args:
        value: A PyTorch tensor or NumPy array.

    Returns:
        A NumPy array representation of the input.
    """
    if isinstance(value, torch.Tensor):
        value = value.cpu().numpy()
    return value


def numpy2tensor(
    value: Union[np.ndarray, torch.Tensor],
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """Convert a NumPy array to a PyTorch tensor.

    将NumPy数组转换为PyTorch张量

    Args:
        value: A NumPy array or PyTorch tensor.
        device: Target device for the tensor. Defaults to CPU.
        dtype: Data type for the tensor.

    Returns:
        A PyTorch tensor on the specified device.

    Raises:
        ValueError: If value is neither a tensor nor a numpy array.
    """
    if isinstance(value, np.ndarray) or isinstance(value, torch.Tensor):
        device = default(device, torch.device('cpu'))
        value = torch.tensor(value, device=device)
    else:
        raise ValueError("value should be a tensor or a numpy array!")
    return value


def has_nan_or_inf(value: Union[torch.Tensor, np.ndarray, float]) -> bool:
    """Check if a value contains NaN or Inf.

    检查值是否包含NaN或Inf

    Supports PyTorch tensors, NumPy arrays, and scalar values.

    支持PyTorch张量、NumPy数组和标量值。

    Args:
        value: A tensor, array, or scalar to check.

    Returns:
        True if the value contains NaN or Inf, False otherwise.
    """
    if torch.is_tensor(value):
        value = torch.sum(value)
        isnan = int(torch.isnan(value)) > 0
        isinf = int(torch.isinf(value)) > 0
        return isnan or isinf
    elif isinstance(value, np.ndarray):
        value = np.sum(value)
        isnan = int(np.isnan(value)) > 0
        isinf = int(np.isinf(value)) > 0
        return isnan or isinf
    else:
        value = float(value)
        return (value == float('inf')) or (value == float('-inf')) or math.isnan(value)

def fig2data(fig) -> np.ndarray:
    """Convert a Matplotlib figure to a NumPy array with RGBA channels.

    将Matplotlib图形转换为带RGBA通道的NumPy数组

    Args:
        fig: A Matplotlib figure object.

    Returns:
        A 3D NumPy array of shape (height, width, 4) containing RGBA values.
    """
    # draw the renderer
    fig.canvas.draw()

    # Get the RGBA buffer from the figure
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    buf.shape = (w, h, 4)

    # canvas.tostring_argb give pixmap in ARGB mode. Roll the ALPHA channel to have it in RGBA mode
    buf = np.roll(buf, 3, axis=2)
    image = Image.frombytes("RGBA", (w, h), buf.tobytes())
    image = np.asarray(image)
    return image


def get_filelist(dir: str, suffix: Optional[str] = None) -> List[str]:
    """Get a list of file paths in a directory recursively.

    递归获取目录中的文件路径列表

    Args:
        dir: The directory path to search.
        suffix: Optional file suffix filter (e.g., '.txt').

    Returns:
        A list of full file paths matching the criteria.
    """
    Filelist = []
    for home, dirs, files in os.walk(dir):
        for filename in files:
            # 文件名列表，包含完整路径
            if suffix is not None:
                Filelist.append(os.path.join(home, filename)) if filename.endswith(suffix) else None
            else:
                Filelist.append(os.path.join(home, filename))
            # # 文件名列表，只包含文件名
            # Filelist.append( filename)
    return Filelist



def compress_tarfile(
    output_filename: str,
    source_dir: Union[str, List[str]],
    suffix: Optional[str] = None,
    arcnames: Optional[List[str]] = None
) -> None:
    """Compress files into a tar.gz archive.

    将文件压缩为tar.gz归档文件

    Args:
        output_filename: Output archive filename ending with '.tar.gz'.
        source_dir: Source file or directory path(s) to compress.
        suffix: Optional file suffix filter for compression.
        arcnames: Optional custom names for files in the archive.

    Raises:
        AssertionError: If no files are found to compress.
    """
    source_dir = [source_dir] if isinstance(source_dir, str) else source_dir

    source_files = []
    default_arcnames = []
    for path in source_dir:
        if os.path.isfile(path):
            if suffix is None or path.endswith(suffix):
                source_files.append(path)
                default_arcnames.append(os.path.basename(path))
        elif os.path.isdir(path):
            files = get_filelist(path, suffix=suffix)
            source_files.extend(files)
            # Use relative path from the source directory as arcname
            for f in files:
                default_arcnames.append(os.path.relpath(f, os.path.dirname(path)))
        else:
            pass

    assert len(source_files) > 0, "No file to compress!"

    with tarfile.open(output_filename, "w:gz") as tar:
        for i, file in enumerate(source_files):
            arcname = default_arcnames[i] if arcnames is None else arcnames[i]
            tar.add(file, arcname=arcname)

def decompress_tarfile(source_filename: str, extract_path: str) -> None:
    """Decompress a tar.gz archive to a specified path.

    将tar.gz归档文件解压到指定路径

    Args:
        source_filename: Path to the tar.gz archive file.
        extract_path: Directory path where files will be extracted.
    """
    tar = tarfile.open(source_filename, "r:gz")
    tar.extractall(extract_path)


def alias(*names: str) -> Callable:
    """Decorator to mark a method with one or multiple alias names.

    为方法标记一个或多个别名的装饰器

    Aliases are materialized when the class is wrapped by ``apply_aliases``.

    当类被 ``apply_aliases`` 包装时，别名会被实际注册。

    Args:
        *names: One or more alias names for the decorated method.

    Returns:
        A decorator function that adds alias metadata to the method.
    """
    def decorator(func):
        existing = getattr(func, "__aliases__", [])
        func.__aliases__ = existing + list(names)
        return func
    return decorator


def apply_aliases(cls: type) -> type:
    """Class decorator that registers alias names defined via ``@alias``.

    类装饰器，用于注册通过 ``@alias`` 定义的别名

    Args:
        cls: The class to process for aliases.

    Returns:
        The class with aliases registered as additional attributes.
    """
    for attr_name, attr_value in list(cls.__dict__.items()):
        for alias_name in getattr(attr_value, "__aliases__", []):
            setattr(cls, alias_name, attr_value)
    return cls


def get_time_str(t: Optional[float] = None) -> str:
    """Convert timestamp to a formatted string.

    将时间戳转换为格式化字符串

    Format: YYYY-MM-DD-HH-MM-SS

    格式：年-月-日-时-分-秒

    Args:
        t: Unix timestamp in seconds. If None, uses current time.

    Returns:
        A formatted time string with dashes as separators.
    """
    if t is None:
        t = time.time()
    return time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime(t))