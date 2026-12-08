#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Generic IIR signal filter for FusionControl (Butterworth/Chebyshev).

通用 IIR 信号滤波器 - FusionControl 框架中的噪声滤波/信号平滑组件

This module provides a multi-purpose IIR filter wrapper based on SciPy's SOS filters,
supporting Butterworth and Chebyshev designs. It supports two usage modes:

    - Streaming mode via `update()` (maintains per-channel filter state `zi`)
    - Offline mode via `apply_signal()` (optionally zero-phase `filtfilt`)

本模块提供基于 SciPy SOS（sosfilt/sosfiltfilt）的通用 IIR 滤波器封装，支持 Butterworth
与 Chebyshev 系列滤波器。支持两种使用方式：

    - 在线模式：`update()` 逐步更新（维护每个通道的 zi 状态）
    - 离线模式：`apply_signal()` 对完整数组滤波（可选零相位）

Supported kinds (set via `filter_kind` or `config['kind']`):

    - "lowpass" / "highpass" / "bandpass" / "bandstop": Butterworth filters
    - "butterworth": alias; requires config["btype"] in {"lowpass","highpass","bandpass","bandstop"}
    - "cheby1" / "chebyshev1": Chebyshev Type I (requires config["btype"] and positive rp)
    - "cheby2" / "chebyshev2": Chebyshev Type II (requires config["btype"] and positive rs)
    - "chebyshev": alias; requires config["cheby_type"] in {1,2} plus rp or rs

Key config:

    - fs (float): sampling frequency (Hz). Required for IIR design.
    - order (int): filter order (default 4)
    - cutoff (float|tuple): cutoff frequency in Hz. For band filters, provide (low, high).
    - btype (str): required for kind="butterworth"/cheby* aliases
    - zero_phase (bool): use sosfiltfilt in apply_signal (default True)
    - rp (float): Chebyshev I passband ripple (dB)
    - rs (float): Chebyshev II stopband attenuation (dB)
    - cheby_type (int): 1 or 2 when kind="chebyshev"

Note:

    Although `FilterBase.update()` is typed to return `SystemState`, this implementation
    returns a numpy array for convenience and for compatibility with existing unit tests.
    `estimated_state` is not used here.

    尽管 `FilterBase.update()` 的抽象签名标注返回 `SystemState`，本实现为了易用性与现有单测兼容，
    直接返回 numpy 数组；此滤波器不维护 `estimated_state`。
"""

from typing import Dict, Any, Optional, Tuple, List, Union
import numpy as np

from ._base import FilterBase
from ..core.datatypes import SystemState


class NoisyFilter(FilterBase):
    """Multi-purpose IIR filter (Butterworth/Chebyshev) for signal smoothing.

    多用途 IIR 滤波器（Butterworth/Chebyshev），用于信号平滑与噪声抑制。
    """

    def __init__(
        self,
        name: str,
        filter_kind: str = "lowpass",
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the filter.

        初始化滤波器。

        Args:
            name: Filter instance name.
            filter_kind: Default kind name (can be overridden by config["kind"]).
            config: Optional configuration dict (see module docstring).

        Raises:
            ValueError: If required configuration is missing when designing coefficients.
                (Coefficients are designed lazily on first update/apply.)
        """
        cfg = config or {}
        kind = cfg.get("kind", filter_kind).lower()
        super().__init__(name, kind, cfg)

        self.kind: str = kind

        # Common configuration
        self.fs: Optional[float] = cfg.get("fs", None)
        self.order: int = int(cfg.get("order", 4))
        self.zero_phase: bool = bool(cfg.get("zero_phase", True))

        # Cutoffs
        self.cutoff: Union[float, Tuple[float, float], None] = cfg.get("cutoff", None)
        self.btype: Optional[str] = cfg.get("btype", None)  # for 'butterworth' alias
        # Chebyshev params
        self.rp: Optional[float] = float(cfg["rp"]) if "rp" in cfg else None
        self.rs: Optional[float] = float(cfg["rs"]) if "rs" in cfg else None
        self.cheby_type: Optional[int] = int(cfg["cheby_type"]) if "cheby_type" in cfg else None

        # IIR coefficients/state (SOS recommended for stability)
        self._sos: Optional[np.ndarray] = None
        self._zi_per_channel: Optional[List[np.ndarray]] = None

        # Dimensions resolved on first update/apply
        self._num_channels: Optional[int] = None

    # ------------------------------ Lifecycle ------------------------------
    def initialize(self) -> bool:
        """Initialize filter internals (ComponentBase interface).

        初始化滤波器内部状态（ComponentBase 接口实现）。
        """
        self.reset()
        return True

    def reset(self) -> None:
        """Reset streaming state.

        重置在线滤波状态（清空每通道 zi 与通道数缓存）。
        """
        self._zi_per_channel = None
        self._num_channels = None
        # Leave coefficients intact; redesign occurs lazily when needed

    def get_status(self) -> Dict[str, Any]:
        """Get filter configuration/status snapshot.

        获取滤波器配置/状态信息快照。
        """
        return {
            "kind": self.kind,
            "fs": self.fs,
            "order": self.order,
            "cutoff": self.cutoff,
            "btype": self.btype,
            "zero_phase": self.zero_phase,
            "rp": self.rp,
            "rs": self.rs,
            "cheby_type": self.cheby_type,
            "num_channels": self._num_channels,
        }

    # ------------------------------ Public API -----------------------------
    def update(
        self,
        measurement: Union[np.ndarray, float, list],
    ) -> np.ndarray:
        """Filter a single time-step measurement (streaming IIR).

        对单个时间步的测量进行滤波（在线 IIR，支持向量）。

        Args:
            measurement: Supported types:
                - np.ndarray: shape (num_channels,) or compatible
                - float: scalar input (treated as 1 channel)
                - list: will be converted to 1-D array

        Returns:
            filtered: Filtered values as a 1-D numpy array, shape (num_channels,).

        Raises:
            ValueError: If measurement type is unsupported.
            ImportError: If scipy is required but not available.
        """
        if isinstance(measurement, np.ndarray):
            values = np.asarray(measurement, dtype=self.dtype).reshape(-1)
        elif isinstance(measurement, float):
            values = np.asarray([measurement], dtype=self.dtype)
        elif isinstance(measurement, list):
            values = np.asarray(measurement, dtype=self.dtype).reshape(-1)
        else:
            raise ValueError(f"Unsupported measurement type: {type(measurement)}")
        if self._num_channels is None:
            self._num_channels = int(values.shape[0])
            self._ensure_iir_coeffs()
            self._ensure_zi(self._num_channels, init_value=values)

        filtered = self._iir_step(values)

        # self.estimated_state = SystemState(
        #     timestamp=measurement.timestamp,
        #     state_vector=filtered.astype(self.dtype, copy=False),
        #     outputs=filtered.astype(self.dtype, copy=False),
        #     metadata={"sensor_id": measurement.sensor_id, "filter_kind": self.kind},
        # )
        return filtered.astype(self.dtype, copy=False)

    def apply_signal(self, signal: np.ndarray or list, axis: int = 0) -> np.ndarray:
        """Offline filtering for arrays (IIR only).

        对完整数组进行离线滤波（IIR），可选零相位（sosfiltfilt）。

        Args:
            signal: Input signal array/list.
            axis: Axis to filter along (passed to scipy sosfilt/sosfiltfilt).

        Returns:
            Filtered signal array (same shape as input).

        Raises:
            ValueError: If signal type is unsupported.
            ImportError: If scipy is not available.
        """
        if isinstance(signal, np.ndarray):
            arr = np.asarray(signal, dtype=np.float32)
        elif isinstance(signal, list):
            arr = np.asarray(signal, dtype=np.float32).reshape(-1)
        else:
            raise ValueError(f"Unsupported signal type: {type(signal)}")
        self._ensure_iir_coeffs()
        try:
            from scipy.signal import sosfiltfilt, sosfilt
        except Exception as e:
            raise ImportError("scipy is required for IIR filtering") from e

        if self.zero_phase:
            return sosfiltfilt(self._sos, arr, axis=axis).astype(self.dtype, copy=False)
        else:
            return sosfilt(self._sos, arr, axis=axis).astype(self.dtype, copy=False)

    # ------------------------------ IIR internals ---------------------------
    def _ensure_iir_coeffs(self) -> None:
        """Ensure SOS coefficients are designed (lazy initialization).

        确保 IIR 的 SOS 系数已设计完成（惰性初始化）。

        Raises:
            ValueError: If required config (fs/cutoff/etc.) is missing or invalid.
            ImportError: If scipy is not available.
        """
        if self._sos is not None:
            return
        if self.fs is None:
            raise ValueError("IIR filter requires 'fs' (sampling frequency) in config")
        if self.cutoff is None and self.kind != "butterworth":
            raise ValueError("IIR filter requires 'cutoff' in config")

        try:
            from scipy.signal import butter, cheby1, cheby2
        except Exception as e:
            raise ImportError("scipy is required for IIR filtering") from e

        kind = self.kind
        btype = None
        if kind in ("lowpass", "highpass", "bandpass", "bandstop"):
            btype = kind
            Wn = self._prepare_Wn(self.cutoff, btype)
        elif kind == "butterworth":
            btype = self._validate_btype(self.btype)
            if self.cutoff is None:
                raise ValueError("butterworth requires 'cutoff' in config")
            Wn = self._prepare_Wn(self.cutoff, btype)
            self._sos = butter(self.order, Wn, btype=btype, fs=self.fs, output="sos")
            return
        elif kind in ("cheby1", "chebyshev1"):
            btype = self._validate_btype(self.btype)
            if self.cutoff is None:
                raise ValueError("cheby1 requires 'cutoff' in config")
            if self.rp is None or self.rp <= 0:
                raise ValueError("cheby1 requires positive 'rp' (passband ripple in dB)")
            Wn = self._prepare_Wn(self.cutoff, btype)
            self._sos = cheby1(self.order, self.rp, Wn, btype=btype, fs=self.fs, output="sos")
            return
        elif kind in ("cheby2", "chebyshev2"):
            btype = self._validate_btype(self.btype)
            if self.cutoff is None:
                raise ValueError("cheby2 requires 'cutoff' in config")
            if self.rs is None or self.rs <= 0:
                raise ValueError("cheby2 requires positive 'rs' (stopband attenuation in dB)")
            Wn = self._prepare_Wn(self.cutoff, btype)
            self._sos = cheby2(self.order, self.rs, Wn, btype=btype, fs=self.fs, output="sos")
            return
        elif kind == "chebyshev":
            btype = self._validate_btype(self.btype)
            if self.cutoff is None:
                raise ValueError("chebyshev requires 'cutoff' in config")
            if self.cheby_type not in (1, 2):
                raise ValueError("chebyshev requires 'cheby_type' in {1, 2}")
            Wn = self._prepare_Wn(self.cutoff, btype)
            if self.cheby_type == 1:
                if self.rp is None or self.rp <= 0:
                    raise ValueError("chebyshev type 1 requires positive 'rp' (dB)")
                self._sos = cheby1(self.order, self.rp, Wn, btype=btype, fs=self.fs, output="sos")
            else:
                if self.rs is None or self.rs <= 0:
                    raise ValueError("chebyshev type 2 requires positive 'rs' (dB)")
                self._sos = cheby2(self.order, self.rs, Wn, btype=btype, fs=self.fs, output="sos")
            return
        else:
            raise ValueError(f"Unsupported filter kind '{kind}'")

        # default path for direct kind=btype Butterworth
        self._sos = butter(self.order, Wn, btype=btype, fs=self.fs, output="sos")

    def _prepare_Wn(self, cutoff: Union[float, Tuple[float, float]], btype: str):
        """Prepare cutoff specification for scipy filter design.

        为 scipy 滤波器设计准备截止频率参数（Hz）。
        """
        if btype in ("bandpass", "bandstop"):
            if not (isinstance(cutoff, (tuple, list)) and len(cutoff) == 2):
                raise ValueError(f"{btype} requires cutoff=(low, high) in Hz")
            low, high = float(cutoff[0]), float(cutoff[1])
            if not (0.0 < low < high < self.fs * 0.5):
                raise ValueError("Cutoff must satisfy 0 < low < high < fs/2")
            return (low, high)
        else:
            fc = float(cutoff)
            if not (0.0 < fc < self.fs * 0.5):
                raise ValueError("Cutoff must satisfy 0 < cutoff < fs/2")
            return fc

    @staticmethod
    def _validate_btype(btype: Optional[str]) -> str:
        """Validate and normalize btype.

        校验并规范化 btype。
        """
        if btype is None:
            raise ValueError("butterworth requires config['btype'] to be set")
        btype_l = str(btype).lower()
        allowed = {"lowpass", "highpass", "bandpass", "bandstop"}
        if btype_l not in allowed:
            raise ValueError(f"Unsupported btype '{btype}'. Allowed: {sorted(allowed)}")
        return btype_l

    def _ensure_zi(self, num_channels: int, init_value: Optional[np.ndarray] = None) -> None:
        """Ensure per-channel zi states are initialized.

        初始化每个通道的 zi 状态（在线滤波用）。

        Args:
            num_channels: Number of channels.
            init_value: Optional initial values to scale zi for smoother startup.

        Raises:
            ImportError: If scipy is not available.
        """
        if self._zi_per_channel is not None:
            return
        try:
            from scipy.signal import sosfilt_zi
        except Exception as e:
            raise ImportError("scipy is required for IIR filtering") from e
        base_zi = sosfilt_zi(self._sos)
        self._zi_per_channel = []
        for i in range(num_channels):
            if init_value is None:
                self._zi_per_channel.append(base_zi.copy())
            else:
                x0 = float(init_value[i])
                self._zi_per_channel.append((base_zi * x0).copy())

    def _iir_step(self, values: np.ndarray) -> np.ndarray:
        """Run one streaming IIR filter step for all channels.

        对所有通道执行一步在线 IIR 滤波。

        Args:
            values: Input values, shape (num_channels,).

        Returns:
            out: Filtered values, shape (num_channels,).

        Raises:
            ImportError: If scipy is not available.
        """
        try:
            from scipy.signal import sosfilt
        except Exception as e:
            raise ImportError("scipy is required for IIR filtering") from e
        out = np.zeros_like(values, dtype=np.float32)
        for ch in range(self._num_channels):
            x = np.asarray([values[ch]], dtype=np.float32)
            y, self._zi_per_channel[ch] = sosfilt(self._sos, x, zi=self._zi_per_channel[ch])
            out[ch] = y[-1]
        return out

    # No Kalman support by request


