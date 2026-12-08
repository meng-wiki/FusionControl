"""Start-time inverted-voltage bias (plan section 3.1).

The bias is the single row ``t_dina_ms == t0`` of the DINA file
``python/exl-50U/data/inverted_voltage_<shot>.csv``. Coil pairs take the mean
of their two supplies. PF3/PF4 are open in the experiment, so their bias is 0.
No value after t0 is read, and the bias does not depend on the target.
"""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10. None keeps the pair at 0 V.
PAIR_COLUMNS = (
    ("V_CS",),
    ("V_PS1", "V_PS2"),
    None,
    ("V_PS5", "V_PS6"),
    ("V_PS7", "V_PS8"),
    ("V_PS9", "V_PS10"),
)
# The bias is kept this far inside the voltage box so both halves of the
# piecewise action map keep a usable slope.
EDGE_MARGIN = 0.02
# Every shot uses this row. The episode shot does not pick its own bias.
ORIGIN_SHOT = 14488
ORIGIN_MS = 700
# Half-width of the training start-voltage offset, volts. PF3-4 stays at 0.
START_OFFSET_V = (150.0, 60.0, 0.0, 20.0, 40.0, 100.0)


def inverted_voltage_dir(dina_root: Path | None = None) -> Path:
    raw = os.environ.get("DINA_INVERTED_VOLTAGE_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    if dina_root is None:
        from .default_ray import dina_root as _root
        dina_root = _root()
    return Path(dina_root) / "python" / "exl-50U" / "data"


def inverted_voltage_path(shot: int, dina_root: Path | None = None) -> Path:
    return inverted_voltage_dir(dina_root) / f"inverted_voltage_{int(shot)}.csv"


@lru_cache(maxsize=64)
def _load_rows(path: str) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            t_ms = float(row["t_dina_ms"])
            if abs(t_ms - round(t_ms)) > 1e-6:
                continue
            rows[int(round(t_ms))] = {key: float(value) for key, value in row.items()}
    return rows


def raw_row(shot: int, t0_ms: float, dina_root: Path | None = None) -> dict[str, float]:
    path = inverted_voltage_path(shot, dina_root)
    if not path.is_file():
        raise FileNotFoundError(f"找不到起点反演电压文件: {path}")
    rows = _load_rows(str(path))
    key = int(round(float(t0_ms)))
    if key not in rows:
        raise KeyError(f"{path.name} 中没有 t_dina_ms = {key} 的行")
    return rows[key]


def pair_bias(row: dict[str, float]) -> np.ndarray:
    out = np.zeros(len(PAIR_COLUMNS), dtype=float)
    for idx, cols in enumerate(PAIR_COLUMNS):
        if cols:
            out[idx] = float(np.mean([row[name] for name in cols]))
    return out


def start_bias_volts(shot: int, t0_ms: float, action_min=None, action_max=None,
                     dina_root: Path | None = None) -> np.ndarray:
    """Six paired bias voltages [V] at t0, clipped inside the voltage box."""
    bias = pair_bias(raw_row(shot, t0_ms, dina_root))
    if action_min is None or action_max is None:
        from .default_ray import ACTION_MAX, ACTION_MIN
        action_min = ACTION_MIN if action_min is None else action_min
        action_max = ACTION_MAX if action_max is None else action_max
    lo = np.asarray(action_min, dtype=float)[:bias.size]
    hi = np.asarray(action_max, dtype=float)[:bias.size]
    pad = EDGE_MARGIN * (hi - lo)
    return np.clip(bias, lo + pad, hi - pad)


def biased_volts(action: np.ndarray, bias: np.ndarray, lo, hi) -> np.ndarray:
    """Piecewise-linear map: a in [-1, 0] -> [lo, bias], a in [0, 1] -> [bias, hi]."""
    a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
    b = np.asarray(bias, dtype=float).ravel()[:a.size]
    low = np.asarray(lo, dtype=float).ravel()[:a.size]
    high = np.asarray(hi, dtype=float).ravel()[:a.size]
    return np.where(a >= 0.0, b + a * (high - b), b + a * (b - low))


def biased_action(volts: np.ndarray, bias: np.ndarray, lo, hi) -> np.ndarray:
    """Inverse of biased_volts."""
    v = np.asarray(volts, dtype=float).ravel()
    b = np.asarray(bias, dtype=float).ravel()[:v.size]
    low = np.asarray(lo, dtype=float).ravel()[:v.size]
    high = np.asarray(hi, dtype=float).ravel()[:v.size]
    up = (v - b) / np.maximum(high - b, 1e-9)
    down = (v - b) / np.maximum(b - low, 1e-9)
    return np.clip(np.where(v >= b, up, down), -1.0, 1.0)


PIECEWISE_MAP = "piecewise"
FIXED_SLOPE_MAP = "fixed_slope"


def fixed_slope(lo, hi) -> np.ndarray:
    """Volts per action unit of the fixed-slope map: half the voltage box."""
    return 0.5 * (np.asarray(hi, dtype=float).ravel() - np.asarray(lo, dtype=float).ravel())


def fixed_slope_volts(action: np.ndarray, bias: np.ndarray, lo, hi) -> np.ndarray:
    """v = clip(bias + a * (hi - lo) / 2, lo, hi).

    The slope does not depend on the bias, so one action unit is the same
    number of volts for every shot and start time.
    """
    a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
    b = np.asarray(bias, dtype=float).ravel()[:a.size]
    low = np.asarray(lo, dtype=float).ravel()[:a.size]
    high = np.asarray(hi, dtype=float).ravel()[:a.size]
    return np.clip(b + a * fixed_slope(low, high), low, high)


def fixed_slope_action(volts: np.ndarray, bias: np.ndarray, lo, hi) -> np.ndarray:
    """Inverse of fixed_slope_volts inside the reachable range."""
    v = np.asarray(volts, dtype=float).ravel()
    b = np.asarray(bias, dtype=float).ravel()[:v.size]
    low = np.asarray(lo, dtype=float).ravel()[:v.size]
    high = np.asarray(hi, dtype=float).ravel()[:v.size]
    return np.clip((v - b) / np.maximum(fixed_slope(low, high), 1e-9), -1.0, 1.0)


def bias_map_volts(kind: str, action, bias, lo, hi) -> np.ndarray:
    if str(kind) == FIXED_SLOPE_MAP:
        return fixed_slope_volts(action, bias, lo, hi)
    return biased_volts(action, bias, lo, hi)


def bias_map_action(kind: str, volts, bias, lo, hi) -> np.ndarray:
    if str(kind) == FIXED_SLOPE_MAP:
        return fixed_slope_action(volts, bias, lo, hi)
    return biased_action(volts, bias, lo, hi)


def box_normalized(volts: np.ndarray, lo, hi) -> np.ndarray:
    """Linear voltage-box normalization used for the prev_action observation."""
    v = np.asarray(volts, dtype=float).ravel()
    low = np.asarray(lo, dtype=float).ravel()[:v.size]
    high = np.asarray(hi, dtype=float).ravel()[:v.size]
    return np.clip((v - low) / np.maximum(high - low, 1e-9) * 2.0 - 1.0, -1.0, 1.0)
