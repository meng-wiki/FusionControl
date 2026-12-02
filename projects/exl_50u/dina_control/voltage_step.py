"""Per-step voltage-change penalty (plan section 6).

``V`` is the commanded total voltage: bias plus the network output, clipped
to the voltage box, before actuator randomization. The first step is measured
from the start bias.
"""
from __future__ import annotations

import numpy as np

PENALTY_COEF = 0.2
PENALTY_CAP = 20.0
# 48.0 V 是 ē4 平滑门的定义值，不随盒宽变化。
CS_STEP_SCALE_V = 48.0


def voltage_step_scale(action_min, action_max) -> np.ndarray:
    """PF pairs: one-decimal 3% of the box. CS stays at 48.0 V."""
    width = np.asarray(action_max, dtype=float).ravel() - np.asarray(action_min, dtype=float).ravel()
    scale = np.round(0.03 * width, 1)
    if scale.size:
        scale = np.array(scale, dtype=float, copy=True)
        scale[0] = CS_STEP_SCALE_V
    return scale


def huber(x) -> np.ndarray:
    """``x**2`` at ``x <= 1``, else ``2x - 1``."""
    values = np.asarray(x, dtype=float)
    return np.where(values <= 1.0, values * values, 2.0 * values - 1.0)


def voltage_step_penalty(volts, previous, scale) -> tuple[float, np.ndarray]:
    """Return ``(P_dV, x)`` with ``x = |dV| / s`` for the six voltage pairs."""
    now = np.asarray(volts, dtype=float).ravel()
    prev = np.asarray(previous, dtype=float).ravel()
    width = min(now.size, prev.size, np.asarray(scale).size, 6)
    delta = np.abs(now[:width] - prev[:width])
    step = np.maximum(np.asarray(scale, dtype=float).ravel()[:width], 1e-9)
    ratio = delta / step
    penalty = float(min(PENALTY_CAP, PENALTY_COEF * float(np.sum(huber(ratio)))))
    return penalty, ratio
