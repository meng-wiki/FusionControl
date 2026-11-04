"""Per-step voltage-change penalty (plan section 6).

``V`` is the commanded total voltage: bias plus the network output, clipped
to the voltage box, before actuator randomization. The first step is measured
from the start bias.
"""
from __future__ import annotations

import numpy as np

PENALTY_COEF = 0.2
PENALTY_CAP = 20.0
# Huber on |dV| / s, then coef * sum, capped. s is 3% of each voltage box,
# rounded to 0.1 V: CS 48.0, PF1=2 13.8, PF3=4 10.3, PF5=6 10.3,
# PF7=8 20.9, PF9=10 20.9.


def voltage_step_scale(action_min, action_max) -> np.ndarray:
    """One-decimal 3% of each pair's voltage-box width."""
    width = np.asarray(action_max, dtype=float).ravel() - np.asarray(action_min, dtype=float).ravel()
    return np.round(0.03 * width, 1)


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
