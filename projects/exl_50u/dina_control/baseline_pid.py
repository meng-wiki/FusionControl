"""Decoupled PID baseline: CS tracks Ip, PF pairs track the shape error.

The 3x5 gain is a signed placeholder. M0 can replace it with a least-squares
fit or a grid search on the training shots. It is not used unless residual
mode or an explicit PID rollout turns it on.
"""
from __future__ import annotations

import numpy as np

from .default_ray import ACTION_MAX, ACTION_MIN

# Rows: e_Rmax, e_Rmin, e_kappa. Columns: PF1-2, PF3-4, PF5-6, PF7-8, PF9-10.
DEFAULT_SHAPE_K = np.array([
    [40.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 30.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 25.0, 25.0],
], dtype=float)


class _AxisPI:
    """Position-form PI with the same back-calculation anti-windup as PositionPID."""

    def __init__(self, kp: float, ki: float, low: float, high: float, dt: float = 0.001):
        self.kp = float(kp)
        self.ki = float(ki)
        self.low = float(low)
        self.high = float(high)
        self.dt = float(dt)
        self.integral = 0.0

    def reset(self) -> None:
        self.integral = 0.0

    def step(self, error: float) -> float:
        proportional = self.kp * float(error)
        if self.ki != 0.0:
            self.integral += float(error) * self.dt
            integral = self.ki * self.integral
        else:
            integral = 0.0
        raw = proportional + integral
        action = min(max(raw, self.low), self.high)
        if self.ki != 0.0 and self.dt != 0.0:
            self.integral -= (action - raw) / (self.ki * self.dt)
        return float(action)


class DecoupledPID:
    """Six coil-pair voltages. Positive Ip error (Ip too low) drives CS negative."""

    def __init__(self, kp_ip: float = 4.0, ki_ip: float = 40.0,
                 shape_k: np.ndarray | None = None, dt: float = 0.001):
        self.dt = float(dt)
        self.cs = _AxisPI(kp_ip, ki_ip, ACTION_MIN[0], ACTION_MAX[0], dt=dt)
        self.shape_k = np.array(DEFAULT_SHAPE_K if shape_k is None else shape_k, dtype=float)
        self.lo = np.asarray(ACTION_MIN, dtype=float)
        self.hi = np.asarray(ACTION_MAX, dtype=float)

    def reset(self) -> None:
        self.cs.reset()

    def compute(self, meas, target, dt_ms: float = 1.0) -> np.ndarray:
        if abs(float(dt_ms) * 1e-3 - self.dt) > 1e-6:
            self.dt = float(dt_ms) * 1e-3
            self.cs.dt = self.dt
        meas = np.asarray(meas, dtype=float).ravel()
        target = np.asarray(target, dtype=float).ravel()
        error = target[:4] - meas[:4]
        volts = np.zeros(6, dtype=float)
        # CS more negative raises Ip, so the PI output is negated.
        volts[0] = -self.cs.step(float(error[0]))
        shape_err = np.array([error[2], error[1], error[3]], dtype=float)
        volts[1:] = self.shape_k.T @ shape_err
        return np.clip(volts, self.lo, self.hi)
