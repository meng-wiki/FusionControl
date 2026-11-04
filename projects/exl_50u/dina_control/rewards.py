"""Percent-scale DINA tracking reward (perfect match = 100).

Relative error uses the *current* target as the denominator. Softplus and
smooth-max match HFM (`reward_softplus` + `combiner_smooth_max(alpha=-1)`),
then scale by 100. Softplus is applied to the relative error itself so the
score is 100 when all four channels match.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .references import TARGET_KEYS

# One tolerance is Ip 10 kA, Rmin 5 mm, Rmax 10 mm, kappa 0.05, written as a
# relative error on the nominal 500 kA / 0.31 m / 1.25 m / 1.9. Every channel
# uses good = 0, bad = 3 tolerances, wide_bad = 10 tolerances, blended 50/50.
# Marginal reward at equal tolerance error is the weight ratio 1.4 : 1 : 1 : 0.8.
REWARD_WEIGHTS = (1.4, 1.0, 1.0, 0.8)
SOFTPLUS = (
    {"good": 0.0, "bad": 0.060, "wide_bad": 0.200},
    {"good": 0.0, "bad": 0.048, "wide_bad": 0.161},
    {"good": 0.0, "bad": 0.024, "wide_bad": 0.080},
    {"good": 0.0, "bad": 0.079, "wide_bad": 0.263},
)
# Curriculum endpoints. Level 0/0.5/0.75/1 maps to -600/-1800/-2400/-3000.
TERMINAL_SCHEDULE = (-600.0, -3000.0)
TERMINAL_PENALTY = float(TERMINAL_SCHEDULE[1])
REWARD_SCALE = 100.0
REWARD_FLOOR = -20.0
SURVIVAL_BONUS = 25.0
_EPS = 1e-10


def terminal_penalty_for(level: float, schedule: Sequence[float] = TERMINAL_SCHEDULE) -> float:
    """Linear terminal penalty. The four table levels land on -600/-1800/-2400/-3000."""
    low, high = float(schedule[0]), float(schedule[1])
    clamped = min(max(float(level), 0.0), 1.0)
    return low + (high - low) * clamped


def reward_function_config(target_values: Sequence[float] | None = None) -> dict:
    """Operator-pipeline config for UnitSystem / SimpleReward (fallback target)."""
    if target_values is None:
        target_values = (500.0, 0.31, 1.25, 1.9)
    operators = [
        {"name": "extract2numpy", "params": {"keys": list(TARGET_KEYS)}},
        {"name": "error_penalty", "params": {
            "target": list(target_values),
            "penalty_flag": True,
            "channels": [0, 1, 2, 3],
        }},
    ]
    for i, params in enumerate(SOFTPLUS):
        operators.append({
            "name": "reward_softplus",
            "params": {
                "good": params["good"],
                "bad": params["bad"],
                "channels": [i],
            },
        })
    operators.append({
        "name": "combiner_smooth_max",
        "params": {"alpha": -1, "weights": list(REWARD_WEIGHTS)},
    })
    return {
        "reward_operators": operators,
        "reward_scale": REWARD_SCALE,
        "action_penalty_flag": False,
        "action_penalty_weight": 0.0,
        "terminal_reward": TERMINAL_PENALTY,
    }


def _clip(value: float, low: float, high: float) -> float:
    if math.isnan(value):
        return value
    return max(low, min(high, value))


def _scale(v: float, a: float, b: float, c: float, d: float) -> float:
    v01 = (v - a) / (b - a + 1e-10)
    return c - v01 * (c - d)


def _logistic(v: float) -> float:
    v = _clip(v, -50.0, 50.0)
    return 1.0 / (1.0 + math.exp(-v))


def _softplus(error: float, good: float, bad: float) -> float:
    scaled = _scale(abs(float(error)), bad, good, -math.log(19.0), 0.0)
    return _clip(2.0 * _logistic(scaled), 0.0, 1.0)


def channel_score(error: float, spec: Mapping[str, float]) -> float:
    """Narrow softplus, or a 50/50 blend when spec has wide_bad."""
    narrow = _softplus(error, spec["good"], spec["bad"])
    wide_bad = spec.get("wide_bad")
    if wide_bad is None:
        return narrow
    return 0.5 * narrow + 0.5 * _softplus(error, spec["good"], float(wide_bad))


def relative_errors(measurement, target) -> np.ndarray:
    """Signed relative error of the four channels. Reward does not use this."""
    meas = _as_vector(measurement)
    ref = _as_vector(target)
    return (meas - ref) / (ref + _EPS)


def _logsumexp(values: np.ndarray) -> float:
    m = float(np.max(values))
    return m + math.log(float(np.sum(np.exp(values - m))))


def _smooth_max(values: Sequence[float], weights: Sequence[float],
                alpha: float = -1.0) -> float:
    vals = np.asarray(values, dtype=float)
    wts = np.asarray(weights, dtype=float)
    if alpha == 0.0:
        return float(np.sum(vals * wts) / np.sum(wts))
    log_sw = np.log(np.maximum(wts, _EPS)) + vals * alpha
    log_sw = log_sw - _logsumexp(log_sw)
    return float(np.sum(vals * np.exp(log_sw)))


def _as_vector(data, keys: Sequence[str] = TARGET_KEYS) -> np.ndarray:
    if isinstance(data, Mapping):
        return np.array([float(data[k]) for k in keys], dtype=float)
    return np.asarray(data, dtype=float).ravel()[:len(keys)]


def channel_scores(measurement, target) -> list[float]:
    """Per-channel softplus score in 0..1, before the smooth-min."""
    rel = relative_errors(measurement, target)
    return [channel_score(float(rel[i]), SOFTPLUS[i]) for i in range(4)]


def compute_tracking_reward(measurement, target) -> float:
    """Four-channel relative-error softplus + smooth-max, scaled to 100."""
    parts = channel_scores(measurement, target)
    return float(_smooth_max(parts, REWARD_WEIGHTS, alpha=-1.0) * REWARD_SCALE)


def combine_step_reward(tracking: float, coil: float, voltage: float) -> float:
    """Percent-scale step reward before the simulator's reward_scale.

    The -20 floor is applied first. The survival bonus is added after that,
    so a living step is at least +5 even when tracking has already collapsed.
    """
    floored = max(REWARD_FLOOR, float(tracking) - float(coil) - float(voltage))
    return float(floored + SURVIVAL_BONUS)


class DinaTrackingReward:
    """Callable used by DinaSimulator.step (current-target relative error)."""

    def __init__(self, terminal_penalty: float = TERMINAL_PENALTY):
        self.terminal_reward = float(terminal_penalty)

    def reset(self) -> None:
        return None

    def __call__(self, observation=None, target=None, action=None,
                 terminated: bool = False, **kwargs) -> float:
        if terminated:
            return float(self.terminal_reward)
        return compute_tracking_reward(observation, target)
