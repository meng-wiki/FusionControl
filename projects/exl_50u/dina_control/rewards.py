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

# Ip, Rmin, Rmax, kappa. Kappa weight is 1.0, same as Rmax, below Ip.
REWARD_WEIGHTS = (1.5, 1.0, 1.0, 1.0)
# Rmax is scored in metres (absolute=True): full near 0.01 m, narrow bad
# 0.05 m, wide bad 0.12 m. Kappa is asymmetric and depends on the phase.
# The high side is "bad" at 10% on the ramp and at 5% on the flat top.
# The low side stays at 10%. SOFTPLUS[3] is the flat-top spec.
SOFTPLUS = (
    {"good": 0.0, "bad": 0.06, "wide_bad": 0.25},
    {"good": 0.001, "bad": 0.1},
    {"good": 0.01, "bad": 0.05, "wide_bad": 0.12, "absolute": True},
    {"good": 0.005, "bad": 0.10, "bad_high": 0.05, "bad_low": 0.10},
)
KAPPA_FLAT = SOFTPLUS[3]
KAPPA_RAMP = {"good": 0.005, "bad": 0.10, "bad_high": 0.10, "bad_low": 0.10}
TERMINAL_PENALTY = -1000.0
REWARD_SCALE = 100.0
_EPS = 1e-10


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
    """Narrow softplus, or a 50/50 blend when spec has wide_bad.

    A positive error is the high side. bad_high / bad_low pick that side's
    narrow threshold; the stored ``bad`` is only the fallback.
    """
    signed = float(error)
    if "bad_high" in spec and "bad_low" in spec:
        bad = float(spec["bad_high"] if signed > 0.0 else spec["bad_low"])
    else:
        bad = float(spec["bad"])
    narrow = _softplus(signed, spec["good"], bad)
    wide_bad = spec.get("wide_bad")
    if wide_bad is None:
        return narrow
    return 0.5 * narrow + 0.5 * _softplus(signed, spec["good"], float(wide_bad))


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


def tracking_channel_errors(measurement, target) -> np.ndarray:
    """Signed errors the reward sees. Rmax is metres; the other three are relative."""
    meas = _as_vector(measurement)
    ref = _as_vector(target)
    rel = relative_errors(meas, ref)
    out = np.array(rel, dtype=float, copy=True)
    out[2] = float(meas[2] - ref[2])
    return out


def kappa_spec(phase: str | None) -> dict:
    """Ramp high side is bad at 10%. Flat-top high side is bad at 5%."""
    if str(phase or "flat") == "ramp":
        return KAPPA_RAMP
    return KAPPA_FLAT


def compute_tracking_reward(measurement, target, phase: str | None = "flat",
                            apply_wall: bool = True, shot=None) -> float:
    """Softplus + smooth-max, scaled to 100. Rmax uses metres.

    Kappa's high side follows the phase. On the flat top, a target Rmin at
    least 0.293 m with a true Rmin inside 0.277 m multiplies the score by 0.7.
    """
    from .wall import WALL_SCORE_FACTOR, flat_wall_contact

    errors = tracking_channel_errors(measurement, target)
    specs = (SOFTPLUS[0], SOFTPLUS[1], SOFTPLUS[2], kappa_spec(phase))
    parts = [channel_score(errors[i], specs[i]) for i in range(4)]
    score = float(_smooth_max(parts, REWARD_WEIGHTS, alpha=-1.0) * REWARD_SCALE)
    meas = _as_vector(measurement)
    ref = _as_vector(target)
    if apply_wall and flat_wall_contact(phase, meas[1], ref[1], shot):
        score *= WALL_SCORE_FACTOR
    return score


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
        return compute_tracking_reward(
            observation, target, phase=kwargs.get("phase"),
            apply_wall=bool(kwargs.get("apply_wall", True)),
            shot=kwargs.get("shot"))
