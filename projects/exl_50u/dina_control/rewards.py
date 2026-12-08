"""Percent-scale DINA tracking reward (perfect match = 100).

Relative error uses the *current* target as the denominator. Softplus and
smooth-max match HFM (`reward_softplus` + `combiner_smooth_max(alpha=-1)`),
then scale by 100. Softplus is applied to the relative error itself so the
score is 100 when all four channels match.
"""
from __future__ import annotations

import math
import os
from typing import Mapping, Sequence

import numpy as np

from .references import TARGET_KEYS

# ē4 is the equal-weight mean of the four relative errors, so the reward uses
# the same width and the same weight on every channel. r15 起窄项 bad 收回 0.050
# （同 r13），四路仍同宽同权。wide_bad stays 0.250.
REWARD_WEIGHTS = (1.0, 1.0, 1.0, 1.0)
SOFTPLUS = (
    {"good": 0.0, "bad": 0.050, "wide_bad": 0.250},
    {"good": 0.0, "bad": 0.050, "wide_bad": 0.250},
    {"good": 0.0, "bad": 0.050, "wide_bad": 0.250},
    {"good": 0.0, "bad": 0.050, "wide_bad": 0.250},
)
# Curriculum endpoints. Level 0/0.5/0.75/1 maps to -600/-1800/-2400/-3000.
TERMINAL_SCHEDULE = (-600.0, -3000.0)
TERMINAL_PENALTY = float(TERMINAL_SCHEDULE[1])
REWARD_SCALE = 100.0
REWARD_FLOOR = -20.0
SURVIVAL_BONUS = 25.0
# Flat-top sustained-bias penalty. One shared gate, three channels, each
# capped at 2 scales. Ip is weighted 2, Rmax and kappa 4, so the step
# deduction is at most 20. Applied before the -20 floor. The gate is shut
# until the flat-top has held 30 ms and the episode is at least 100 ms old;
# outside it the means are cleared.
BIAS_CHANNELS = ("ip", "rmax", "kappa")
BIAS_SOURCE_INDEX = (0, 2, 3)
BIAS_TAU_MS = 30.0
BIAS_COEFF = (2.0, 4.0, 4.0)
BIAS_CAP = 2.0
BIAS_DREF = 0.5
BIAS_FLAT_HOLD_MS = 30.0
BIAS_MIN_ELAPSED_MS = 100.0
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
                "wide_bad": params["wide_bad"],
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


def _bias_rmin_on() -> bool:
    return os.environ.get("DINA_BIAS_RMIN", "").strip().lower() in ("1", "true", "yes", "on")


def bias_profile() -> str:
    """``s`` is the four-channel heavy profile. ``rmin`` is variant N. ``n0`` is three channels."""
    raw = os.environ.get("DINA_BIAS_PROFILE", "").strip().lower()
    if raw == "s":
        return "s"
    if _bias_rmin_on():
        return "rmin"
    return "n0"


# Ip, Rmin, Rmax, κ. Each |m| is still capped at 2. The gate is unchanged.
S_BIAS_COEFF = (6.0, 4.0, 8.0, 10.0)
RMIN_BIAS_COEFF = (2.0, 4.0, 4.0, 4.0)


def _bias_coeff(index: int) -> float:
    coeffs = BIAS_COEFF
    if isinstance(coeffs, (int, float)):
        return float(coeffs)
    if index < len(coeffs):
        return float(coeffs[index])
    return float(coeffs[-1])


def bias_penalty(means, gate=1.0) -> float:
    """``G * Σ c_k min(|m_k|, 2)`` with c = (2, 4, 4). Three channels at the cap deduct 20."""
    try:
        opened = float(gate) >= 0.5
    except (TypeError, ValueError):
        opened = False
    if not opened:
        return 0.0
    total = 0.0
    values = list(means)
    if len(values) >= 4:
        # Ip, Rmin, Rmax, κ. Each |m| is capped at 2.
        coeffs = S_BIAS_COEFF if bias_profile() == "s" else RMIN_BIAS_COEFF
        for index, coeff in enumerate(coeffs):
            value = float(values[index]) if index < len(values) else 0.0
            if not math.isfinite(value):
                value = 0.0
            total += float(coeff) * min(abs(value), BIAS_CAP)
        return float(total)
    for index in range(3):
        value = float(values[index]) if index < len(values) else 0.0
        if not math.isfinite(value):
            value = 0.0
        total += _bias_coeff(index) * min(abs(value), BIAS_CAP)
    return float(total)


class BiasTracker:
    """30 ms exponential mean of the true Ip / Rmax / κ error.

    ``epsilon`` is (target − true measurement) / scale, with no delay and no
    noise. ``dref`` is the same 4-vector the policy sees (50 ms × target rate
    / scale). One gate covers all four channels: it opens only after every
    |dref| has stayed ≤ 0.5 for 30 ms and the episode is at least 100 ms old.
    Outside the gate the means are cleared, so a flat-top does not inherit
    the ramp bias.
    """

    def __init__(self, err_scale, tau_ms: float = BIAS_TAU_MS, dt_ms: float = 1.0):
        scale = np.asarray(err_scale, dtype=float).ravel()
        if scale.size < 4:
            scale = np.pad(scale, (0, 4 - scale.size), constant_values=1.0)
        self.scale = np.maximum(np.abs(scale[:4]), 1e-9)
        self.tau_ms = float(tau_ms)
        self.dt_ms = float(dt_ms)
        self.m = np.zeros(4 if bias_profile() in ("s", "rmin") else 3, dtype=float)
        self.gate = 0.0
        self.flat_ms = 0.0
        self.elapsed_ms = 0.0
        self.last_b = 0.0

    def reset(self) -> None:
        self.m[:] = 0.0
        self.gate = 0.0
        self.flat_ms = 0.0
        self.elapsed_ms = 0.0
        self.last_b = 0.0

    def _flat(self, rate: np.ndarray) -> bool:
        if rate.size < 4 or not np.all(np.isfinite(rate[:4])):
            return False
        return bool(np.all(np.abs(rate[:4]) <= BIAS_DREF))

    def update(self, true_err, dref) -> tuple[np.ndarray, float]:
        error = np.asarray(true_err, dtype=float).ravel()
        rate = np.asarray(dref, dtype=float).ravel()
        if error.size < 4:
            error = np.pad(error, (0, 4 - error.size))
        if rate.size < 4:
            rate = np.pad(rate, (0, 4 - rate.size))
        epsilon = np.array(
            [float(error[index]) / float(self.scale[index]) for index in BIAS_SOURCE_INDEX],
            dtype=float,
        )
        if self.m.size == 4:
            return self._update_four(error, rate)
        self.elapsed_ms += self.dt_ms
        if self._flat(rate):
            self.flat_ms += self.dt_ms
        else:
            self.flat_ms = 0.0
        opened = (
            self.flat_ms >= BIAS_FLAT_HOLD_MS
            and self.elapsed_ms >= BIAS_MIN_ELAPSED_MS
        )
        self.gate = 1.0 if opened else 0.0
        if not opened:
            self.m[:] = 0.0
        else:
            alpha = self.dt_ms / self.tau_ms
            self.m = self.m + alpha * (epsilon - self.m)
        self.last_b = bias_penalty(self.m, self.gate)
        return self.m.copy(), float(self.last_b)

    def _update_four(self, error: np.ndarray, rate: np.ndarray):
        """Ip, Rmin, Rmax, κ. Same gate as the three-channel tracker."""
        index = (0, 1, 2, 3)
        epsilon = np.array(
            [float(error[i]) / float(self.scale[i]) for i in index],
            dtype=float,
        )
        self.elapsed_ms += self.dt_ms
        if self._flat(rate):
            self.flat_ms += self.dt_ms
        else:
            self.flat_ms = 0.0
        opened = (
            self.flat_ms >= BIAS_FLAT_HOLD_MS
            and self.elapsed_ms >= BIAS_MIN_ELAPSED_MS
        )
        self.gate = 1.0 if opened else 0.0
        if not opened:
            self.m[:] = 0.0
        else:
            alpha = self.dt_ms / self.tau_ms
            self.m = self.m + alpha * (epsilon - self.m)
        self.last_b = bias_penalty(self.m, self.gate)
        return self.m.copy(), float(self.last_b)


def combine_step_reward(tracking: float, coil: float, voltage: float,
                        bias: float = 0.0) -> float:
    """Percent-scale step reward before the simulator's reward_scale.

    The sustained-bias term is deducted with the coil and voltage penalties.
    The -20 floor is applied after that. The survival bonus is added after
    the floor, so a living step is at least +5 even when tracking has collapsed.
    """
    floored = max(
        REWARD_FLOOR,
        float(tracking) - float(coil) - float(voltage) - float(bias),
    )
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
