"""Observation v3 for the r8 policy: r7's 24 values, plus distance from the inner wall.

Blocks, each clipped:

    e        4  target - measurement, delayed and noisy as in v2.
                Scaled by obs_scales.json and clipped to ±clip.
    dref     4  50 ms x target rate, same scale, clipped to ±clip.
    prev     6  previous total voltage, position inside the voltage box, ±1.
    coil     6  one current per coil pair. The sample with the larger absolute
                value, sign kept, divided by the hardware limit, clipped to ±1.2.
                Delayed 4 ms with 1% relative noise, same as the other measurements.
                The critic still sees the raw coil currents, without that noise.
    e_int    4  conditional integral of the same error. Integration time 100 ms,
                no leak, state clipped to ±int_clip scales (obs_scales.json is 5
                after the r8 precheck; a missing key still falls back to 3),
                cleared at episode start. A channel pauses when
                its |error| exceeds 2 scales. Every channel pauses when any
                voltage is at 98% of its box. Absolute targets are not in this vector.
    wall     1  (measured Rmin − limiter) / 0.020 m, clipped to 0–5. The
                measurement, not the target. Ip and kappa targets are not added.

Hardware limits (r6, decided): CS 30 kA, PF1–PF2 14 kA, PF3–PF10 12 kA.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

OBS_V3_DIM = 25
BLOCKS_V3 = ("e", "dref", "prev_action", "coil", "e_int", "wall_gap")
COIL_CLIP = 1.2
# Amperes. Index order is CS, PF1, PF2, ..., PF10. The 12th plant channel (VS) is unused.
COIL_LIMIT_A = np.array([
    30000.0,
    14000.0, 14000.0,
    12000.0, 12000.0, 12000.0, 12000.0,
    12000.0, 12000.0, 12000.0, 12000.0,
], dtype=float)
PAIR_COILS = ((0,), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10))
PAIR_LIMIT_A = np.array([30000.0, 14000.0, 12000.0, 12000.0, 12000.0, 12000.0], dtype=float)
# Half-width of each voltage box. Δu = ΔV / this, which is the normalized-action step
# under the fixed-slope map. CS box is about 1600 V wide.
VOLT_HALF_RANGE_V = np.array([800.0, 230.0, 172.0, 172.0, 348.0, 348.0], dtype=float)
_SCALE_FILE = Path(__file__).with_name("obs_scales.json")
_DEFAULTS = {
    "err_scale": [25.0, 0.020, 0.050, 0.1],
    "clip": 5.0,
    "tau_int_ms": 100.0,
    "int_mode": "conditional",
    "int_clip": 3.0,
    "pause_err_scales": 2.0,
    "pause_volt_frac": 0.98,
    "diff_ms": 5,
    "dref_tau_ms": 50.0,
}


def load_v3_scales(path: Path | None = None) -> dict:
    """Fixed v3 constants. They are written in the repo, never fitted to data."""
    source = Path(path) if path is not None else _SCALE_FILE
    out = dict(_DEFAULTS)
    if source.is_file():
        payload = json.loads(source.read_text(encoding="utf-8"))
        out.update(payload.get("v3") or {})
    out["err_scale"] = [float(v) for v in out["err_scale"]]
    return out


def _coil_vector(ipf) -> np.ndarray:
    coils = np.asarray(ipf, dtype=float).ravel()
    if coils.size < 11:
        coils = np.pad(coils, (0, 11 - coils.size))
    return coils[:11]


def coil_utilization(ipf) -> np.ndarray:
    """|I| / hardware limit for the 11 controlled coils. 1.0 is the limit."""
    return np.abs(_coil_vector(ipf)) / COIL_LIMIT_A


def pair_coil_obs(ipf) -> np.ndarray:
    """Six pair currents: larger |I| in the pair, sign kept, / limit, clip ±1.2."""
    coils = np.nan_to_num(_coil_vector(ipf), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros(6, dtype=float)
    for index, members in enumerate(PAIR_COILS):
        vals = coils[list(members)]
        chosen = vals[int(np.argmax(np.abs(vals)))]
        out[index] = chosen / PAIR_LIMIT_A[index]
    return np.clip(out, -COIL_CLIP, COIL_CLIP)


def current_limit_factor(ipf) -> tuple[float, bool]:
    """Tracking-score multiplier, and whether any coil is strictly over its limit.

    From 90% to 100% the multiplier falls linearly from 1 to 0. Over 100% the
    caller ends the episode; the multiplier is 0.
    """
    # A missing reading is not an over-limit. +inf is.
    util = np.nan_to_num(coil_utilization(ipf), nan=0.0, posinf=2.0, neginf=0.0)
    worst = float(np.max(util)) if util.size else 0.0
    if worst > 1.0:
        return 0.0, True
    if worst <= 0.9:
        return 1.0, False
    return float((1.0 - worst) / 0.1), False


class ErrorObservation:
    """Per-episode error state. Call reset() at episode start, then update() each step.

    r7 puts the conditional integral in the policy observation. The difference
    is still computed for inspection and is not packed.
    """

    def __init__(self, scales: dict | None = None, dt_ms: float = 1.0):
        cfg = dict(scales or load_v3_scales())
        self.scale = np.asarray(cfg["err_scale"], dtype=float)
        self.clip = float(cfg["clip"])
        self.tau_int_ms = float(cfg["tau_int_ms"])
        # Missing int_mode is the pre-integral low-pass, so an old run_meta
        # that never recorded the key still evaluates the way it trained.
        self.int_mode = str(cfg.get("int_mode") or "lowpass").strip().lower()
        self.tau_leak_ms = float(cfg.get("tau_leak_ms") or 1000.0)
        self.int_clip = float(cfg.get("int_clip") or 3.0)
        self.pause_err_scales = float(cfg.get("pause_err_scales") or 2.0)
        self.pause_volt_frac = float(cfg.get("pause_volt_frac") or 0.98)
        self.diff_ms = int(cfg["diff_ms"])
        self.dref_tau_ms = float(cfg["dref_tau_ms"])
        self.dt_ms = float(dt_ms)
        self._int = np.zeros(4)
        self.last_paused = np.zeros(4, dtype=bool)
        self.last_at_clip = np.zeros(4, dtype=bool)
        self._hist: deque = deque(maxlen=max(self.diff_ms, 1) + 1)

    def reset(self, err0) -> None:
        err0 = np.asarray(err0, dtype=float).ravel()[:4]
        self._int = np.zeros(4)
        self.last_paused = np.zeros(4, dtype=bool)
        self.last_at_clip = np.zeros(4, dtype=bool)
        self._hist = deque([err0.copy() for _ in range(self._hist.maxlen)],
                           maxlen=self._hist.maxlen)

    def update(self, err, volt_norm=None) -> None:
        err = np.asarray(err, dtype=float).ravel()[:4]
        if self.int_mode == "conditional":
            self._integrate_conditional(err, volt_norm)
        elif self.int_mode == "integral":
            # Leaky integrator kept so an old run_meta still replays. r7 does not use it.
            leak = self.dt_ms / max(self.tau_leak_ms, 1e-9)
            gain = self.dt_ms / max(self.tau_int_ms, 1e-9)
            limit = self.clip * self.scale
            self._int = np.clip(self._int * (1.0 - leak) + gain * err, -limit, limit)
        else:
            alpha = min(self.dt_ms / max(self.tau_int_ms, 1e-9), 1.0)
            self._int = self._int + alpha * (err - self._int)
            self.last_paused = np.zeros(4, dtype=bool)
            limit = self.clip
            norm = np.abs(self._int / np.maximum(self.scale, 1e-9))
            self.last_at_clip = norm >= (limit - 1e-6)
        if self.int_mode == "integral":
            self.last_paused = np.zeros(4, dtype=bool)
            norm = np.abs(self._int / np.maximum(self.scale, 1e-9))
            self.last_at_clip = norm >= (self.clip - 1e-6)
        self._hist.append(err.copy())

    def _integrate_conditional(self, err, volt_norm) -> None:
        """I += (dt / 100 ms) * e, with no leak. Pause, then clip to ±int_clip scales."""
        pause_all = False
        if volt_norm is not None:
            volts = np.asarray(volt_norm, dtype=float).ravel()
            if volts.size and np.any(np.abs(volts[:6]) >= self.pause_volt_frac):
                pause_all = True
        gain = self.dt_ms / max(self.tau_int_ms, 1e-9)
        limit = self.int_clip * self.scale
        paused = np.zeros(4, dtype=bool)
        for index in range(4):
            if pause_all or abs(float(err[index])) > self.pause_err_scales * float(self.scale[index]):
                paused[index] = True
                continue
            self._int[index] = self._int[index] + gain * float(err[index])
        self._int = np.clip(self._int, -limit, limit)
        self.last_paused = paused
        norm = np.abs(self._int / np.maximum(self.scale, 1e-9))
        self.last_at_clip = norm >= (self.int_clip - 1e-6)

    def blocks(self, target_rate_per_ms, prev_action, coil_obs=None) -> dict:
        err = self._hist[-1]
        oldest = self._hist[0]
        rate = np.asarray(target_rate_per_ms, dtype=float).ravel()[:4]
        action = np.asarray(prev_action, dtype=float).ravel()
        if action.size < 6:
            action = np.pad(action, (0, 6 - action.size))
        coil = np.zeros(6) if coil_obs is None else np.asarray(coil_obs, dtype=float).ravel()
        if coil.size < 6:
            coil = np.pad(coil, (0, 6 - coil.size))
        c = self.clip
        int_clip = self.int_clip if self.int_mode == "conditional" else c
        return {
            "e": np.clip(err / self.scale, -c, c),
            "e_int": np.clip(self._int / self.scale, -int_clip, int_clip),
            "e_diff": np.clip((err - oldest) / self.scale, -c, c),
            "dref": np.clip(self.dref_tau_ms * rate / self.scale, -c, c),
            "prev_action": np.clip(action[:6], -1.0, 1.0),
            "coil": np.clip(coil[:6], -COIL_CLIP, COIL_CLIP),
        }

    def compose(self, target_rate_per_ms, prev_action, coil_obs=None,
                rmin_m=None, wall_m=None) -> np.ndarray:
        from .wall import WALL_R_M, wall_gap

        parts = self.blocks(target_rate_per_ms, prev_action, coil_obs)
        gap = wall_gap(0.0 if rmin_m is None else rmin_m,
                       WALL_R_M if wall_m is None else wall_m)
        packed = np.concatenate(
            [parts[name] for name in BLOCKS_V3 if name != "wall_gap"] + [np.array([gap])]
        ).astype(np.float32)
        return np.nan_to_num(packed, nan=0.0, posinf=0.0, neginf=0.0)


def tracking_error(target, meas) -> np.ndarray:
    """e = target - measurement, [Ip kA, Rmin m, Rmax m, kappa]."""
    return np.asarray(target, dtype=float).ravel()[:4] - np.asarray(meas, dtype=float).ravel()[:4]
