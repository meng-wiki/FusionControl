"""Observation v3: tracking error only (plan section 2.1).

e = target - measurement, with the measurement delayed and noisy as in v2.
Blocks, each scaled by the fixed constants in obs_scales.json and clipped:

    e        4  absolute error
    e_int    4  error integral. int_mode=integral (obs_scales.json):
                I <- clip(I*(1-dt/tau_leak) + (dt/T_I)*e, ±clip*scale)
                T_I = tau_int_ms, tau_leak = tau_leak_ms. Output is clip(I/scale, ±clip).
                A config with no int_mode keeps the old low-pass
                I <- I + (dt/tau_int)*(e - I), whose steady state is e itself.
    e_diff   4  e(t) - e(t - diff_ms)
    dref     4  dref_tau_ms x target rate, fixed scale (not divided by target)
    prev     6  previous total voltage, normalized on the voltage box

No target, no absolute measurement, no coil current. 22 values in total.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

OBS_V3_DIM = 22
BLOCKS_V3 = ("e", "e_int", "e_diff", "dref", "prev_action")
_SCALE_FILE = Path(__file__).with_name("obs_scales.json")
_DEFAULTS = {
    "err_scale": [25.0, 0.020, 0.050, 0.1],
    "clip": 5.0,
    "tau_int_ms": 50.0,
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


class ErrorObservation:
    """Per-episode error state. Call reset() at episode start, then update() each step."""

    def __init__(self, scales: dict | None = None, dt_ms: float = 1.0):
        cfg = dict(scales or load_v3_scales())
        self.scale = np.asarray(cfg["err_scale"], dtype=float)
        self.clip = float(cfg["clip"])
        self.tau_int_ms = float(cfg["tau_int_ms"])
        # Missing int_mode is the pre-integral low-pass, so an old run_meta
        # that never recorded the key still evaluates the way it trained.
        self.int_mode = str(cfg.get("int_mode") or "lowpass").strip().lower()
        self.tau_leak_ms = float(cfg.get("tau_leak_ms") or 1000.0)
        self.diff_ms = int(cfg["diff_ms"])
        self.dref_tau_ms = float(cfg["dref_tau_ms"])
        self.dt_ms = float(dt_ms)
        self._int = np.zeros(4)
        self._hist: deque = deque(maxlen=max(self.diff_ms, 1) + 1)

    def reset(self, err0) -> None:
        err0 = np.asarray(err0, dtype=float).ravel()[:4]
        self._int = np.zeros(4)
        self._hist = deque([err0.copy() for _ in range(self._hist.maxlen)],
                           maxlen=self._hist.maxlen)

    def update(self, err) -> None:
        err = np.asarray(err, dtype=float).ravel()[:4]
        if self.int_mode == "integral":
            leak = self.dt_ms / max(self.tau_leak_ms, 1e-9)
            gain = self.dt_ms / max(self.tau_int_ms, 1e-9)
            limit = self.clip * self.scale
            self._int = np.clip(self._int * (1.0 - leak) + gain * err, -limit, limit)
        else:
            alpha = min(self.dt_ms / max(self.tau_int_ms, 1e-9), 1.0)
            self._int = self._int + alpha * (err - self._int)
        self._hist.append(err.copy())

    def blocks(self, target_rate_per_ms, prev_action) -> dict:
        err = self._hist[-1]
        oldest = self._hist[0]
        rate = np.asarray(target_rate_per_ms, dtype=float).ravel()[:4]
        action = np.asarray(prev_action, dtype=float).ravel()
        if action.size < 6:
            action = np.pad(action, (0, 6 - action.size))
        c = self.clip
        return {
            "e": np.clip(err / self.scale, -c, c),
            "e_int": np.clip(self._int / self.scale, -c, c),
            "e_diff": np.clip((err - oldest) / self.scale, -c, c),
            "dref": np.clip(self.dref_tau_ms * rate / self.scale, -c, c),
            "prev_action": np.clip(action[:6], -1.0, 1.0),
        }

    def compose(self, target_rate_per_ms, prev_action) -> np.ndarray:
        parts = self.blocks(target_rate_per_ms, prev_action)
        return np.concatenate([parts[name] for name in BLOCKS_V3]).astype(np.float32)


def tracking_error(target, meas) -> np.ndarray:
    """e = target - measurement, [Ip kA, Rmin m, Rmax m, kappa]."""
    return np.asarray(target, dtype=float).ravel()[:4] - np.asarray(meas, dtype=float).ravel()[:4]
