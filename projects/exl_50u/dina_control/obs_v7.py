"""Policy observation v7: v4's 25 values plus Ip, Rmin and Rmax integrals.

    z_Ip, z_Rmin, z_Rmax   indices 25, 26, 27

z_κ is a fourth conditional integral with the same constants and pause
gates. It is appended after the whole observation, so columns 0–87 stay
where r19 put them. The policy reads it through a separate bypass weight.
The critic does not.

The integral is pure inside an episode (no leak), cleared in ``reset``,
and held when that channel's target is moving, the error is large, any
voltage is on the rail, or the coil that channel can push is past 0.90.
κ uses the shape-coil gate, the same one as Rmin and Rmax. The clip is
the spec value (±5).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .critic_obs import CRITIC_DIM
from .obs_v4 import ABS_TARGET_DIM, compose_v4

OBS_V7_DIM = 28
BIAS_EMA_DIM = 3
BIAS_GATE_DIM = 2
CRITIC_V7_DIM = CRITIC_DIM + BIAS_EMA_DIM + BIAS_GATE_DIM
# r19 body, then one trailing z_κ. The body width stays 88.
OBS_V7_BODY = OBS_V7_DIM + CRITIC_V7_DIM + ABS_TARGET_DIM
OBS_V7_TOTAL = OBS_V7_BODY + 1
INTEGRAL_CHANNELS = ("ip", "rmin", "rmax")
# ê and dref are 4-vectors (Ip, Rmin, Rmax, κ). The three integrals take
# items 0, 1 and 2, in that channel order.
_SOURCE_INDEX = (0, 1, 2)
_SCALE_FILE = Path(__file__).with_name("obs_scales.json")
_INTEGRAL_DEFAULTS = {
    "channels": list(INTEGRAL_CHANNELS),
    "tau_ms": 100.0,
    "leak": None,
    "clip": 5.0,
    "pause_dref": 0.5,
    "pause_err": 4.0,
    "pause_volt": 0.98,
    "pause_coil": 0.90,
    "dt_ms": 1.0,
}


def load_integral(path: Path | None = None) -> dict:
    """Fixed integral constants. Written in the repo, not fitted."""
    source = Path(path) if path is not None else _SCALE_FILE
    out = dict(_INTEGRAL_DEFAULTS)
    out["channels"] = list(INTEGRAL_CHANNELS)
    if source.is_file():
        payload = json.loads(source.read_text(encoding="utf-8"))
        stored = payload.get("integral") or {}
        channels = [str(item).lower() for item in (stored.get("channels") or [])]
        if not channels or channels == list(INTEGRAL_CHANNELS):
            out.update(stored)
    out["channels"] = list(INTEGRAL_CHANNELS)
    out["leak"] = None
    out["tau_ms"] = float(out["tau_ms"])
    out["clip"] = float(out["clip"])
    out["pause_dref"] = float(out["pause_dref"])
    out["pause_err"] = float(out["pause_err"])
    out["pause_volt"] = float(out["pause_volt"])
    out["pause_coil"] = float(out["pause_coil"])
    out["dt_ms"] = float(out.get("dt_ms", 1.0))
    return out


def integral_meta(spec: dict | None = None) -> dict:
    """The ``run_meta.json`` / fingerprint record. ``leak`` stays null."""
    cfg = dict(spec or load_integral())
    return {
        "channels": list(INTEGRAL_CHANNELS),
        "tau_ms": float(cfg["tau_ms"]),
        "leak": None,
        "clip": float(cfg["clip"]),
        "pause_dref": float(cfg["pause_dref"]),
        "pause_err": float(cfg["pause_err"]),
        "pause_volt": float(cfg["pause_volt"]),
        "pause_coil": float(cfg["pause_coil"]),
    }


def _pad(values, width: int) -> np.ndarray:
    data = np.nan_to_num(np.asarray(values, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if data.size < width:
        data = np.pad(data, (0, width - data.size))
    return data[:width]


def _pick(values) -> np.ndarray:
    """Ip, Rmin, Rmax from a 4-vector laid out as Ip, Rmin, Rmax, κ."""
    full = _pad(values, 4)
    return np.array([full[index] for index in _SOURCE_INDEX], dtype=float)


class ErrorIntegrator:
    """Three-channel conditional integrator. State is clipped, not leaked."""

    def __init__(self, spec: dict | None = None):
        cfg = load_integral()
        if spec:
            for key in ("tau_ms", "clip", "pause_dref", "pause_err", "pause_volt",
                        "pause_coil", "dt_ms"):
                if key in spec and spec[key] is not None:
                    cfg[key] = spec[key]
        self.channels = tuple(INTEGRAL_CHANNELS)
        self.tau_ms = float(cfg["tau_ms"])
        self.clip = float(cfg["clip"])
        self.pause_dref = float(cfg["pause_dref"])
        self.pause_err = float(cfg["pause_err"])
        self.pause_volt = float(cfg["pause_volt"])
        self.pause_coil = float(cfg["pause_coil"])
        self.dt_ms = float(cfg.get("dt_ms", 1.0))
        self.z = np.zeros(3, dtype=float)
        self.gate = np.zeros(3, dtype=float)
        self.z_kappa = 0.0
        self.kappa_gate = 0.0

    def reset(self) -> None:
        self.z[:] = 0.0
        self.gate[:] = 0.0
        self.z_kappa = 0.0
        self.kappa_gate = 0.0

    def _gate(self, e_hat: np.ndarray, dref: np.ndarray, prev: np.ndarray,
              coil: np.ndarray) -> np.ndarray:
        volt_ok = bool(np.all(np.abs(prev) < self.pause_volt))
        ip_coil_ok = abs(float(coil[0])) < self.pause_coil
        # Rmin and Rmax both look at PF1–PF10. Ip looks at CS only.
        shape_coil_ok = bool(np.all(np.abs(coil[1:]) < self.pause_coil))
        gate = np.zeros(3, dtype=float)
        for index in range(3):
            coil_ok = ip_coil_ok if index == 0 else shape_coil_ok
            active = (
                abs(float(dref[index])) <= self.pause_dref
                and abs(float(e_hat[index])) <= self.pause_err
                and volt_ok
                and coil_ok
            )
            gate[index] = 1.0 if active else 0.0
        return gate

    def update(self, e_hat, dref, prev, coil) -> np.ndarray:
        """Advance one millisecond. ``e_hat`` and ``dref`` are the 4-vectors.

        A closed gate holds z; it does not decay.
        """
        error = _pick(e_hat)
        rate = _pick(dref)
        voltage = _pad(prev, 6)
        coils = _pad(coil, 11)
        self.gate = self._gate(error, rate, voltage, coils)
        step = self.gate * (self.dt_ms / self.tau_ms) * error
        self.z = np.clip(self.z + step, -self.clip, self.clip)
        self._advance_kappa(e_hat, dref, voltage, coils)
        return self.value()

    def _advance_kappa(self, e_hat, dref, voltage, coils) -> None:
        """Same pause rule as Rmin/Rmax: PF1–PF10, not CS."""
        error = _pad(e_hat, 4)
        rate = _pad(dref, 4)
        volt_ok = bool(np.all(np.abs(voltage) < self.pause_volt))
        shape_coil_ok = bool(np.all(np.abs(coils[1:]) < self.pause_coil))
        active = (
            abs(float(rate[3])) <= self.pause_dref
            and abs(float(error[3])) <= self.pause_err
            and volt_ok
            and shape_coil_ok
        )
        self.kappa_gate = 1.0 if active else 0.0
        step = self.kappa_gate * (self.dt_ms / self.tau_ms) * float(error[3])
        self.z_kappa = float(np.clip(self.z_kappa + step, -self.clip, self.clip))

    def value(self) -> np.ndarray:
        return self.z.astype(np.float32).copy()

    def kappa_value(self) -> float:
        return float(np.float32(self.z_kappa))


def kappa_tail(obs, z_kappa, clip: float | None = None) -> np.ndarray:
    """Append z_κ. The leading columns are copied through unchanged."""
    body = np.asarray(obs, dtype=np.float32).ravel()
    limit = float(load_integral()["clip"] if clip is None else clip)
    value = float(np.clip(float(z_kappa), -limit, limit))
    return np.concatenate([body, np.array([value], dtype=np.float32)])


def compose_v7(err, target_rate_per_ms, prev_action, coil_norm, z,
               scales: dict | None = None, clip: float | None = None) -> np.ndarray:
    """v4's 25 values followed by the 3-d integrator state, clipped by the spec."""
    base = compose_v4(err, target_rate_per_ms, prev_action, coil_norm, scales)
    limit = float(load_integral()["clip"] if clip is None else clip)
    extra = np.clip(_pad(z, 3), -limit, limit).astype(np.float32)
    return np.concatenate([base, extra]).astype(np.float32)


def bias_obs_block(values, clip: float = 5.0) -> np.ndarray:
    """Critic-only m_Ip, m_Rmax, m_κ. Scale is 1; values sit on ±clip."""
    data = _pad(values, BIAS_EMA_DIM)
    return np.clip(data, -float(clip), float(clip)).astype(np.float32)


def bias_gate_block(gate, flat_ms) -> np.ndarray:
    """Critic-only gate G and min(T_flat / 100 ms, 1)."""
    try:
        opened = 1.0 if float(gate) >= 0.5 else 0.0
    except (TypeError, ValueError):
        opened = 0.0
    try:
        held = float(flat_ms) / 100.0
    except (TypeError, ValueError):
        held = 0.0
    if held != held:
        held = 0.0
    held = min(max(held, 0.0), 1.0)
    return np.array([opened, held], dtype=np.float32)
