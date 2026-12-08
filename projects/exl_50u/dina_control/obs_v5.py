"""Policy observation v5: the v4 25 values plus three conditional integrals.

    z_Ip, z_Rmin, z_Rmax   indices 25, 26, 27

κ is not integrated. The integral is pure inside an episode (no leak), cleared
in ``reset``, and held when the target is moving, the error is large, any
voltage is on the rail, or the coil that channel can push is past 0.90.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .critic_obs import CRITIC_DIM
from .obs_v4 import ABS_TARGET_DIM, compose_v4

OBS_V5_DIM = 28
OBS_V5_TOTAL = OBS_V5_DIM + CRITIC_DIM + ABS_TARGET_DIM
INTEGRAL_CHANNELS = ("ip", "rmin", "rmax")
_SCALE_FILE = Path(__file__).with_name("obs_scales.json")
_INTEGRAL_DEFAULTS = {
    "channels": list(INTEGRAL_CHANNELS),
    "tau_ms": 100.0,
    "leak": None,
    "clip": 3.0,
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
        # The shared file now records v7 (same channels, clip 5). A v5
        # integrator keeps clip 3 unless the file is still an Ip/Rmin/Rmax
        # record at clip 3.
        try:
            stored_clip = None if stored.get("clip") is None else float(stored.get("clip"))
        except (TypeError, ValueError):
            stored_clip = None
        clip_ok = stored_clip is None or abs(stored_clip - 3.0) < 1e-6
        if (not channels or channels == list(INTEGRAL_CHANNELS)) and clip_ok:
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


def resolved_obs_version(meta: dict | None) -> str:
    """Pick the observation from the recorded integral channels.

    No integral block stays on the 25-d observation: ``obs_version`` v5, v6 or
    v7 without that block is treated as v4 so a partial meta cannot widen the
    policy. ``ip/rmin/rmax`` at clip 3 is v5, ``ip/kappa/rmax`` at clip 5 is
    v6, and ``ip/rmin/rmax`` at clip 5 is v7. An r5 or r6 checkpoint therefore
    still evaluates as its own version.
    """
    meta = dict(meta or {})
    sim = meta.get("simulator") if isinstance(meta.get("simulator"), dict) else {}
    integral = meta.get("integral")
    if integral is None:
        integral = sim.get("integral")
    version = str(meta.get("obs_version") or sim.get("obs_version") or "v1").lower()
    if not isinstance(integral, dict) or not integral:
        return "v4" if version in ("v5", "v6", "v7") else version
    channels = [str(item).lower() for item in (integral.get("channels") or [])]
    try:
        clip = None if integral.get("clip") is None else float(integral.get("clip"))
    except (TypeError, ValueError):
        clip = None
    if "kappa" in channels:
        return "v6"
    if "rmin" in channels:
        if clip is not None and clip >= 4.5:
            return "v7"
        return "v5"
    if version == "v7":
        return "v7"
    if version == "v6":
        return "v6"
    if version in ("v4", "v5"):
        return "v5"
    return version


def _pad(values, width: int) -> np.ndarray:
    data = np.nan_to_num(np.asarray(values, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if data.size < width:
        data = np.pad(data, (0, width - data.size))
    return data[:width]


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

    def reset(self) -> None:
        self.z[:] = 0.0
        self.gate[:] = 0.0

    def _gate(self, e_hat: np.ndarray, dref: np.ndarray, prev: np.ndarray,
              coil: np.ndarray) -> np.ndarray:
        volt_ok = bool(np.all(np.abs(prev) < self.pause_volt))
        ip_coil_ok = abs(float(coil[0])) < self.pause_coil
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
        """Advance one millisecond. A closed gate holds z; it does not decay."""
        error = _pad(e_hat, 3)
        rate = _pad(dref, 3)
        voltage = _pad(prev, 6)
        coils = _pad(coil, 11)
        self.gate = self._gate(error, rate, voltage, coils)
        step = self.gate * (self.dt_ms / self.tau_ms) * error
        self.z = np.clip(self.z + step, -self.clip, self.clip)
        return self.value()

    def value(self) -> np.ndarray:
        return self.z.astype(np.float32).copy()


def compose_v5(err, target_rate_per_ms, prev_action, coil_norm, z,
               scales: dict | None = None) -> np.ndarray:
    """v4's 25 values followed by the 3-d integrator state."""
    base = compose_v4(err, target_rate_per_ms, prev_action, coil_norm, scales)
    extra = np.clip(_pad(z, 3), -3.0, 3.0).astype(np.float32)
    return np.concatenate([base, extra]).astype(np.float32)
