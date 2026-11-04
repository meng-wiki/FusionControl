"""Policy observation v4: 25 values (plan section 3).

    e      4   (target - delayed noisy measurement) / fixed scale, clip ±5
    dref   4   50 ms * target rate / the same scale, clip ±5
    prev   6   previous commanded voltage on the voltage box, clip ±1
    coil  11   previous port current / limit, sign kept, clip ±1.2

No error integral, no error difference, no absolute target. The 1% relative
current noise is applied by the simulator before ``coil_norm`` is passed in,
and is not delayed.
"""
from __future__ import annotations

import numpy as np

from .coil_limits import COIL_LIMIT_A
from .critic_obs import CRITIC_DIM
from .obs_v3 import load_v3_scales

OBS_V4_DIM = 25
ABS_TARGET_DIM = 4
OBS_V4_TOTAL = OBS_V4_DIM + CRITIC_DIM + ABS_TARGET_DIM
COIL_OBS_CLIP = 1.2
COIL_OBS_NOISE = 0.01


def coil_observation(ipf_a, rng=None, noise_std: float = COIL_OBS_NOISE,
                     limits=None) -> np.ndarray:
    """Signed ``I / limit`` with optional relative Gaussian noise, clip ±1.2."""
    amps = np.asarray(ipf_a, dtype=float).ravel()
    if amps.size < 11:
        amps = np.pad(amps, (0, 11 - amps.size))
    amps = amps[:11].astype(float, copy=True)
    std = float(noise_std)
    if rng is not None and std > 0.0:
        amps = amps * (1.0 + std * np.asarray(rng.normal(0.0, 1.0, size=11), dtype=float))
    limit = np.asarray(COIL_LIMIT_A if limits is None else limits, dtype=float).ravel()[:11]
    return np.clip(amps / np.maximum(limit, 1.0), -COIL_OBS_CLIP, COIL_OBS_CLIP).astype(np.float32)


def _finite_clip(values, limit: float) -> np.ndarray:
    """``nan`` becomes 0 and ±inf sit on the rails, then the value is clipped."""
    rail = float(limit)
    data = np.asarray(values, dtype=float)
    data = np.nan_to_num(data, nan=0.0, posinf=rail, neginf=-rail)
    return np.clip(data, -rail, rail)


def compose_v4(err, target_rate_per_ms, prev_action, coil_norm, scales: dict | None = None) -> np.ndarray:
    """Stack the four blocks. ``coil_norm`` is already scaled and noised."""
    cfg = scales or load_v3_scales()
    scale = np.asarray(cfg["err_scale"], dtype=float).ravel()[:4]
    clip = float(cfg.get("clip", 5.0))
    tau = float(cfg.get("dref_tau_ms", 50.0))
    error = np.asarray(err, dtype=float).ravel()[:4]
    rate = np.asarray(target_rate_per_ms, dtype=float).ravel()[:4]
    prev = np.asarray(prev_action, dtype=float).ravel()
    if prev.size < 6:
        prev = np.pad(prev, (0, 6 - prev.size))
    coils = np.asarray(coil_norm, dtype=float).ravel()
    if coils.size < 11:
        coils = np.pad(coils, (0, 11 - coils.size))
    parts = [
        _finite_clip(error / scale, clip),
        _finite_clip(tau * rate / scale, clip),
        _finite_clip(prev[:6], 1.0),
        _finite_clip(coils[:11], COIL_OBS_CLIP),
    ]
    return np.concatenate(parts).astype(np.float32)
