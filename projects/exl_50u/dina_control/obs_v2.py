"""Observation v2: relative error, reference rate, shape, coil current, last action.

There is no time feature. That is intentional, so the policy cannot treat the
reference clock as a shortcut for the plasma state.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .references import SHAPE_RANGES

DEFAULT_BLOCKS = ("err", "dref", "ref_shape", "ipf", "prev_action")
BLOCK_DIMS = {
    "err": 4,
    "dref": 4,
    "ref_shape": 3,
    "ref_ip": 1,
    "ipf": 11,
    "prev_action": 6,
}
_SCALE_FILE = Path(__file__).with_name("obs_scales.json")


PF34_COILS = (3, 4)


def dead_coils(pf34: bool | None = None) -> tuple[int, ...]:
    """I_PF channels left out of the observation. PF3/PF4 only when they are open."""
    if pf34 is None:
        pf34 = os.environ.get("DINA_PF34", "1").strip().lower() in ("1", "true", "yes", "on")
    return () if pf34 else PF34_COILS


def obs_dim(blocks, pf34: bool | None = None) -> int:
    dims = dict(BLOCK_DIMS)
    dims["ipf"] = 11 - len(dead_coils(pf34))
    return int(sum(dims[b] for b in blocks))


def load_ipf_scale() -> np.ndarray:
    if _SCALE_FILE.is_file():
        payload = json.loads(_SCALE_FILE.read_text(encoding="utf-8"))
        scale = np.asarray(payload["ipf_scale_A"], dtype=float).ravel()
        if scale.size >= 11:
            return scale[:11]
    return np.full(11, 1.0e4)


def compose_v2(blocks, meas_obs, target, target_rate_per_ms, ipf_obs, prev_action,
               ipf_scale, tau_ms: float = 50.0, skip_coils=()) -> np.ndarray:
    """Stack the requested blocks. meas_obs and target are [Ip kA, Rmin, Rmax, kappa]."""
    parts = []
    meas = np.asarray(meas_obs, dtype=float).ravel()
    ref_vec = np.asarray(target, dtype=float).ravel()
    rate = np.asarray(target_rate_per_ms, dtype=float).ravel()
    scale = np.maximum(np.abs(np.asarray(ipf_scale, dtype=float).ravel()), 1.0)
    ref = np.maximum(np.abs(ref_vec), 1e-6)
    if "err" in blocks:
        parts.append(np.clip((meas[:4] - ref_vec[:4]) / ref[:4], -1.0, 1.0))
    if "dref" in blocks:
        parts.append(np.clip(float(tau_ms) * rate[:4] / ref[:4], -1.0, 1.0))
    if "ref_shape" in blocks:
        c = np.array([(lo + hi) / 2 for lo, hi in SHAPE_RANGES.values()])
        h = np.array([(hi - lo) / 2 for lo, hi in SHAPE_RANGES.values()])
        parts.append((ref_vec[1:4] - c) / np.maximum(h, 1e-6))
    if "ref_ip" in blocks:
        parts.append(np.array([ref_vec[0] / 500.0]))
    if "ipf" in blocks:
        coils = np.asarray(ipf_obs, dtype=float).ravel()
        if coils.size < 11:
            coils = np.pad(coils, (0, 11 - coils.size))
        keep = [k for k in range(11) if k not in tuple(skip_coils)]
        parts.append(np.clip(coils[keep] / scale[keep], -5.0, 5.0))
    if "prev_action" in blocks:
        action = np.asarray(prev_action, dtype=float).ravel()
        if action.size < 6:
            action = np.pad(action, (0, 6 - action.size))
        parts.append(action[:6])
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32)
