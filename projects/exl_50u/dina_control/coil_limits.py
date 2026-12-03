"""Coil current limits for the 20561 scheme.

``I_PF[0..10]`` is the plant port current in amperes. The limit is the
denominator of the policy current observation and of the termination check.
``I_PF[11]`` (VS) is not limited here.
"""
from __future__ import annotations

import numpy as np

COIL_NAMES = (
    "CS", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6", "PF7", "PF8", "PF9", "PF10",
)
# CS 30 kA, PF1/PF2 14 kA, PF3–PF10 12 kA.
COIL_LIMIT_A = np.array(
    [30.0, 14.0, 14.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0],
    dtype=float,
) * 1000.0
COIL_PENALTY_CAP = 30.0
_ONSET = 0.80
_WIDTH = 0.20


def _amps(ipf) -> np.ndarray:
    amps = np.asarray(ipf, dtype=float).ravel()
    if amps.size < 11:
        amps = np.pad(amps, (0, 11 - amps.size))
    return amps[:11]


def coil_ratios(ipf) -> np.ndarray:
    """``|I| / limit`` for the 11 limited coils. Sign is discarded."""
    return np.abs(_amps(ipf)) / COIL_LIMIT_A


def coil_penalty(ipf) -> float:
    """Percent-scale penalty, capped at 30.

    Each coil contributes ``10 * max(0, (r - 0.80) / 0.20) ** 2``.
    """
    ratio = coil_ratios(ipf)
    raw = 10.0 * float(np.sum(np.maximum(0.0, (ratio - _ONSET) / _WIDTH) ** 2))
    return float(min(COIL_PENALTY_CAP, raw))


def coil_limit_name(ipf) -> str | None:
    """First coil whose ``|I|`` reaches its limit, or None."""
    ratio = coil_ratios(ipf)
    hit = np.flatnonzero(ratio >= 1.0)
    if hit.size == 0:
        return None
    return COIL_NAMES[int(hit[0])]
