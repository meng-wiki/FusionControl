"""Inner-wall clearance used by the r8 observation and the flat-top penalty.

The default limiter is 0.273 m. Touching is 4 mm outside that (0.277 m).
The penalty applies only when the flat-top target asks for at least 0.020 m
of clearance (0.293 m). A shot whose limiter is not about 0.273 m replaces
the whole triple in ``WALL_BY_SHOT``; the 4 mm and 20 mm gaps stay.
"""
from __future__ import annotations

import math

import numpy as np

WALL_R_M = 0.273
WALL_TOUCH_M = 0.277
WALL_TARGET_M = 0.293
WALL_GAP_SCALE_M = 0.020
WALL_SCORE_FACTOR = 0.7
WALL_LEAVE_WINDOW_MS = 30.0
# shot -> (wall_m, touch_m, target_gate_m). Empty means every shot uses the default.
WALL_BY_SHOT: dict[int, tuple[float, float, float]] = {}


def wall_triple(shot=None) -> tuple[float, float, float]:
    if shot is not None:
        try:
            override = WALL_BY_SHOT.get(int(shot))
        except (TypeError, ValueError):
            override = None
        if override is not None:
            return override
    return (WALL_R_M, WALL_TOUCH_M, WALL_TARGET_M)


def wall_gap(rmin_m, wall_m: float = WALL_R_M) -> float:
    """How far the measured Rmin is outside the inner wall, in units of 20 mm.

    Clipped to 0–5. This is the measurement, not the target.
    """
    try:
        rmin = float(rmin_m)
        wall = float(wall_m)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(rmin) or not math.isfinite(wall):
        return 0.0
    return float(np.clip((rmin - wall) / WALL_GAP_SCALE_M, 0.0, 5.0))


def flat_wall_contact(phase, rmin_m, rmin_target_m, shot=None) -> bool:
    """Flat top, target wants ≥ the gate, and the true Rmin is inside the touch line."""
    if str(phase) != "flat":
        return False
    _wall, touch, gate = wall_triple(shot)
    try:
        rmin = float(rmin_m)
        target = float(rmin_target_m)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(rmin) or not math.isfinite(target):
        return False
    return target >= gate and rmin < touch


def on_wall(rmin_m, shot=None) -> bool:
    """True Rmin inside the touch line, in either phase."""
    _wall, touch, _gate = wall_triple(shot)
    try:
        rmin = float(rmin_m)
    except (TypeError, ValueError):
        return False
    return math.isfinite(rmin) and rmin < touch
