"""One difficulty level controls targets, physics noise, start time, and horizon."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CurriculumState:
    level: float = 0.0
    passed_evals: int = 0
    best_at_level: float = float("-inf")
    iters_at_level: int = 0
    forced: int = 0


def horizon_for(level: float, base: int = 200, full: int = 500) -> int:
    return int(base) if float(level) < 0.75 else int(full)


# Plan section 4.3. Every episode starts mid-ramp, crosses 800 ms and holds
# part of the flat top. Physics amplitude multiplies the per-term ranges in
# DinaSimulator._sample_physics.
# Every level uses all five start times: each start has its own single-row
# bias, and a level that adds unseen starts adds unseen biases on top of its
# physics and target changes.
ALL_STARTS = (660, 680, 700, 720, 740)
LEVELS = (
    {"name": "L0", "level": 0.0, "ip_scale": (0.95, 1.05), "shape_frac": 0.3,
     "kappa_range": (1.50, 1.70),
     "start_ms": ALL_STARTS, "horizon": 200, "p_ip_change": 0.0, "p_shape_change": 0.0,
     "physics": (), "physics_amp": 0.0},
    {"name": "L1", "level": 0.5, "ip_scale": (0.80, 1.10), "shape_frac": 0.6,
     "kappa_range": (1.40, 1.80),
     "start_ms": ALL_STARTS, "horizon": 200, "p_ip_change": 0.5, "p_shape_change": 0.3,
     "physics": ("client",), "physics_amp": 0.5},
    {"name": "L2", "level": 1.0, "ip_scale": (0.70, 1.10), "shape_frac": 1.0,
     "kappa_range": (1.30, 1.90),
     "start_ms": ALL_STARTS, "horizon": 540, "p_ip_change": 0.5,
     "p_shape_change": 0.3, "physics": ("client", "vs_pid", "dina"), "physics_amp": 1.0},
)
LEVEL_STEP = 0.5
GATE_EARLY = 0.10
GATE_MID = 0.15
GATE_ERR_RAMP = 0.10
GATE_ERR_FLAT = 0.08
GATE_PASSES = 3
CHECK_EVERY_STEPS = 6000
FORCE_AFTER_STEPS = 240_000
MAX_FORCED = 2


def level_spec(level: float) -> dict:
    """Highest table level not above ``level``."""
    value = float(level)
    chosen = LEVELS[0]
    for spec in LEVELS:
        if value + 1e-9 >= float(spec["level"]):
            chosen = spec
    return dict(chosen)


@dataclass
class GatedState:
    level: float = 0.0
    passes: int = 0
    steps_at_level: int = 0
    steps_since_check: int = 0
    forced: int = 0
    history: list = None

    def __post_init__(self):
        if self.history is None:
            self.history = []


def gated_next_level(state: GatedState, steps: int, early_frac: float,
                     err_ip_ramp: float, err_ip_flat: float,
                     mid_frac: float = 0.0) -> float:
    """Promotion rule, counted in environment steps.

    A check happens once CHECK_EVERY_STEPS new steps have accumulated (at most
    once per call). GATE_PASSES consecutive passing checks promote one level.
    Mid disruption must also be at or under GATE_MID. FORCE_AFTER_STEPS at one
    level still forces a promotion and counts it.
    """
    state.steps_at_level += int(steps)
    state.steps_since_check += int(steps)
    if state.level >= 1.0 or state.steps_since_check < CHECK_EVERY_STEPS:
        return state.level
    state.steps_since_check = 0
    values = [float(early_frac), float(err_ip_ramp), float(err_ip_flat), float(mid_frac)]
    passed = all(math.isfinite(v) for v in values) and (
        values[0] <= GATE_EARLY and values[1] <= GATE_ERR_RAMP
        and values[2] <= GATE_ERR_FLAT and values[3] <= GATE_MID)
    state.passes = state.passes + 1 if passed else 0
    forced = state.steps_at_level >= FORCE_AFTER_STEPS
    if state.passes >= GATE_PASSES or forced:
        state.forced += int(forced and state.passes < GATE_PASSES)
        state.level = min(1.0, state.level + LEVEL_STEP)
        state.history.append({"level": state.level, "forced": bool(forced and state.passes < GATE_PASSES),
                              "steps_at_previous_level": state.steps_at_level})
        state.passes = 0
        state.steps_at_level = 0
    return state.level


def next_level(state: CurriculumState, per_step_score: float, early_frac: float,
               mode: str = "perf", iteration: int = 0, ramp_iters: int = 60,
               step: float = 0.25, score_gate: float = 65.0,
               early_gate: float = 0.10, plateau_iters: int = 8,
               plateau_frac: float = 0.95, max_iters_per_level: int = 25) -> float:
    """Advance difficulty. A level can pass on an absolute score or a plateau."""
    mode = str(mode or "perf")
    if mode == "off":
        state.level = 1.0
        return state.level
    if mode == "fixed":
        state.level = float(min(max(state.level, 0.0), 1.0))
        return state.level
    if mode == "linear":
        state.level = min(1.0, max(0.0, float(iteration) / float(max(ramp_iters, 1))))
        return state.level
    score = float(per_step_score)
    early = float(early_frac)
    if not math.isfinite(score):
        score = float("-inf")
    if not math.isfinite(early):
        early = 1.0
    state.iters_at_level += 1
    state.best_at_level = max(state.best_at_level, score)
    plateau = (
        state.iters_at_level >= int(plateau_iters)
        and score >= float(plateau_frac) * state.best_at_level
    )
    passed = (score >= float(score_gate) or plateau) and early <= float(early_gate)
    state.passed_evals = state.passed_evals + 1 if passed else 0
    force = state.iters_at_level >= int(max_iters_per_level)
    if (state.passed_evals >= 3 or force) and state.level < 1.0:
        state.level = min(1.0, state.level + float(step))
        state.forced += int(force and state.passed_evals < 3)
        state.passed_evals = 0
        state.best_at_level = float("-inf")
        state.iters_at_level = 0
    return state.level
