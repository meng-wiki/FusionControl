"""One difficulty level controls targets, physics noise, start time, and horizon."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CurriculumState:
    level: float = 0.0
    passed_evals: int = 0
    best_at_level: float = float("-inf")
    iters_at_level: int = 0
    forced: int = 0


def horizon_for(level: float, base: int = 200, full: int = 540,
                start_ms: int | None = None) -> int:
    """Steps for ``level``. L0 is 200. L1, L1.5 and L2 end at 1200 ms.

    L1, L1.5 and L2 are ``horizon_end_ms - start_ms`` (700 → 500 / 500 / 500).
    Without a start, the earliest table start is used. A caller that passes its
    own shorter ``base`` or ``full`` (smoke, probes) keeps the old split: below
    0.75 uses ``base``, otherwise ``full``.
    """
    if int(base) == 200 and int(full) in (500, 540):
        spec = level_spec(level)
        if spec.get("horizon_end_ms") is not None and str(spec.get("name")) in ("L1", "L1.5", "L2"):
            end_ms = int(spec["horizon_end_ms"])
            origin = int(min(spec["start_ms"])) if start_ms is None else int(start_ms)
            return max(1, end_ms - origin)
        return int(spec["horizon"])
    return int(base) if float(level) < 0.75 else int(full)


# Training draws these five starts. The retained level table below still
# describes the single 700 ms start used by older checkpoints. Training no
# longer calls that table.
ALL_STARTS = (660, 680, 700, 720, 740)
# Equal weight on each start. Fast eval and confirmation stay uniform.
START_WEIGHTS = {660: 0.20, 680: 0.20, 700: 0.20, 720: 0.20, 740: 0.20}
# Every linear-schedule training episode. The five starts therefore end at
# 860 / 880 / 900 / 920 / 940 ms. Evaluation does not use this.
TRAIN_HORIZON_STEPS = 200
LEVEL_STARTS = (700,)
# Linear schedule. Only the offset scale and the terminal penalty move.
# p = min(env_steps / SCHEDULE_END_STEPS, 1), then both hold.
# r16 keeps the same endpoint and the same terminal penalty. The offset
# scale stops at 0.40 instead of 1.0. START_OFFSET_V is unchanged.
SCHEDULE_END_STEPS = 280_000
OFFSET_AMP = (0.25, 0.40)
TERMINAL = (-600.0, -3000.0)
# Fixed from iteration 1. These are the round-10 L2 target and physics settings.
# horizon_end_ms stays on LEVELS only, for old checkpoints. Training length is
# TRAIN_HORIZON_STEPS and does not read that field.
FIXED_SPEC = {
    "name": "fixed",
    "ip_scale": (0.70, 1.10),
    "shape_frac": 1.0,
    "start_ms": ALL_STARTS,
    "p_ip_change": 0.5,
    "p_shape_change": 0.3,
    "physics": ("client", "vs_pid", "dina"),
    "physics_amp": 1.0,
}
# One start, 700 ms. Physics amplitude multiplies the per-term ranges in
# DinaSimulator._sample_physics. start_offset_amp multiplies START_OFFSET_V.
# L1, L1.5 and L2 all run to 1200 ms. L0 is the shorter 200-step block.
# Kept so an old checkpoint can still be read. The linear schedule does not
# call gated_next_level.
LEVELS = (
    {"name": "L0", "level": 0.0, "ip_scale": (0.95, 1.05), "shape_frac": 0.3,
     "start_ms": LEVEL_STARTS, "horizon": 200, "p_ip_change": 0.0, "p_shape_change": 0.0,
     "physics": (), "physics_amp": 0.0, "start_offset_amp": 0.25},
    {"name": "L1", "level": 0.5, "ip_scale": (0.80, 1.10), "shape_frac": 0.6,
     "start_ms": LEVEL_STARTS, "horizon": 200, "horizon_end_ms": 1200,
     "p_ip_change": 0.5, "p_shape_change": 0.3,
     "physics": ("client",), "physics_amp": 0.5, "start_offset_amp": 0.5},
    {"name": "L1.5", "level": 0.75, "ip_scale": (0.75, 1.10), "shape_frac": 0.8,
     "start_ms": LEVEL_STARTS, "horizon": 540, "horizon_end_ms": 1200,
     "p_ip_change": 0.5, "p_shape_change": 0.3,
     "physics": ("client", "vs_pid", "dina"), "physics_amp": 0.5, "start_offset_amp": 0.75},
    {"name": "L2", "level": 1.0, "ip_scale": (0.70, 1.10), "shape_frac": 1.0,
     "start_ms": LEVEL_STARTS, "horizon": 540, "horizon_end_ms": 1200,
     "p_ip_change": 0.5, "p_shape_change": 0.3,
     "physics": ("client", "vs_pid", "dina"), "physics_amp": 1.0, "start_offset_amp": 1.0},
)
GATE_EARLY = 0.10
GATE_ERR_RAMP = 0.10
GATE_ERR_FLAT = 0.08
# Unfinished-episode share. L0 lets 0.20 through; L1 and L1.5 stay at 0.15.
GATE_FAIL_BY_LEVEL = {"L0": 0.20, "L1": 0.15, "L1.5": 0.15, "L2": 0.15}
GATE_PASSES = 3
CHECK_EVERY_STEPS = 6000
FORCE_AFTER_STEPS = 60_000
# A forced promotion also needs the latest unfinished-episode share at or under this.
FORCE_FAIL_CAP = 0.30
MAX_FORCED = 3
STARTS = ALL_STARTS


def start_weights_for(feasible, weights=None) -> np.ndarray:
    """Renormalize ``weights`` over ``feasible``. Missing starts contribute 0.

    An empty overlap falls back to a uniform draw so an older start list
    still resets. Evaluation does not call this.
    """
    table = START_WEIGHTS if weights is None else weights
    raw = np.array([float(table.get(int(item), 0.0)) for item in feasible], dtype=float)
    total = float(raw.sum())
    if total <= 0.0:
        return np.full(len(feasible), 1.0 / max(len(feasible), 1), dtype=float)
    return raw / total


def progress(steps: float) -> float:
    """Schedule progress in 0..1. It reaches 1 at SCHEDULE_END_STEPS and stays there."""
    try:
        raw = float(steps)
    except (TypeError, ValueError):
        return 0.0
    if raw != raw or raw <= 0.0:
        return 0.0
    return min(raw / float(SCHEDULE_END_STEPS), 1.0)


def offset_amp(p: float) -> float:
    """Start-voltage offset scale. 0.25 at p=0, 0.325 at p=0.5, 0.40 at p=1."""
    low, high = (float(OFFSET_AMP[0]), float(OFFSET_AMP[1]))
    clamped = min(max(float(p), 0.0), 1.0)
    return low + (high - low) * clamped


def terminal_penalty(p: float) -> float:
    """Terminal penalty. -600 at p=0, -1800 at p=0.5, -3000 at p=1."""
    low, high = (float(TERMINAL[0]), float(TERMINAL[1]))
    clamped = min(max(float(p), 0.0), 1.0)
    return low + (high - low) * clamped


def gate_fail(level: float) -> float:
    """Fail-rate gate for the table level that contains ``level``."""
    return float(GATE_FAIL_BY_LEVEL[str(level_spec(level)["name"])])


def level_spec(level: float) -> dict:
    """Highest table level not above ``level``."""
    value = float(level)
    chosen = LEVELS[0]
    for spec in LEVELS:
        if value + 1e-9 >= float(spec["level"]):
            chosen = spec
    return dict(chosen)


def next_table_level(level: float) -> float:
    """The next table level after ``level``, or 1.0 at the top."""
    current = float(level)
    for spec in LEVELS:
        if float(spec["level"]) > current + 1e-9:
            return float(spec["level"])
    return float(LEVELS[-1]["level"])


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
                     fail_frac: float = 0.0) -> float:
    """Promotion rule counted in environment steps.

    A check happens once CHECK_EVERY_STEPS new steps have accumulated (at most
    once per call). GATE_PASSES consecutive passing checks promote one table
    level (0 → 0.5 → 0.75 → 1). Reaching FORCE_AFTER_STEPS forces a promotion
    only when the latest unfinished-episode share is at most FORCE_FAIL_CAP;
    otherwise the level stays and the next check is still every 6,000 steps.
    ``fail_frac`` is the share of episodes that did not survive, at any step.
    """
    state.steps_at_level += int(steps)
    state.steps_since_check += int(steps)
    if state.level >= 1.0 or state.steps_since_check < CHECK_EVERY_STEPS:
        return state.level
    state.steps_since_check = 0
    fail = float(fail_frac)
    values = [float(early_frac), float(err_ip_ramp), float(err_ip_flat), fail]
    passed = all(math.isfinite(v) for v in values) and (
        values[0] <= GATE_EARLY and values[1] <= GATE_ERR_RAMP
        and values[2] <= GATE_ERR_FLAT and values[3] <= gate_fail(state.level))
    state.passes = state.passes + 1 if passed else 0
    force_ready = (
        state.steps_at_level >= FORCE_AFTER_STEPS
        and math.isfinite(fail) and fail <= FORCE_FAIL_CAP)
    if state.passes >= GATE_PASSES or force_ready:
        is_forced = bool(force_ready and state.passes < GATE_PASSES)
        state.forced += int(is_forced)
        state.level = next_table_level(state.level)
        state.history.append({
            "level": state.level,
            "forced": is_forced,
            "steps_at_previous_level": state.steps_at_level,
            "fail_frac": fail,
        })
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
