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
