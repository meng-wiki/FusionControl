"""One difficulty level controls targets, physics noise, start time, and horizon."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumState:
    level: float = 0.0
    passed_evals: int = 0


def horizon_for(level: float, base: int = 200, full: int = 500) -> int:
    return int(base) if float(level) < 0.75 else int(full)


def next_level(state: CurriculumState, per_step_score: float, early_frac: float,
               mode: str = "perf", iteration: int = 0, ramp_iters: int = 60,
               step: float = 0.25, score_gate: float = 70.0,
               early_gate: float = 0.05) -> float:
    """Advance the shared difficulty. `fixed` keeps the current level."""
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
    if score >= float(score_gate) and early <= float(early_gate):
        state.passed_evals += 1
    else:
        state.passed_evals = 0
    if state.passed_evals >= 3:
        state.level = min(1.0, state.level + float(step))
        state.passed_evals = 0
    return state.level
