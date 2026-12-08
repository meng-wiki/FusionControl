"""Fast-eval early stop and the post-training best pick.

ē is the arithmetic mean of the four relative errors. Episodes that do not
reach the end do not enter that mean. ``J`` is not used.
"""
from __future__ import annotations

import math
import os

FAST_EVERY = 20
EARLY_STOP_STEPS = 200_000
E1_PATIENCE = 6
E1_FACTOR = 0.98
E3_PATIENCE = 2
E3_FAILS = 2
PDV_GATE = 2.0
TIE_FACTOR = 1.01
CORE_COUNT = 4
NEIGHBOR_DELTAS = (-10, -5, 5, 10)
MAX_CANDIDATES = 8


def e1_count_from_iteration() -> int:
    """0 keeps the historical gate at ``EARLY_STOP_STEPS``.

    A formal 1.2M-step run sets ``DINA_E1_FROM_ITERATION=980``. Iterations
    before that may still refresh ``best_e4`` and must not add to the stop
    streak. E3 keeps using ``EARLY_STOP_STEPS``.
    """
    raw = os.environ.get("DINA_E1_FROM_ITERATION", "").strip()
    if not raw:
        return 0
    value = int(raw)
    if value < 0:
        raise ValueError(f"DINA_E1_FROM_ITERATION 必须 >= 0，收到 {raw}")
    return value


def empty_fast_state() -> dict:
    return {
        "best_e4": None,
        "best_iteration": None,
        "e1_streak": 0,
        "e3_streak": 0,
        "rule": "",
    }


def _finite(value) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def note_fast_eval(state: dict | None, *, env_steps: int, iteration: int,
                   e4, n_alive: int, n_total: int = 5, n_disrupt: int = 0,
                   allow_e3_after_e1: bool = False) -> dict:
    """Update the E1/E3 counters. Only a complete fast eval can lower ``best_e4``.

    The default width is 5. E1 is the 2% rule on a complete ē4. E3 counts
    episodes that missed the end for a reason other than disruption. A
    disruption does not add to that count, does not by itself write STOP,
    and does not stop training. Once a rule is set it stays, except when
    ``allow_e3_after_e1`` is set: a later E3 may replace a recorded E1.
    That flag is the budget-experiment switch. Formal training leaves it
    false, so an E1 lock is unchanged.
    """
    out = dict(state or empty_fast_state())
    for key, value in empty_fast_state().items():
        out.setdefault(key, value)
    steps = int(env_steps)
    alive = int(n_alive)
    total = int(n_total)
    complete = alive == total and _finite(e4)
    previous = out.get("best_e4")
    e1_from = e1_count_from_iteration()
    if e1_from <= 0:
        e1_ready = steps >= EARLY_STOP_STEPS
    else:
        e1_ready = int(iteration) >= e1_from
    if e1_ready and _finite(previous):
        improved = complete and float(e4) < E1_FACTOR * float(previous)
        out["e1_streak"] = 0 if improved else int(out.get("e1_streak") or 0) + 1
    disrupt = max(int(n_disrupt), 0)
    fails = max(total - alive - disrupt, 0)
    if steps >= EARLY_STOP_STEPS and fails >= E3_FAILS:
        out["e3_streak"] = int(out.get("e3_streak") or 0) + 1
    else:
        out["e3_streak"] = 0
    if complete and (not _finite(previous) or float(e4) < float(previous)):
        out["best_e4"] = float(e4)
        out["best_iteration"] = int(iteration)
    rule = str(out.get("rule") or "")
    e3_hit = int(out["e3_streak"]) >= E3_PATIENCE
    if not rule:
        if e3_hit:
            rule = "E3"
        elif int(out["e1_streak"]) >= E1_PATIENCE:
            rule = "E1"
        out["rule"] = rule
    elif rule == "E1" and allow_e3_after_e1 and e3_hit:
        out["rule"] = "E3"
    return out


def _row_e4(row: dict):
    try:
        return float(row.get("e4"))
    except (TypeError, ValueError):
        return float("nan")


def _row_pdv(row: dict):
    try:
        return float(row.get("p_dv"))
    except (TypeError, ValueError):
        return float("inf")


def select_candidates(rows: list[dict], catalog: dict | None = None) -> list[dict]:
    """Top fast-eval checkpoints plus ±5/±10 iteration neighbors, at most 8.

    A core slot wants every episode alive and mean ``P_ΔV`` ≤ 2. A missing
    ``n_total`` counts as 5. If fewer than four checkpoints pass, the rest
    fill by alive count (more first), then ``P_ΔV``, then ē4. Neighbors are
    looked up in ``catalog`` (iteration -> checkpoint path).
    """
    catalog = {int(key): value for key, value in dict(catalog or {}).items()}
    usable = [dict(row) for row in rows if row.get("checkpoint")]
    qualified = [
        row for row in usable
        if int(row.get("n_alive") or 0) == int(row.get("n_total") or 5)
        and _row_pdv(row) <= PDV_GATE
        and _finite(_row_e4(row))
    ]
    qualified.sort(key=lambda row: (_row_e4(row), int(row.get("iteration") or 0)))
    core = qualified[:CORE_COUNT]
    if len(core) < CORE_COUNT:
        rest = sorted(usable, key=lambda row: (
            -int(row.get("n_alive") or 0), _row_pdv(row), _row_e4(row)))
        seen = {str(row.get("checkpoint")) for row in core}
        for row in rest:
            if str(row.get("checkpoint")) in seen:
                continue
            core.append(row)
            seen.add(str(row.get("checkpoint")))
            if len(core) >= CORE_COUNT:
                break
    if not core:
        return []
    ranked = [row for row in core if _finite(_row_e4(row))]
    rank1 = min(ranked, key=lambda row: _row_e4(row)) if ranked else core[0]
    chosen = []
    seen = set()

    def add(row: dict, source: str) -> None:
        path = str(row.get("checkpoint") or "")
        if not path or path in seen or len(chosen) >= MAX_CANDIDATES:
            return
        item = dict(row)
        item["source"] = source
        chosen.append(item)
        seen.add(path)

    for row in core:
        add(row, "core")
    origin = int(rank1.get("iteration") or 0)
    by_iter = {int(row.get("iteration") or 0): row for row in usable}
    for delta in NEIGHBOR_DELTAS:
        iteration = origin + int(delta)
        if iteration in by_iter:
            add(by_iter[iteration], "neighbor")
            continue
        path = catalog.get(iteration)
        if path:
            add({
                "iteration": iteration,
                "checkpoint": path,
                "e4": float("nan"),
                "p_dv": float("nan"),
                "n_alive": 0,
                "n_total": 5,
                "env_steps": "",
            }, "neighbor")
    return chosen


def choose_best(scored: list[dict]) -> dict | None:
    """Lowest ē12 among candidates that survive every table episode and pass P_ΔV.

    Two scores within 1% keep the one with fewer environment steps.
    """
    eligible = []
    for row in scored:
        table_n = int(row.get("table_total") or 0)
        if table_n <= 0 or int(row.get("table_alive") or 0) != table_n:
            continue
        if not _finite(row.get("p_dv")) or float(row["p_dv"]) > PDV_GATE:
            continue
        if not _finite(row.get("e12")):
            continue
        eligible.append(row)
    if not eligible:
        return None
    best_e = min(float(row["e12"]) for row in eligible)
    tied = [row for row in eligible if float(row["e12"]) <= best_e * TIE_FACTOR]
    tied.sort(key=lambda row: (
        int(row.get("env_steps") or 0),
        int(row.get("iteration") or 0),
        str(row.get("checkpoint") or ""),
    ))
    return dict(tied[0])
