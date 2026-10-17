"""Stop after L2 has gone 100 iterations and nothing has moved for 150 more.

Eligible once the level-2 counter is at least 100 and the training iteration
is at least 250. From then on, a 150-iteration window is stagnant when all
three of these fail to beat the best value already seen in the eligible
history before that window:

- tracking score up by 1.5
- mid-disruption down by 0.03
- the 4-episode quiz: full survivals up by 0.5, or its tracking score up by 2

Missing quiz numbers do not count as stagnation. The run still ends at 938.
"""
from __future__ import annotations

import math

MIN_TOTAL_ITERS = 250
MIN_L2_ITERS = 100
WINDOW = 150
SCORE_GAIN = 1.5
MID_DROP = 0.03
QUIZ_SURVIVE_GAIN = 0.5
QUIZ_SCORE_GAIN = 2.0
MAX_ITERS = 938


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _best(rows, key: str, higher: bool):
    values = [v for v in (_finite(row.get(key)) for row in rows) if v is not None]
    if not values:
        return None
    return max(values) if higher else min(values)


def _stuck(recent, prior, margin: float, higher: bool) -> bool:
    if recent is None or prior is None:
        return False
    if higher:
        return recent < prior + margin
    return recent > prior - margin


def l2_ages(rows: list[dict]) -> list[dict]:
    """Copy rows and attach how many iterations have already been spent on L2."""
    age = 0
    out = []
    for row in rows:
        level = _finite(row.get("curriculum_level"))
        if level is not None and level >= 0.99:
            age += 1
        item = dict(row)
        item["l2_iters"] = age
        out.append(item)
    return out


def forward_fill_quiz(rows: list[dict]) -> list[dict]:
    """Carry the latest quiz onto later iterations. Rows stay in iteration order."""
    survive = None
    score = None
    out = []
    for row in rows:
        item = dict(row)
        fresh_s = _finite(item.get("quiz_survive"))
        fresh_q = _finite(item.get("quiz_score"))
        if fresh_s is not None:
            survive = fresh_s
        if fresh_q is not None:
            score = fresh_q
        item["quiz_survive"] = survive
        item["quiz_score"] = score
        out.append(item)
    return out


def stagnation_reason(rows: list[dict]) -> str:
    """Return why training should stop, or "" to keep going.

    ``rows`` are one dict per iteration with iteration, curriculum_level,
    score (tracking score), mid (mid-disruption fraction), and optional
    quiz_survive / quiz_score.
    """
    ordered = list(rows)
    ordered.sort(key=lambda row: int(row.get("iteration") or 0))
    ordered = forward_fill_quiz(l2_ages(ordered))
    eligible = [
        row for row in ordered
        if int(row.get("iteration") or 0) >= MIN_TOTAL_ITERS
        and int(row.get("l2_iters") or 0) >= MIN_L2_ITERS
    ]
    if len(eligible) < WINDOW + 1:
        return ""
    window = eligible[-WINDOW:]
    prior = eligible[:-WINDOW]
    if int(window[-1]["iteration"]) - int(window[0]["iteration"]) != WINDOW - 1:
        return ""
    score_stuck = _stuck(_best(window, "score", True), _best(prior, "score", True),
                         SCORE_GAIN, True)
    mid_stuck = _stuck(_best(window, "mid", False), _best(prior, "mid", False),
                       MID_DROP, False)
    quiz_prior_s = _best(prior, "quiz_survive", True)
    quiz_prior_q = _best(prior, "quiz_score", True)
    if quiz_prior_s is None or quiz_prior_q is None:
        return ""
    quiz_gain = (
        (_best(window, "quiz_survive", True) or -math.inf) >= quiz_prior_s + QUIZ_SURVIVE_GAIN
        or (_best(window, "quiz_score", True) or -math.inf) >= quiz_prior_q + QUIZ_SCORE_GAIN
    )
    if score_stuck and mid_stuck and not quiz_gain:
        last = int(window[-1]["iteration"])
        return (
            f"L2 已满 {MIN_L2_ITERS} 轮且总轮数不少于 {MIN_TOTAL_ITERS}，"
            f"跟踪分、中途破裂和 4 局小考连续 {WINDOW} 轮没有进步，停在第 {last} 轮"
        )
    return ""
