"""Checks that do not need a plant: kappa bands, table shape, stagnation replay.

The live question of whether CS voltage sits on its rail is left until after
training when a plant can be spared.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .references import KA500_ANCHORS_MS, table_variant_values
from .stagnation import stagnation_reason


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _mean(values) -> float:
    kept = [v for v in values if v is not None]
    if not kept:
        return float("nan")
    return float(np.mean(kept))


def kappa_band_means(metrics_csv: Path, last_n: int = 100) -> dict:
    """Mean flat-top kappa error on the last N level-2 iterations."""
    rows = []
    with Path(metrics_csv).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            level = _finite(row.get("curriculum_level"))
            if level is None or level < 0.99:
                continue
            rows.append(row)
    window = rows[-int(last_n):]
    return {
        "rows": len(window),
        "lo": _mean(_finite(row.get("err_kappa_flat_lo")) for row in window),
        "mid": _mean(_finite(row.get("err_kappa_flat_mid")) for row in window),
        "hi": _mean(_finite(row.get("err_kappa_flat_hi")) for row in window),
    }


def kappa_floor_from_bands(bands: dict) -> float:
    """1.45 when the low band is worse than 0.10 and the other two are under 0.07."""
    lo, mid, hi = bands["lo"], bands["mid"], bands["hi"]
    if all(math.isfinite(v) for v in (lo, mid, hi)) and lo > 0.10 and mid < 0.07 and hi < 0.07:
        return 1.45
    return 1.30


def table_variant_report(kappa_flat: float = 1.6) -> dict:
    values = table_variant_values(500.0, kappa_flat)
    points = []
    for time_ms, row in zip(KA500_ANCHORS_MS, values):
        points.append({"t_ms": float(time_ms), "kappa": float(row[3]), "ip_kA": float(row[0])})
    return {"kappa_flat": kappa_flat, "anchors": points}


def _join_quiz(metrics_csv: Path, val_history: Path) -> list[dict]:
    quiz = []
    if Path(val_history).is_file():
        with Path(val_history).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                iteration = _finite(row.get("iteration"))
                if iteration is None:
                    continue
                quiz.append((int(iteration), _finite(row.get("val_survive_full")),
                             _finite(row.get("val_mean_step_score"))))
    quiz.sort()
    rows = []
    cursor = 0
    survive = None
    score = None
    with Path(metrics_csv).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            iteration = _finite(row.get("iteration"))
            if iteration is None:
                continue
            iteration = int(iteration)
            while cursor < len(quiz) and quiz[cursor][0] <= iteration:
                if quiz[cursor][1] is not None:
                    survive = quiz[cursor][1]
                if quiz[cursor][2] is not None:
                    score = quiz[cursor][2]
                cursor += 1
            rows.append({
                "iteration": iteration,
                "curriculum_level": _finite(row.get("curriculum_level")),
                "score": _finite(row.get("per_step")),
                "mid": _finite(row.get("mid_disrupt")),
                "quiz_survive": survive,
                "quiz_score": score,
            })
    return rows


def sat_summary(metrics_csv: Path, last_n: int = 100) -> dict:
    values = []
    with Path(metrics_csv).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            level = _finite(row.get("curriculum_level"))
            if level is None or level < 0.99:
                continue
            values.append(_finite(row.get("sat_mean")))
    window = [v for v in values[-int(last_n):] if v is not None]
    return {
        "rows": len(window),
        "sat_mean": float(np.mean(window)) if window else float("nan"),
        "sat_max": float(np.max(window)) if window else float("nan"),
        "live_cs_check": "deferred until after training; plants already in use",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="r7 开训前检查，不占 plant")
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--val-history", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    bands = kappa_band_means(Path(args.metrics))
    floor = kappa_floor_from_bands(bands)
    report = {
        "kappa_bands": bands,
        "kappa_floor": floor,
        "table_variant": table_variant_report(),
        "stagnation_on_r6": stagnation_reason(_join_quiz(Path(args.metrics), Path(args.val_history))),
        "saturation": sat_summary(Path(args.metrics)),
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
