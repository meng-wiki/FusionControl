"""Checkpoint selection on the multi-scenario validation set. 14079 stays sealed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def val_score(ep_rows) -> tuple:
    """All episodes must survive, then higher score, then lower Ip error."""
    rows = list(ep_rows)
    if not rows:
        return (False, float("-inf"), float("-inf"))
    survived = float(np.mean([float(row["survived"]) for row in rows]))
    score = float(np.mean([
        float(row["mean_step_score"]) * float(row["steps"]) / max(float(row["max_steps"]), 1.0)
        for row in rows
    ]))
    ip_mae = float(np.mean([float(row["mae_ip_rel"]) for row in rows]))
    return (survived >= 1.0 - 1e-9, score, -ip_mae)


def select_checkpoint(rows_by_ckpt: dict) -> str:
    if not rows_by_ckpt:
        raise ValueError("没有可比较的检查点")
    return max(rows_by_ckpt, key=lambda name: val_score(rows_by_ckpt[name]))


def main():
    import argparse
    import csv

    parser = argparse.ArgumentParser(description="Pick a checkpoint from episodes.csv")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    with Path(args.episodes).open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    grouped: dict[str, list] = {}
    for row in table:
        grouped.setdefault(row.get("ckpt") or "", []).append(row)
    for key, rows in grouped.items():
        for row in rows:
            for name in ("survived", "mean_step_score", "steps", "max_steps", "mae_ip_rel"):
                row[name] = float(row[name]) if row.get(name) not in (None, "") else 0.0
    best = select_checkpoint(grouped)
    payload = {"checkpoint": best, "score": list(val_score(grouped[best]))}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
