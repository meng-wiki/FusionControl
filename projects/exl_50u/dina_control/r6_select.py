"""Pick the checkpoint after training.

In-training roll4 scores choose regions. Semifinal is 15 episodes.
Final is the grid rest plus every val episode (the 15 semifinal episodes
are kept). Eight semifinalists go to the final.

Order is a transitive two-step rank. The top survival band is everyone
within k of the best survival still in the pool; inside a band, mean
per-step score then voltage-step RMS. Semifinal uses k=1, final uses k=3.
Over-limit episodes do not count as survived.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import shutil
from pathlib import Path

import numpy as np


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def score_rows(rows: list[dict]) -> dict:
    """Survival, tracking score, and voltage-step RMS for one checkpoint."""
    survived = []
    for row in rows:
        if int(row.get("survive_full") or 0) != 1:
            continue
        if int(row.get("current_overlimit") or 0) == 1:
            continue
        survived.append(row)
    scores = [v for v in (_finite(row.get("mean_step_score")) for row in survived) if v is not None]
    dus = [v for v in (_finite(row.get("volt_du_rms")) for row in survived) if v is not None]
    walls = [v for v in (_finite(row.get("flat_wall_frac")) for row in rows) if v is not None]
    over = sum(1 for row in rows if int(row.get("current_overlimit") or 0) == 1)
    return {
        "episodes": len(rows),
        "survived": len(survived),
        "mean_step_score": float(np.mean(scores)) if scores else float("-inf"),
        "volt_du_rms": float(np.mean(dus)) if dus else float("inf"),
        "flat_wall_frac": float(np.mean(walls)) if walls else float("nan"),
        "overlimit_episodes": int(over),
    }


def _inside_band(records: list[dict]) -> list[dict]:
    """Score, then voltage-step RMS, then name. Higher score and lower RMS win."""
    return sorted(records, key=lambda row: (
        -float(row["mean_step_score"]),
        float(row["volt_du_rms"]),
        str(row.get("checkpoint") or ""),
    ))


def rank_records(records: list[dict], k: int = 1) -> list[dict]:
    """Transitive bands: survival within k of the current best, then score."""
    remaining = [dict(row) for row in records]
    ordered = []
    while remaining:
        best = max(int(row["survived"]) for row in remaining)
        band = [row for row in remaining if int(row["survived"]) >= best - int(k)]
        rest = [row for row in remaining if int(row["survived"]) < best - int(k)]
        ordered.extend(_inside_band(band))
        remaining = rest
    for index, row in enumerate(ordered):
        row["rank"] = index
    return ordered


def _roll4_rows(run_dir: Path) -> dict[str, list[dict]]:
    """checkpoint name -> roll4 episode rows written by the watcher."""
    root = Path(run_dir) / "eval_node"
    found = {}
    if not root.is_dir():
        return found
    for path in sorted(root.glob("checkpoint_*/val.csv")):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        found[path.parent.name] = rows
    return found


def _saved_checkpoints(run_dir: Path) -> list[Path]:
    from .eval_watcher import find_checkpoints

    return find_checkpoints(run_dir)


def choose_regions(run_dir: Path, n_regions: int = 12) -> list[dict]:
    """Smoothed in-training ranks, best region first."""
    from .eval_watcher import _iteration_of

    by_name = {path.name: path for path in _saved_checkpoints(run_dir)}
    rows_by_name = _roll4_rows(run_dir)
    records = []
    for name, rows in rows_by_name.items():
        if name not in by_name:
            continue
        stats = score_rows(rows)
        stats.update({"checkpoint": name, "iteration": _iteration_of(by_name[name]),
                      "path": str(by_name[name])})
        records.append(stats)
    ranked = rank_records(records)
    rank_of = {row["checkpoint"]: row["rank"] for row in ranked}
    ordered = sorted(records, key=lambda row: (row["iteration"], row["checkpoint"]))
    smoothed = []
    for index, row in enumerate(ordered):
        window = ordered[max(0, index - 1): index + 2]
        mean_rank = float(np.mean([rank_of[item["checkpoint"]] for item in window]))
        item = dict(row)
        item["mean_rank3"] = mean_rank
        item["rank"] = rank_of[row["checkpoint"]]
        smoothed.append(item)
    smoothed.sort(key=lambda row: (row["mean_rank3"], row["rank"], row["iteration"]))
    return smoothed[:int(n_regions)]


def expand_candidates(run_dir: Path, regions: list[dict]) -> list[Path]:
    """Region center, the saved file on each side, the last file, and a weight average."""
    saved = _saved_checkpoints(run_dir)
    by_name = {path.name: index for index, path in enumerate(saved)}
    chosen: list[Path] = []
    seen = set()

    def add(path: Path) -> None:
        if path.name in seen:
            return
        seen.add(path.name)
        chosen.append(path)

    for region in regions:
        index = by_name.get(region["checkpoint"])
        if index is None:
            continue
        for offset in (-1, 0, 1):
            neighbor = index + offset
            if 0 <= neighbor < len(saved):
                add(saved[neighbor])
    if saved:
        add(saved[-1])
    if regions and saved:
        center = by_name.get(regions[0]["checkpoint"])
        if center is not None:
            group = [saved[i] for i in range(center - 2, center + 3) if 0 <= i < len(saved)]
            if len(group) >= 2:
                dest = Path(run_dir) / "eval_r6" / "weight_avg"
                add(average_weights(group, dest))
    return chosen


def average_weights(checkpoints: list[Path], dest: Path) -> Path:
    """Copy one checkpoint and replace policy weights by the mean of the group."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(checkpoints[0], dest)
    states = []
    for path in checkpoints:
        with (Path(path) / "policies" / "default_policy" / "policy_state.pkl").open("rb") as handle:
            states.append(pickle.load(handle))
    weights = []
    for state in states:
        weights.append(state["weights"])
    averaged = {}
    for key in weights[0]:
        arrays = [item[key] for item in weights]
        if isinstance(arrays[0], np.ndarray) and all(a.shape == arrays[0].shape for a in arrays):
            averaged[key] = np.mean(np.stack(arrays, axis=0), axis=0).astype(arrays[0].dtype)
        else:
            averaged[key] = arrays[0]
    states[0]["weights"] = averaged
    out = dest / "policies" / "default_policy" / "policy_state.pkl"
    with out.open("wb") as handle:
        pickle.dump(states[0], handle)
    (dest / "average_of.json").write_text(json.dumps(
        {"sources": [path.name for path in checkpoints]}, indent=2), encoding="utf-8")
    return dest


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _group(rows: list[dict], splits: set[str] | None = None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        if splits is not None and row.get("split") not in splits:
            continue
        grouped.setdefault(row.get("ckpt") or row.get("checkpoint") or "", []).append(row)
    return grouped


def rank_jsonl(path: Path, splits: set[str] | None = None, k: int = 1) -> list[dict]:
    records = []
    for name, rows in _group(_load_jsonl(path), splits).items():
        if not name:
            continue
        stats = score_rows(rows)
        stats["checkpoint"] = name
        iteration = _finite(rows[0].get("iteration"))
        stats["iteration"] = None if iteration is None else int(iteration)
        records.append(stats)
    return rank_records(records, k=k)


def _write_final_table(path: Path, ranked: list[dict]) -> None:
    """Final ranking plus flat-top wall contact and over-limit episode counts."""
    fields = (
        "rank", "checkpoint", "iteration", "survived", "episodes",
        "mean_step_score", "volt_du_rms", "flat_wall_frac", "overlimit_episodes",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in ranked:
            writer.writerow({key: row.get(key, "") for key in fields})


def _write_rank(path: Path, ranked: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ranked, indent=2, ensure_ascii=False), encoding="utf-8")


def _cfg(run_dir: Path):
    from .profiles import apply_run_meta, build_config

    cfg = build_config(profile="full", start_plants=False, record=False)
    apply_run_meta(cfg, run_dir)
    return cfg


def _run_sweep(cfg, checkpoints, splits, endpoints, out_dir: Path) -> None:
    from .eval_sweep import sweep

    sweep(cfg, checkpoints, splits, endpoints, out_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="r6 训练后选 best")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--endpoints", default="127.0.0.1:5620-5651,127.0.0.1:5660-5663")
    parser.add_argument("--regions", type=int, default=12)
    parser.add_argument("--finalists", type=int, default=8)
    parser.add_argument("--semi-k", type=int, default=1)
    parser.add_argument("--final-k", type=int, default=3)
    parser.add_argument("--stage", default="all", choices=["candidates", "semi", "final", "all"])
    args = parser.parse_args(argv)

    from .multinode import parse_endpoints

    run_dir = Path(args.run_dir)
    out = run_dir / "eval_r6"
    out.mkdir(parents=True, exist_ok=True)
    endpoints = parse_endpoints(args.endpoints)
    stage = args.stage

    regions = choose_regions(run_dir, args.regions)
    _write_rank(out / "regions.json", regions)
    candidates = expand_candidates(run_dir, regions)
    (out / "candidates.json").write_text(json.dumps(
        [str(path) for path in candidates], indent=2), encoding="utf-8")
    print(f"regions={len(regions)} candidates={len(candidates)}", flush=True)
    if stage == "candidates":
        return 0

    cfg = _cfg(run_dir)
    if stage in ("semi", "all"):
        _run_sweep(cfg, candidates, ["semi15"], endpoints, out / "semi")
        semi_ranked = rank_jsonl(out / "semi" / "episodes.jsonl", {"semi15"}, k=int(args.semi_k))
        _write_rank(out / "semi_ranked.json", semi_ranked)
        print("semi best", semi_ranked[0] if semi_ranked else None, flush=True)
    else:
        semi_ranked = json.loads((out / "semi_ranked.json").read_text(encoding="utf-8"))

    if stage == "semi":
        return 0

    by_name = {path.name: path for path in candidates}
    # The weight-average directory is also a candidate path.
    for path in _saved_checkpoints(run_dir):
        by_name.setdefault(path.name, path)
    avg = out / "weight_avg"
    if avg.is_dir():
        by_name.setdefault(avg.name, avg)
    final_paths = []
    for row in semi_ranked[:int(args.finalists)]:
        path = by_name.get(row["checkpoint"])
        if path is not None:
            final_paths.append(path)
    if not final_paths:
        raise SystemExit("semifinal produced no finalists")
    _run_sweep(cfg, final_paths, ["grid_rest", "val"], endpoints, out / "final")
    combined = _load_jsonl(out / "semi" / "episodes.jsonl") + _load_jsonl(out / "final" / "episodes.jsonl")
    (out / "final_episodes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in combined),
        encoding="utf-8")
    names = {path.name for path in final_paths}
    final_rows = [row for row in combined if row.get("ckpt") in names
                  and row.get("split") in {"semi15", "grid_rest", "val"}]
    (out / "final_joined.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in final_rows),
        encoding="utf-8")
    final_ranked = rank_jsonl(out / "final_joined.jsonl", k=int(args.final_k))
    _write_rank(out / "final_ranked.json", final_ranked)
    _write_final_table(out / "final_table.csv", final_ranked)
    best = dict(final_ranked[0])
    best["path"] = str(by_name.get(best["checkpoint"], ""))
    best["why"] = (
        f"survived {best['survived']}/{best['episodes']}, "
        f"mean step score {best['mean_step_score']:.2f} on survived episodes, "
        f"voltage step RMS {best['volt_du_rms']:.4f}"
    )
    (out / "best.json").write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
