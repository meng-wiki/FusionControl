"""Validation on a separate eval node (plan 5.1 item 9, section 7).

Training only saves checkpoints (``DINA_EVAL_MODE=offline``). This watcher
runs on the eval node, polls the run directory for new checkpoints and rolls
the val suite (and optionally the grid) in parallel on that node's plants.
Results go to ``<run_dir>/eval_node/<checkpoint>/`` plus a history csv and
``best.json``. The model is picked on the full val suite only.

Example (eval node, plants registered under /fs2/run/plants/eval)::

    python -m projects.exl_50u.dina_control.eval_watcher \\
        --run-dir /fs2/runs/v3_s0_xxxx --endpoints @/fs2/run/plants/eval --grid-every 5
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

HISTORY_FIELDS = (
    "checkpoint", "iteration", "env_steps", "val_episodes", "val_survive_full",
    "val_survive_ramp", "val_mae_ip_ramp", "val_mae_ip_flat", "table_ip_800_900",
    "val_mean_step_score", "val_mae_kappa", "val_overlimit", "val_du_rms",
    "grid_episodes", "grid_survive_full", "grid_mae_ip_ramp", "grid_mae_ip_flat",
    "wall_s",
)


def find_checkpoints(run_dir: Path) -> list[Path]:
    """Checkpoint directories under run_dir, oldest first."""
    found = []
    for path in Path(run_dir).rglob("checkpoint_*"):
        if not path.is_dir() or "eval_node" in path.parts:
            continue
        if (path / "policies" / "default_policy").is_dir() or (path / "algorithm_state.pkl").exists() \
                or (path / "rllib_checkpoint.json").exists():
            found.append(path)
    return sorted(found, key=lambda item: (item.stat().st_mtime, item.name))


def _algorithm_counters(path: Path) -> tuple[int, float]:
    """(training_iteration, env steps sampled) stored in algorithm_state.pkl, or (-1, nan)."""
    state_file = Path(path) / "algorithm_state.pkl"
    if not state_file.is_file():
        return -1, float("nan")
    try:
        import pickle

        with state_file.open("rb") as handle:
            state = pickle.load(handle)
        iteration = int(state.get("training_iteration", -1))
        steps = (state.get("counters") or {}).get("num_env_steps_sampled", float("nan"))
        return iteration, float(steps)
    except Exception:
        return -1, float("nan")


def _iteration_of(path: Path) -> int:
    """Training iteration of a checkpoint.

    The directory index is not the iteration: with checkpoint_frequency 10,
    checkpoint_000020 holds iteration 210.
    """
    iteration, _steps = _algorithm_counters(path)
    if iteration >= 0:
        return iteration
    try:
        return int(path.name.rsplit("_", 1)[-1])
    except ValueError:
        return -1


def _mean(rows, key) -> float:
    values = []
    for row in rows:
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def summarize_rows(val_rows: list[dict], grid_rows: list[dict] | None = None) -> dict:
    table = [row for row in val_rows if row.get("target_mode") == "table"
             and not row.get("apply_noise")]
    out = {
        "val_episodes": len(val_rows),
        "val_survive_full": _mean(val_rows, "survive_full"),
        "val_survive_ramp": _mean(val_rows, "survive_ramp"),
        "val_mae_ip_ramp": _mean(val_rows, "mae_ip_rel_ramp"),
        "val_mae_ip_flat": _mean(val_rows, "mae_ip_rel_flat"),
        "table_ip_800_900": _mean(table, "ip_800_900"),
        "val_mean_step_score": _mean(val_rows, "mean_step_score"),
        "val_mae_kappa": _mean(val_rows, "mae_kappa"),
        "val_overlimit": _mean(val_rows, "current_overlimit"),
        "val_du_rms": _mean(val_rows, "volt_du_rms"),
        "grid_episodes": len(grid_rows or []),
        "grid_survive_full": _mean(grid_rows or [], "survive_full"),
        "grid_mae_ip_ramp": _mean(grid_rows or [], "mae_ip_rel_ramp"),
        "grid_mae_ip_flat": _mean(grid_rows or [], "mae_ip_rel_flat"),
    }
    return out


def selection_key(summary: dict) -> tuple:
    """Higher is better: full survival first, then the mean of ramp and flat Ip MAE."""
    survive = summary.get("val_survive_full", float("nan"))
    errors = [summary.get("val_mae_ip_ramp"), summary.get("val_mae_ip_flat")]
    finite = [float(v) for v in errors if v is not None and math.isfinite(float(v))]
    err = float(np.mean(finite)) if finite else float("inf")
    return (float(survive) if math.isfinite(float(survive)) else -1.0, -err)


def _env_steps(checkpoint: Path) -> float:
    """Env steps sampled up to this checkpoint (algorithm state, else progress.csv)."""
    stored_iteration, steps = _algorithm_counters(checkpoint)
    if math.isfinite(steps):
        return steps
    iteration = stored_iteration if stored_iteration >= 0 else _iteration_of(checkpoint)
    for parent in [checkpoint.parent, *checkpoint.parents][:4]:
        progress = parent / "progress.csv"
        if not progress.is_file():
            continue
        with progress.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("training_iteration", "")).strip() == str(iteration):
                    for key in ("num_env_steps_sampled_lifetime", "num_env_steps_sampled"):
                        try:
                            return float(row[key])
                        except (KeyError, TypeError, ValueError):
                            continue
    return float("nan")


class Watcher:
    def __init__(self, cfg, run_dir: Path, endpoints, out_dir: Path | None = None,
                 grid_every: int = 0, run_suite=None, val_split: str = "val"):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.endpoints = list(endpoints or [])
        self.out_dir = Path(out_dir) if out_dir else self.run_dir / "eval_node"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.grid_every = int(grid_every)
        self.val_split = str(val_split or "val")
        self.state_path = self.out_dir / "watcher_state.json"
        self.state = self._load_state()
        if run_suite is None:
            from .evaluate_suite import run_suite as _run_suite
            run_suite = _run_suite
        self._run_suite = run_suite

    def _load_state(self) -> dict:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"done": [], "best": None, "count": 0}

    def _save_state(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    def pending(self) -> list[Path]:
        done = set(self.state.get("done") or [])
        return [path for path in find_checkpoints(self.run_dir) if str(path) not in done]

    def evaluate(self, checkpoint: Path) -> dict:
        from .evaluate_suite import write_episodes

        started = time.time()
        dest = self.out_dir / checkpoint.name
        val_rows = self._run_suite(self.cfg, str(checkpoint), split=self.val_split,
                                   ports=self.endpoints or None)
        write_episodes(dest / "val.csv", val_rows)
        grid_rows = None
        count = int(self.state.get("count", 0)) + 1
        if self.grid_every and count % self.grid_every == 0:
            grid_rows = self._run_suite(self.cfg, str(checkpoint), split="grid",
                                        ports=self.endpoints or None)
            write_episodes(dest / "grid.csv", grid_rows)
        summary = summarize_rows(val_rows, grid_rows)
        summary.update({
            "checkpoint": str(checkpoint),
            "iteration": _iteration_of(checkpoint),
            "env_steps": _env_steps(checkpoint),
            "wall_s": round(time.time() - started, 1),
        })
        (dest / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self._append_history(summary)
        best = self.state.get("best")
        if best is None or selection_key(summary) > selection_key(best):
            self.state["best"] = summary
            (self.out_dir / "best.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self.state["done"] = list(self.state.get("done") or []) + [str(checkpoint)]
        self.state["count"] = count
        self._save_state()
        return summary

    def _append_history(self, summary: dict) -> None:
        path = self.out_dir / "val_history.csv"
        new = not path.is_file()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(HISTORY_FIELDS), extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({key: summary.get(key, "") for key in HISTORY_FIELDS})

    def run(self, poll_s: float = 60.0, once: bool = False, latest_only: bool = True) -> None:
        while True:
            pending = self.pending()
            if latest_only and len(pending) > 1:
                # Validation is slower than training; skip to the newest checkpoint.
                skipped = pending[:-1]
                self.state["done"] = list(self.state.get("done") or []) + [str(p) for p in skipped]
                pending = pending[-1:]
            for checkpoint in pending:
                summary = self.evaluate(checkpoint)
                print(json.dumps({k: summary[k] for k in ("checkpoint", "val_survive_full",
                                                          "val_mae_ip_ramp", "val_mae_ip_flat",
                                                          "wall_s")}, ensure_ascii=False,
                                 default=str), flush=True)
            if once:
                return
            if (self.run_dir / "STOP").is_file() and not self.pending():
                return
            time.sleep(float(poll_s))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="评估节点：轮询检查点并跑 val 套件")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--endpoints", default="",
                        help="评估节点的 plant：host:port 列表或 @登记目录；默认 DINA_EVAL_ENDPOINTS")
    parser.add_argument("--out", default="")
    parser.add_argument("--profile", default="full")
    parser.add_argument("--grid-every", type=int, default=0, help="每 N 个检查点加跑一次 grid")
    parser.add_argument("--val-split", default="val",
                        help="每个检查点的主评估 split，默认 val；table14795_clean 只跑无噪声 14795 表任务")
    parser.add_argument("--poll-s", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--all", action="store_true", help="不跳过积压的旧检查点")
    args = parser.parse_args(argv)

    import os

    from .multinode import endpoints_from_env, parse_endpoints
    from .profiles import apply_run_meta, build_config

    endpoints = parse_endpoints(args.endpoints) if args.endpoints else endpoints_from_env(
        "DINA_EVAL_ENDPOINTS")
    if not endpoints and os.environ.get("DINA_PLANT_MODE", "") != "surrogate":
        raise SystemExit("评估节点没有 plant endpoint（--endpoints 或 DINA_EVAL_ENDPOINTS）")
    os.environ.pop("DINA_PLANT_ENDPOINTS", None)
    cfg = build_config(profile=args.profile, start_plants=False, record=False)
    apply_run_meta(cfg, args.run_dir)
    watcher = Watcher(cfg, Path(args.run_dir), endpoints, Path(args.out) if args.out else None,
                      grid_every=args.grid_every, val_split=args.val_split)
    watcher.run(poll_s=args.poll_s, once=args.once, latest_only=not args.all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
