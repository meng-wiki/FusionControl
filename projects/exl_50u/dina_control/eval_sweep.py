"""Offline checkpoint sweep after training: every (checkpoint, episode) pair of the
requested splits goes into one queue, and one worker per plant endpoint pulls the
next episode as soon as its plant is free (no per-checkpoint or per-batch barrier).

Two stages are intended:

    # screen: the fixed 14795 table episode on every checkpoint
    python -m projects.exl_50u.dina_control.eval_sweep --run-dir <run> \\
        --endpoints 127.0.0.1:5620-5651,127.0.0.1:5660-5663 \\
        --splits table14795_clean --checkpoints all --out <run>/eval_sweep/screen

    # final: val suite + grid on the screen's top N (plus the last checkpoint)
    python -m projects.exl_50u.dina_control.eval_sweep --run-dir <run> \\
        --endpoints ... --splits val,grid \\
        --checkpoints top:5:<run>/eval_sweep/screen --include-latest \\
        --out <run>/eval_sweep/final

Finished episodes are appended to <out>/episodes.jsonl, so a rerun resumes.
Ranking uses eval_watcher.selection_key on all episodes of the requested splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import threading
import time
from pathlib import Path

from .eval_watcher import (_env_steps, _iteration_of, find_checkpoints, selection_key,
                           summarize_rows)

SUMMARY_FIELDS = (
    "rank", "checkpoint", "iteration", "env_steps", "episodes", "survive_full",
    "survive_ramp", "mae_ip_ramp", "mae_ip_flat", "mae_ip_mean", "table_ip_800_900",
)


def _job_key(name: str, split: str, index: int) -> str:
    return f"{name}|{split}|{index}"


def _load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[_job_key(row["ckpt"], row["split"], int(row["ep_index"]))] = row
    return done


def _ranked(path: Path) -> list[str]:
    """Checkpoint names of a finished sweep, best first."""
    with (Path(path) / "summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row["checkpoint"] for row in sorted(rows, key=lambda r: int(r["rank"]))]


def resolve_checkpoints(run_dir: Path, spec: str, include_latest: bool) -> list[Path]:
    found = find_checkpoints(run_dir)
    by_name = {path.name: path for path in found}
    if spec == "all":
        chosen = list(found)
    elif spec.startswith("top:"):
        _tag, count, source = spec.split(":", 2)
        chosen = [by_name[name] for name in _ranked(Path(source))[:int(count)]]
    else:
        chosen = [by_name[name.strip()] for name in spec.split(",") if name.strip()]
    if include_latest and found:
        latest = max(found, key=_iteration_of)
        if latest not in chosen:
            chosen.append(latest)
    return chosen


class _Policies:
    """One loaded policy per checkpoint, shared by all workers behind a lock."""

    def __init__(self, observation_dim: int):
        self.observation_dim = int(observation_dim)
        self._load_lock = threading.Lock()
        self._fns: dict[str, object] = {}

    def get(self, checkpoint: Path):
        key = str(checkpoint)
        with self._load_lock:
            if key not in self._fns:
                from .evaluate_suite import _action_fn

                raw = _action_fn(key, self.observation_dim)
                call_lock = threading.Lock()

                def fn(obs, _raw=raw, _lock=call_lock):
                    with _lock:
                        return _raw(obs)

                self._fns[key] = fn
            return self._fns[key]


def sweep(cfg, checkpoints: list[Path], splits: list[str], endpoints, out_dir: Path,
          log=print) -> list[dict]:
    from .evaluate_suite import run_episode, suite_episodes

    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"
    done = _load_done(episodes_path)
    meta = {str(path): (_iteration_of(path), _env_steps(path)) for path in checkpoints}

    jobs = []
    for path in checkpoints:
        for split in splits:
            for index, (spec, seed) in enumerate(suite_episodes(cfg, split)):
                if _job_key(path.name, split, index) not in done:
                    jobs.append((path, split, index, spec, seed))
    # Longest episodes (earliest start) first so the tail is short.
    jobs.sort(key=lambda job: -int(job[3].get("max_steps", 0)))
    total = len(jobs)
    log(f"[sweep] {len(checkpoints)} checkpoints x {splits}: {total} episodes to run, "
        f"{len(done)} already done, {len(endpoints)} plants")

    work: queue.Queue = queue.Queue()
    for job in jobs:
        work.put(job)
    policies = _Policies(int(getattr(cfg, "observation_dim", 8)))
    write_lock = threading.Lock()
    counter = {"done": 0, "failed": 0}
    started = time.time()

    def worker(endpoint):
        failures = 0
        while True:
            try:
                path, split, index, spec, seed = work.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            try:
                row = run_episode(cfg, spec, seed, endpoint, policies.get(path), split)
            except Exception as exc:  # plant hiccup: requeue once per worker, then retire it
                failures += 1
                log(f"[sweep] {endpoint} failed {path.name} {split}#{index}: {exc!r}")
                work.put((path, split, index, spec, seed))
                if failures >= 2:
                    log(f"[sweep] retiring endpoint {endpoint}")
                    with write_lock:
                        counter["failed"] += 1
                    return
                continue
            failures = 0
            iteration, env_steps = meta[str(path)]
            row.update({"ckpt": path.name, "checkpoint_path": str(path), "iteration": iteration,
                        "env_steps": env_steps, "ep_index": index, "endpoint": str(endpoint),
                        "wall_s": round(time.time() - t0, 1)})
            with write_lock:
                with episodes_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                done[_job_key(path.name, split, index)] = row
                counter["done"] += 1
                elapsed = time.time() - started
                log(f"[sweep] {counter['done']}/{total} {path.name} (iter {iteration}) "
                    f"{split}#{index} survive_full={row.get('survive_full')} "
                    f"ep {row['wall_s']:.0f}s, elapsed {elapsed / 60:.1f} min")

    threads = [threading.Thread(target=worker, args=(ep,), daemon=True) for ep in endpoints]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    missing = work.qsize()
    if missing:
        log(f"[sweep] {missing} episodes left unrun ({counter['failed']} endpoints retired)")
    return write_results(checkpoints, splits, done, meta, out_dir, log)


def write_results(checkpoints, splits, done: dict, meta: dict, out_dir: Path, log=print):
    from .evaluate_suite import write_episodes

    summaries = []
    for path in checkpoints:
        pooled = []
        for split in splits:
            rows = sorted((row for row in done.values()
                           if row["ckpt"] == path.name and row["split"] == split),
                          key=lambda row: int(row["ep_index"]))
            if rows:
                write_episodes(out_dir / path.name / f"{split}.csv", rows)
            pooled.extend(rows)
        if not pooled:
            continue
        stats = summarize_rows(pooled)
        iteration, env_steps = meta[str(path)]
        ramp, flat = stats["val_mae_ip_ramp"], stats["val_mae_ip_flat"]
        finite = [v for v in (ramp, flat) if math.isfinite(v)]
        summaries.append({
            "checkpoint": path.name, "checkpoint_path": str(path), "iteration": iteration,
            "env_steps": env_steps, "episodes": len(pooled),
            "survive_full": stats["val_survive_full"], "survive_ramp": stats["val_survive_ramp"],
            "mae_ip_ramp": ramp, "mae_ip_flat": flat,
            "mae_ip_mean": sum(finite) / len(finite) if finite else float("nan"),
            "table_ip_800_900": stats["table_ip_800_900"],
            "per_split": {split: summarize_rows([r for r in pooled if r["split"] == split])
                          for split in splits},
            "_key": selection_key(stats),
        })
    summaries.sort(key=lambda item: item["_key"], reverse=True)
    for rank, item in enumerate(summaries, start=1):
        item["rank"] = rank
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for item in summaries:
            writer.writerow({key: item.get(key, "") for key in SUMMARY_FIELDS})
    if summaries:
        best = {key: value for key, value in summaries[0].items() if key != "_key"}
        best.update({"splits": list(splits),
                     "rule": "survive_full 高者优先，其次 Ip 相对 MAE（爬升段与平顶段均值）低者优先"})
        (out_dir / "best.json").write_text(
            json.dumps(best, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        log(f"[sweep] best {best['checkpoint']} (iter {best['iteration']}): "
            f"survive_full={best['survive_full']:.3f} mae_ip_mean={best['mae_ip_mean']:.4f} "
            f"over {best['episodes']} episodes")
    return summaries


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="训练后离线评估：全部检查点 × 固定考题，按 plant 排队并行")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--endpoints", required=True, help="host:port 列表，可用 a-b 区间，逗号分隔")
    parser.add_argument("--splits", default="table14795_clean", help="逗号分隔，如 val,grid")
    parser.add_argument("--checkpoints", default="all",
                        help="all | checkpoint_000xxx,... | top:N:<screen 输出目录>")
    parser.add_argument("--include-latest", action="store_true", help="同时评最后一个检查点")
    parser.add_argument("--out", required=True)
    parser.add_argument("--profile", default="full")
    args = parser.parse_args(argv)

    import os

    from .multinode import parse_endpoints
    from .profiles import apply_run_meta, build_config

    os.environ.pop("DINA_PLANT_ENDPOINTS", None)
    endpoints = parse_endpoints(args.endpoints)
    cfg = build_config(profile=args.profile, start_plants=False, record=False)
    apply_run_meta(cfg, args.run_dir)
    run_dir = Path(args.run_dir)
    checkpoints = resolve_checkpoints(run_dir, args.checkpoints, args.include_latest)
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = (out_dir / "progress.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        progress.write(line + "\n")
        progress.flush()

    started = time.time()
    sweep(cfg, checkpoints, splits, endpoints, out_dir, log=log)
    log(f"[sweep] wall {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
