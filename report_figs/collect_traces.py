"""Re-run M1'' validation episodes on spare plants and save per-step traces.

Run from the FusionControl root (one process, episodes run sequentially):
    python report_figs/collect_traces.py --results <results/DINA_RAY> --port 5600
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from projects.exl_50u.dina_control.default_ray import teacher_path
from projects.exl_50u.dina_control.engine_factory import make_engine
from projects.exl_50u.dina_control.evaluate_suite import (
    VAL_SUITE, _action_fn, _roll_episode, _sim_config,
)
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.profiles import apply_run_meta, build_config

TABLE = dict(VAL_SUITE[0], shot=14795, max_steps=200)
PSEUDO = dict(VAL_SUITE[1], shot=14795, max_steps=200)


def _cfg(run_dir: Path | None):
    cfg = build_config(profile="medium", start_plants=False, record=False, pf34=None)
    if run_dir is not None:
        apply_run_meta(cfg, run_dir)
    else:
        residual = dict(cfg.simulator.residual or {})
        residual.update({"enabled": True, "base": "teacher",
                         "teacher_path": residual.get("teacher_path") or teacher_path()})
        cfg.simulator.residual = residual
    return cfg


def _checkpoint(run_dir: Path) -> Path:
    return sorted((run_dir / "checkpoints/tune/trial-0").glob("checkpoint_*"))[-1]


def _episode(cfg, checkpoint, spec, port):
    sim_cfg = _sim_config(cfg, spec, 0, int(spec["max_steps"]), port)
    sim_cfg["engine"] = make_engine(cfg, port, int(spec["shot"]))
    simulator = DinaSimulator(name="DINA_report", config=sim_cfg)
    action_fn = _action_fn(checkpoint, int(getattr(cfg, "observation_dim", 8)))
    try:
        return _roll_episode(simulator, action_fn, int(spec["max_steps"]))
    finally:
        engine = sim_cfg.get("engine")
        if hasattr(engine, "close"):
            engine.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--out", default="report_figs/data")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {
        "m1t": results / "m1t_s0_259879e1",
        "m1c": results / "m1c_s0_bc8f898f",
        "teacher": None,
    }
    jobs = [("m1t", "table"), ("m1t", "pseudo"), ("m1c", "pseudo"), ("teacher", "pseudo")]
    for label, task in jobs:
        run_dir = runs[label]
        cfg = _cfg(run_dir)
        checkpoint = "teacher" if run_dir is None else str(_checkpoint(run_dir))
        rows = _episode(cfg, checkpoint, TABLE if task == "table" else PSEUDO, args.port)
        path = out / f"trace_{label}_{task}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} steps, failure={rows[-1]['failure']}", flush=True)


if __name__ == "__main__":
    main()
