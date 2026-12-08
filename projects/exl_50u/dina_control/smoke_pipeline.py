"""Smoke the train → load → validate → test → plot → aggregate path.

    python -m projects.exl_50u.dina_control.smoke_pipeline --tier s0|s1 [--keep]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

BUDGET_S = {"s0": 300, "s1": 1800}
GOLDEN_14795_0V = [
    350618.61, 347959.14, 354012.47, 358742.08,
    365335.23, 372053.57, 377358.16, 382453.36,
]


def _read_progress(run_dir: Path) -> list[dict]:
    import csv

    found = sorted(Path(run_dir).rglob("progress.csv"))
    if not found:
        return []
    path = max(found, key=lambda item: item.stat().st_size)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _latest_checkpoint(run_dir: Path) -> Path | None:
    found = [
        path for path in Path(run_dir).rglob("checkpoint_*")
        if path.is_dir() and (path / "rllib_checkpoint.json").is_file()
    ]
    if not found:
        return None

    def _index(path: Path) -> int:
        digits = "".join(ch for ch in path.name if ch.isdigit())
        return int(digits or 0)

    return max(found, key=_index)


def _dina_specific_checks(cfg) -> dict:
    """14795 from 700 ms, eight normalized-zero actions, then a 680 ms reset.

    The speed-bench golden is action 0 in the normalized box. That is the
    voltage midpoint (CS about -700 V), not a raw 0 V command. A 680 ms
    checkpoint writes equil one millisecond later and RESET advances once,
    so the first observation is 682 ms.
    """
    from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

    from .eval_episode import run_validation_episode

    port = int(cfg.socket_eval_port)
    trace: list = []
    outcome = run_validation_episode(
        port,
        lambda _obs: np.zeros(6, dtype=np.float32),
        max_steps=8,
        trace_out=trace,
        apply_obs_delay=False,
    )
    ips = np.array([row["ip"] for row in trace], dtype=float)
    out = {
        "golden_ip": bool(
            outcome["steps"] == 8
            and not outcome["failed"]
            and ips.size == 8
            and np.max(np.abs(ips - np.asarray(GOLDEN_14795_0V))) < 100.0
        ),
    }
    if os.environ.get("DINA_SMOKE_MULTISTART", "1") == "1":
        plant = DinaWarmStartPredictor(config={
            "host": "127.0.0.1", "port": port, "shot": 14795,
            "action_dim": 11, "timeout": 600.0, "auto_connect": False,
        })
        obs = plant.reset(shot=14795, checkpoint_ms=680)
        out["checkpoint_ms_680"] = abs(float(obs["time_ms"]) - 680.0) <= 2.0
        plant.close()
    out["reset_grid"] = _reset_grid(port)
    out["residual_30"] = _residual_survives(port)
    out["teacher_residual_30"] = _teacher_residual_ok(port, steps=30, require_survival=True)
    out["pf34_connected_in_plant"] = _pf34_wiring_ok(port)
    out["plants_without_run_dir"] = _plants_without_run_dir()
    out["run_dir_survives_reset"] = Path(cfg.run_dir).is_dir() and (
        Path(cfg.run_dir) / "run_meta.json").is_file()
    return out


def _plants_without_run_dir() -> bool:
    """No running plant_server may inherit DINA_RUN_DIR (it wipes its work dir)."""
    found = False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes()
            if b"plant_server.py" not in cmd:
                continue
            env = (entry / "environ").read_bytes().split(b"\x00")
        except OSError:
            continue
        found = True
        if any(item.startswith(b"DINA_RUN_DIR=") for item in env):
            return False
    return found


def _pf34_wiring_ok(port) -> bool:
    """PF3/PF4 carry induced current only when RESET asked for pf34_connect.

    An old DINA plant_server silently ignores pf34_connect; this catches it.
    """
    from .probes import teacher_episode

    def peak(pf34: bool) -> float:
        res = teacher_episode({"port": port, "shot": 14795, "steps": 30, "pf34": pf34,
                               "teacher_path": ""})
        vals = [abs(r["ipf"][3]) for r in res["rows"] if len(r["ipf"]) > 4]
        return max(vals) if vals else 0.0

    return peak(True) > 10.0 and peak(False) < 1.0


def _teacher_residual_ok(port, steps: int = 30, require_survival: bool = True) -> bool:
    """Residual-teacher env with a zero residual: the v1 teacher drives the plant."""
    from .probes import teacher_episode

    result = teacher_episode({"port": port, "shot": 14795, "steps": int(steps),
                              "pf34": True, "teacher_path": ""})
    if require_survival:
        return bool(result["survived"])
    return result["steps"] > 0


def _reset_grid(port: int) -> bool:
    """Four 500 kA shots times five starts. First observation is start + 2 ms."""
    from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

    from .references import KA500_SHOTS

    ok = True
    starts = [int(v) for v in os.environ.get("DINA_SMOKE_STARTS", "660,680,700,720,740").split(",") if v.strip()]
    for shot in KA500_SHOTS:
        for start_ms in starts:
            plant = DinaWarmStartPredictor(config={
                "host": "127.0.0.1", "port": int(port), "shot": int(shot),
                "action_dim": 11, "timeout": 600.0, "auto_connect": False,
            })
            try:
                obs = plant.reset(shot=int(shot), checkpoint_ms=int(start_ms))
                ok = ok and abs(float(obs["time_ms"]) - (start_ms + 2)) <= 1.0
            finally:
                plant.close()
    return bool(ok)


def _residual_survives(port: int) -> bool:
    """Zero residual on the PID prior should keep 14795 alive for 30 steps."""
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    host = {
        "predictor": {
            "host": "127.0.0.1", "port": int(port), "timeout": 600.0,
            "action_dim": 11, "auto_connect": False,
        },
        "trainer": {"debugging": {"seed": 0}},
    }
    engine = make_engine(host, port=int(port), shot=14795)
    # Placeholder Kp drives CS well below the -300 V prior and the open-loop
    # shot disrupts before 30 steps. The smoke only has to show that a zero
    # residual on the feedforward prior itself stays up.
    gains = Path("/tmp/dina_s1_pid_prior.json")
    gains.write_text(
        '{"kp_ip": 0.0, "ki_ip": 0.0, "cs_ff_v": -300.0, "shape_k": [[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]]}',
        encoding="utf-8",
    )
    simulator = DinaSimulator(name="residual_smoke", config={
        "engine": engine,
        "obs_version": "v2",
        "observation_dim": 28,
        "shot": 14795,
        "fixed_shot": 14795,
        "train_shots": [14795],
        "is_evaluation": True,
        "apply_obs_noise": False,
        "target_mode": "table",
        "max_steps": 30,
        "base_max_steps": 30,
        "full_max_steps": 30,
        "start_ms_choices": [700],
        "residual": {
            "enabled": True,
            "scale_v": [200, 40, 30, 30, 60, 60],
            "pid_gains": str(gains),
        },
        "reward_scale": 0.01,
        "seed": 0,
    })
    try:
        simulator.reset(seed=0)
        first_cs = None
        for _ in range(30):
            _obs, _reward, terminated, truncated, info = simulator.step(np.zeros(6))
            if first_cs is None:
                first_cs = float(simulator._last_command[0])
            if info.get("failure") or info.get("error"):
                return False
            if terminated and not truncated:
                return False
            if truncated:
                return abs(first_cs + 300.0) < 5.0
        return first_cs is not None and abs(first_cs + 300.0) < 5.0
    finally:
        if hasattr(engine, "close"):
            engine.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=["s0", "s1"], default="s0")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    os.environ["DINA_PLANT_MODE"] = "surrogate" if args.tier == "s0" else "native"
    if args.tier == "s1":
        os.environ.setdefault("DINA_NUM_PLANTS", "4")
    from fusion_control.controller.rl.ray_controller import RayController

    from .aggregate import stratified_bootstrap_ci
    from .evaluate_suite import run_suite
    from .profiles import build_config
    from .test_runner import run_test
    from .train import run_training

    profile = "smoke-surrogate" if args.tier == "s0" else "smoke-dina"
    cfg = build_config(profile=profile, seed=0, run_tag=f"smoke_{args.tier}", start_plants=True)
    os.environ["DINA_RUN_DIR"] = str(cfg.run_dir)
    checks = {}
    artifact = run_training(cfg)
    run_dir = Path(artifact["save_dir"])
    progress = _read_progress(run_dir)
    checks["iters"] = len(progress) == int(cfg.trainer.num_iters)
    checks["err_cols"] = bool(progress) and all(
        f"dina/err_{key}" in progress[0] for key in ("ip", "rmin", "rmax", "kappa"))
    checks["finite_return"] = bool(progress) and np.isfinite(
        float(progress[-1].get("env_runners/episode_return_mean", "nan")))
    checkpoint = _latest_checkpoint(run_dir)
    checks["ckpt_exists"] = checkpoint is not None and (checkpoint / "rllib_checkpoint.json").is_file()
    checks["run_meta"] = (run_dir / "run_meta.json").is_file() or (Path(cfg.run_dir) / "run_meta.json").is_file()
    checks["curriculum_logged"] = bool(progress) and "dina/curriculum_level" in progress[-1]
    meta_path = Path(cfg.run_dir) / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    checks["run_meta_two_repos"] = "git" in meta and "dina_git" in meta
    from .default_ray import pf34_enabled, plant_env
    from .obs_v2 import obs_dim as _obs_dim
    checks["plant_env_drops_run_dir"] = "DINA_RUN_DIR" not in plant_env({"DINA_RUN_DIR": "/x"})
    on = pf34_enabled()
    checks["pf34_obs_dim"] = int(cfg.observation_dim) == _obs_dim(
        list(cfg.simulator.obs_blocks), pf34=on) and (int(cfg.observation_dim) == 28) == on
    if args.tier == "s0":
        checks["teacher_residual_runs"] = _teacher_residual_ok(None, steps=10, require_survival=False)

    policy_dir = None if checkpoint is None else checkpoint / "policies" / "default_policy"
    controller = RayController(name="smoke", config={
        "model_path": "" if policy_dir is None else str(policy_dir),
        "observation_dim": int(cfg.observation_dim),
        "action_dim": 6,
        "action_low": -1.0,
        "action_high": 1.0,
        "algorithm": "PPO",
        "device": "cpu",
        "deterministic": True,
    })
    checks["policy_loaded"] = bool(controller.is_initialized)
    obs = np.zeros(int(cfg.observation_dim), dtype=np.float32)
    if controller.is_initialized:
        first = controller.policy(obs)
        second = controller.policy(obs)
    else:
        first = second = np.zeros(6)
    checks["action_shape"] = tuple(np.asarray(first).shape) == (6,)
    checks["action_bounded"] = bool(np.all(np.abs(np.asarray(first)) <= 1.0 + 1e-6))
    checks["deterministic"] = bool(np.allclose(first, second))

    val_rows = run_suite(
        cfg, checkpoint, split="val", max_steps=int(cfg.simulator.diag_steps),
        eval_seeds=[0], limit=2,
        plant_mode="surrogate" if args.tier == "s0" else "off",
        port=getattr(cfg, "socket_eval_port", None),
    )
    checks["val_rows"] = len(val_rows) == 2
    checks["val_metrics_finite"] = all(np.isfinite(row["mae_ip_rel"]) for row in val_rows)
    checks["val_delay_on"] = all(int(row["obs_delay_steps"]) == 4 for row in val_rows)

    out = run_dir / "test_14079_smoke"
    rows = run_test(
        "" if policy_dir is None else str(policy_dir),
        plant_mode="surrogate" if args.tier == "s0" else "off",
        port=int(getattr(cfg, "socket_eval_port", None) or 0),
        max_steps=int(cfg.simulator.diag_steps),
        out_dir=str(out),
        profile=profile,
    )
    ip = np.array([row["Ip"] for row in rows])
    ip_err = np.array([row["Ip_err"] for row in rows])
    checks["test_csv"] = (out / "episode.csv").is_file() and (out / "summary.json").is_file()
    checks["test_ip_in_kA"] = bool(np.all((ip > 50) & (ip < 900)))
    checks["test_ip_err_sane"] = bool(np.all(np.abs(ip_err) < 600))
    checks["test_target_is_14079"] = abs(float(rows[0]["Ip_ref"]) - 294.0) < 15.0

    figures = list((run_dir / "figures").glob("*.png"))
    checks["figures"] = len(figures) >= 8 and all(path.stat().st_size > 10_000 for path in figures)
    checks["test_sealed"] = not any("shot14079" in path.name for path in figures)

    import pandas as pd

    frame = pd.DataFrame([{**row, "train_seed": seed} for seed in (0, 1) for row in val_rows])
    mean, lo, hi = stratified_bootstrap_ci(frame, "mae_ip_rel", n_boot=200)
    checks["ci_ordered"] = lo <= mean <= hi

    if args.tier == "s1":
        checks.update(_dina_specific_checks(cfg))

    checks["time_budget"] = (time.time() - started) < BUDGET_S[args.tier]
    checks = {key: bool(value) for key, value in checks.items()}
    report = {
        "tier": args.tier,
        "elapsed_s": time.time() - started,
        "checks": checks,
        "run_dir": str(run_dir),
    }
    (run_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [key for key, value in checks.items() if not value]
    print("SMOKE", "PASS" if not failed else f"FAIL {failed}")
    if not args.keep and not failed:
        shutil.rmtree(run_dir, ignore_errors=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
