# -*- coding: utf-8 -*-
"""Closed-loop test of a trained (or zero) policy on shot 14079, 700-1200 ms."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from fusion_control.system.base_system import UnitSystem
from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

try:
    from default_ray import get_config
    from dina_simulator import DinaSimulator
    from references import TEST_SHOT
except ImportError:
    from .default_ray import get_config
    from .dina_simulator import DinaSimulator
    from .references import TEST_SHOT


def _maybe_load_controller(system, model_path: str):
    if not model_path:
        return
    from fusion_control.controller.rl.ray_controller import RayController

    cfg = {
        "model_path": model_path,
        "observation_dim": system.simulator.observation_dim,
        "action_dim": system.simulator.action_dim,
        "action_low": -1.0,
        "action_high": 1.0,
        "algorithm": "PPO",
        "device": "cpu",
        "deterministic": True,
    }
    system.controller = RayController(name="DINA_Controller", config=cfg)


def run_test(model_path: str = "", port: int = 5560, start_docker: bool = True):
    os.environ.setdefault("DINA_SKIP_DOCKER", "0" if start_docker else "1")
    config = get_config(start_docker=start_docker)
    if start_docker:
        plant_dir = Path(__file__).resolve().parents[1] / "envs" / "DINAmodel"
        os.system(f"cd {plant_dir} && python3 scripts/start_plants.py stop")
        os.system(
            f"cd {plant_dir} && python3 scripts/start_plants.py start "
            f"-n 1 -p {port} -c 1 -m 4G"
        )
    config.predictor.port = port
    config.predictor.shot = TEST_SHOT
    config.simulator.engine = DinaWarmStartPredictor(config=config.predictor)
    config.simulator.apply_obs_noise = False
    config.simulator.shot = TEST_SHOT
    config.simulator.fixed_shot = TEST_SHOT
    config.simulator.train_shots = [TEST_SHOT]
    config.simulator.max_steps = 500
    simulator = DinaSimulator(name="DINA_test", config=config.simulator)
    system = UnitSystem(
        name="EXL_50U_DINA_TEST",
        simulator=simulator,
        config=config.system,
    )
    _maybe_load_controller(system, model_path)

    obs, info = simulator.reset()
    rows = []
    terminated = truncated = False
    while not (terminated or truncated):
        if system.controller is not None:
            action = system.controller.compute(obs)
        else:
            action = np.zeros(simulator.action_dim, dtype=np.float32)
        obs, reward, terminated, truncated, step_info = simulator.step(action)
        target = np.asarray(step_info.get("target", obs[4:8]), dtype=float)
        meas = obs[:4]
        err = meas - target
        rows.append({
            "time_ms": float(step_info.get("time_ms", 0.0) or 0.0),
            "shot": int(step_info.get("shot", TEST_SHOT)),
            "reward": float(reward),
            "Ip": float(meas[0]),
            "Rmin": float(meas[1]),
            "Rmax": float(meas[2]),
            "kappa": float(meas[3]),
            "Ip_ref": float(target[0]),
            "Rmin_ref": float(target[1]),
            "Rmax_ref": float(target[2]),
            "kappa_ref": float(target[3]),
            "Ip_err": float(err[0]),
            "Rmin_err": float(err[1]),
            "Rmax_err": float(err[2]),
            "kappa_err": float(err[3]),
        })

    out_dir = Path(config.system.save_path) / "test_14079"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "episode.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "time_ms", "reward"])
        writer.writeheader()
        writer.writerows(rows)
    if rows:
        print(f"steps={len(rows)} t_end={rows[-1]['time_ms']:.1f} ms "
              f"mean_reward={np.mean([r['reward'] for r in rows]):.2f}")
        print(f"Ip_ref range {min(r['Ip_ref'] for r in rows):.1f}–"
              f"{max(r['Ip_ref'] for r in rows):.1f} kA "
              f"(14079 实验/EFIT，不是 500 kA 表)")
    print(f"saved {csv_path}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--skip-docker", action="store_true")
    args = ap.parse_args()
    run_test(args.model_path, args.port, start_docker=not args.skip_docker)


if __name__ == "__main__":
    main()
