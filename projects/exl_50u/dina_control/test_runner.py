# -*- coding: utf-8 -*-
"""Closed-loop test of a trained (or zero-volt) policy on shot 14079."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from fusion_control.system.base_system import UnitSystem

try:
    from default_ray import get_config, zero_volt_action
    from dina_simulator import DinaSimulator
    from references import TEST_SHOT
except ImportError:
    from .default_ray import get_config, zero_volt_action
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
    if not system.controller.is_initialized:
        raise RuntimeError(f"策略没有加载成功: {model_path}")


def run_test(model_path: str = "", port: int = 5560, plant_mode: str = "native",
             max_steps: int = 500, eval_seed: int = 0, apply_noise: bool = False,
             out_dir: str | None = None, profile: str = "", engine=None):
    """plant_mode: native | docker | surrogate | off. off means the plant is already up."""
    previous_mode = os.environ.get("DINA_PLANT_MODE")
    os.environ["DINA_PLANT_MODE"] = "off" if plant_mode == "off" else plant_mode
    try:
        return _run_test_body(
            model_path, port, plant_mode, max_steps, eval_seed, apply_noise,
            out_dir, profile, engine,
        )
    finally:
        if previous_mode is None:
            os.environ.pop("DINA_PLANT_MODE", None)
        else:
            os.environ["DINA_PLANT_MODE"] = previous_mode


def _run_test_body(model_path, port, plant_mode, max_steps, eval_seed, apply_noise,
                   out_dir, profile, engine):
    if profile:
        from .profiles import build_config
        config = build_config(
            profile=profile, seed=int(eval_seed), run_tag="test14079",
            start_plants=(plant_mode == "native"),
            record=False,
        )
    else:
        config = get_config()
    from .engine_factory import make_engine

    config.predictor.port = int(port or 0)
    config.predictor.shot = TEST_SHOT
    config.simulator.engine = engine or make_engine(config, port=port, shot=TEST_SHOT)
    config.simulator.apply_obs_noise = bool(apply_noise)
    config.simulator.apply_obs_delay = True
    config.simulator.target_mode = "fixed"
    config.simulator.target_override = {"mode": "fixed"}
    config.simulator.physics_dr = {"enabled": False}
    config.simulator.seed = int(eval_seed)
    config.simulator.shot = TEST_SHOT
    config.simulator.fixed_shot = TEST_SHOT
    config.simulator.train_shots = [TEST_SHOT]
    config.simulator.max_steps = int(max_steps)
    config.simulator.base_max_steps = int(max_steps)
    config.simulator.full_max_steps = int(max_steps)
    config.simulator.ignore_curriculum_file = True
    config.simulator.start_ms_override = 700
    simulator = DinaSimulator(name="DINA_test", config=config.simulator)
    system = UnitSystem(
        name="EXL_50U_DINA_TEST",
        simulator=simulator,
        config=config.system,
    )
    _maybe_load_controller(system, model_path)

    obs, info = simulator.reset(seed=int(eval_seed))
    rows = []
    terminated = truncated = False
    while not (terminated or truncated):
        if system.controller is not None:
            action = system.controller.policy(obs)
        else:
            action = simulator.zero_volt_policy_action()
        obs, reward, terminated, truncated, step_info = simulator.step(action)
        target = np.asarray(step_info.get("target", np.zeros(4)), dtype=float)
        meas = simulator.physical_measurement(step_info)
        err = meas - target
        volts = np.asarray(getattr(simulator, "_last_command", np.zeros(6)), dtype=float)
        rows.append({
            "time_ms": float(step_info.get("time_ms", 0.0) or 0.0),
            "shot": int(step_info.get("shot", TEST_SHOT)),
            "reward": float(reward),
            "failure": bool(step_info.get("failure") or step_info.get("error")),
            "Ip": float(meas[0]),
            "Rmin": float(meas[1]),
            "Rmax": float(meas[2]),
            "kappa": float(meas[3]),
            "Ip_ref": float(target[0]) if target.size else float("nan"),
            "Rmin_ref": float(target[1]) if target.size > 1 else float("nan"),
            "Rmax_ref": float(target[2]) if target.size > 2 else float("nan"),
            "kappa_ref": float(target[3]) if target.size > 3 else float("nan"),
            "Ip_err": float(err[0]),
            "Rmin_err": float(err[1]) if err.size > 1 else float("nan"),
            "Rmax_err": float(err[2]) if err.size > 2 else float("nan"),
            "kappa_err": float(err[3]) if err.size > 3 else float("nan"),
            "obs_delay_steps": int(step_info.get("obs_delay_steps", 0) or 0),
            "V_CS": float(volts[0]) if volts.size else float("nan"),
            "V_PF12": float(volts[1]) if volts.size > 1 else float("nan"),
            "V_PF34": float(volts[2]) if volts.size > 2 else float("nan"),
            "V_PF56": float(volts[3]) if volts.size > 3 else float("nan"),
            "V_PF78": float(volts[4]) if volts.size > 4 else float("nan"),
            "V_PF910": float(volts[5]) if volts.size > 5 else float("nan"),
        })

    from .evaluate_suite import summarize_episode

    dest = Path(out_dir or Path(config.system.save_path) / "test_14079")
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / "episode.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["time_ms"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        row.setdefault("start_ms", 700)
    summary = summarize_episode(rows, max_steps=int(max_steps))
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if rows:
        print(f"steps={len(rows)} t_end={rows[-1]['time_ms']:.1f} ms "
              f"mean_reward={np.mean([row['reward'] for row in rows]):.2f}")
        print(f"Ip_ref range {min(row['Ip_ref'] for row in rows):.1f}–"
              f"{max(row['Ip_ref'] for row in rows):.1f} kA "
              f"(14079 的 400 kA 分段目标表)")
    print(f"saved {csv_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--port", type=int, default=5560)
    parser.add_argument("--plant-mode", default="native",
                        choices=["native", "docker", "surrogate", "off"])
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--profile", default="")
    args = parser.parse_args()
    run_test(
        args.model_path, args.port, args.plant_mode, args.max_steps,
        args.eval_seed, args.noise, args.out_dir or None, args.profile,
    )


if __name__ == "__main__":
    main()
