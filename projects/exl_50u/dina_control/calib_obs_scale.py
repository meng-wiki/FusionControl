"""Estimate per-coil |I_PF| scales from short rollouts of an existing policy.

Writes obs_scales.json next to this file. Needs a running plant and a checkpoint.
The placeholder file already in the repo is 1e4 A on every channel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .references import KA500_SHOTS


def collect_scales(model_path: str, port: int, shots=KA500_SHOTS, max_steps: int = 200) -> np.ndarray:
    from .default_ray import ACTION_MAX, ACTION_MIN
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from fusion_control.controller.rl.ray_controller import RayController

    columns = []
    for shot in shots:
        engine = make_engine(
            {"predictor": {"host": "127.0.0.1", "port": int(port), "timeout": 600.0,
                           "action_dim": 11, "auto_connect": False},
             "trainer": {"debugging": {"seed": 0}}},
            port=int(port), shot=int(shot),
        )
        simulator = DinaSimulator(name=f"calib_{shot}", config={
            "engine": engine,
            "shot": int(shot),
            "fixed_shot": int(shot),
            "train_shots": [int(shot)],
            "obs_version": "v1",
            "observation_dim": 8,
            "apply_obs_noise": False,
            "apply_obs_delay": True,
            "max_steps": int(max_steps),
            "target_mode": "table",
            "physics_dr": {"enabled": False},
            "ignore_curriculum_file": True,
            "action_operators": [{
                "name": "rescale",
                "params": {
                    "min_value": list(ACTION_MIN),
                    "max_value": list(ACTION_MAX),
                    "forward_mode": False,
                },
            }],
        })
        controller = RayController(name="calib", config={
            "model_path": model_path,
            "observation_dim": 8,
            "action_dim": 6,
            "action_low": -1.0,
            "action_high": 1.0,
            "algorithm": "PPO",
            "device": "cpu",
            "deterministic": True,
        })
        obs, _info = simulator.reset()
        samples = []
        for _ in range(int(max_steps)):
            action = controller.policy(obs) if controller.is_initialized else np.zeros(6)
            obs, _reward, terminated, truncated, info = simulator.step(action)
            coils = np.asarray(info.get("I_PF", np.zeros(12)), dtype=float).ravel()
            samples.append(np.abs(coils[:11]))
            if terminated or truncated:
                break
        if hasattr(engine, "close"):
            engine.close()
        if samples:
            columns.append(np.vstack(samples))
    if not columns:
        return np.full(11, 1.0e4)
    stacked = np.vstack(columns)
    scale = np.percentile(stacked, 99, axis=0)
    floor = max(1000.0, 0.05 * float(np.median(scale)))
    scale = np.maximum(scale, floor)
    return scale


def _checkpoint_from_run(run_dir: str) -> str:
    root = Path(run_dir)
    if not root.is_dir():
        return ""
    named = [root / "best_monitor", root / "best_eval"]
    for path in named:
        if (path / "rllib_checkpoint.json").is_file() or (path / "policy_state.pkl").is_file():
            return str(path)
    found = sorted(root.rglob("rllib_checkpoint.json"), key=lambda item: item.stat().st_mtime)
    return str(found[-1].parent) if found else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--from-progress-dir", default="")
    parser.add_argument("--port", type=int, default=5591)
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()
    model = args.model_path or _checkpoint_from_run(args.from_progress_dir)
    if not model:
        raise SystemExit("需要 --model-path 或 --from-progress-dir")
    scale = collect_scales(model, args.port, max_steps=args.max_steps)
    path = Path(__file__).with_name("obs_scales.json")
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    payload.update({
        "ipf_scale_A": [float(value) for value in scale],
        "note": "各路 |I_PF| 的 99 分位数，由 calib_obs_scale.py 写入。",
    })
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
