"""Fallback when both widened M1' runs miss the gate.

Roll the 0714 table policy, fit a linear map from v2 observations to its
normalized action, and stop. Continuation is not started.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "DINA_RAY" / "campaign" / "behavior_clone.json"


def fit(model_path: str, port: int, steps: int = 80) -> dict:
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .evaluate_suite import _action_fn

    host = {
        "predictor": {
            "host": "127.0.0.1", "port": int(port), "timeout": 600.0,
            "action_dim": 11, "auto_connect": False,
        },
        "trainer": {"debugging": {"seed": 0}},
    }
    engine = make_engine(host, port=int(port), shot=14795)
    simulator = DinaSimulator(name="bc", config={
        "engine": engine,
        "obs_version": "v2",
        "observation_dim": 28,
        "shot": 14795,
        "fixed_shot": 14795,
        "train_shots": [14795],
        "is_evaluation": True,
        "apply_obs_noise": False,
        "target_mode": "table",
        "max_steps": int(steps),
        "base_max_steps": int(steps),
        "full_max_steps": int(steps),
        "start_ms_choices": [700],
        "reward_scale": 0.01,
        "seed": 0,
    })
    action_fn = _action_fn(model_path, 28) if model_path else None
    obs, _info = simulator.reset(seed=0)
    rows_x = []
    rows_y = []
    try:
        for _ in range(int(steps)):
            action = np.zeros(6) if action_fn is None else np.asarray(action_fn(obs), dtype=float).ravel()
            rows_x.append(np.asarray(obs, dtype=float).ravel())
            rows_y.append(action[:6])
            obs, _reward, terminated, truncated, info = simulator.step(action)
            if terminated or truncated or info.get("failure"):
                break
    finally:
        if hasattr(engine, "close"):
            engine.close()
    design = np.column_stack([np.vstack(rows_x), np.ones(len(rows_x))])
    coef, *_rest = np.linalg.lstsq(design, np.vstack(rows_y), rcond=None)
    return {"status": "fit", "samples": int(len(rows_x)), "coef": coef.tolist()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--port", type=int, default=5560)
    args = parser.parse_args(argv)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = fit(args.model_path, args.port)
    except Exception as exc:
        payload = {"status": "stopped", "error": str(exc)}
    payload["continue_training"] = False
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print(f"behavior clone recorded at {OUT}; continuation not started")


if __name__ == "__main__":
    main()
