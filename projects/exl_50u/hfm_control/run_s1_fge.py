# -*- coding: utf-8 -*-
"""Closed loop: S1Controller <-> FGESimulator(HFMSocketPredictor) on a running hfm_server container.

    python projects/exl_50u/hfm_control/run_s1_fge.py --port 2241 --steps 500 --seed 0 --out results/run1

Loop (run_closed_loop of fusion_control UnitSystem):
    controller.reset(); obs, info = simulator.reset()
    for step in range(max_steps):
        history["info"] += [info]
        action = controller.step(obs["observation"], obs["target"], history)   # UREC 12
        obs, _, term, trunc, info = simulator.step(action)
        history["actions"] += [action]   # previous UREC for uout_to_urec
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "default_config"))

from default import get_config  # noqa: E402
from projects.exl_50u.envs.Environment_enn.fge_simulator import FGESimulator  # noqa: E402
from projects.exl_50u.hfm_control.s1_controller import S1Controller  # noqa: E402


def run_closed_loop(controller, simulator, max_steps):
    history: dict[str, list] = {}

    def record(**kw):
        for k, v in kw.items():
            history.setdefault(k, []).append(v)

    controller.reset()
    observation, info = simulator.reset()
    for _ in range(max_steps):
        record(info=info)
        obs, target = observation["observation"], observation["target"]
        action = controller.step(obs, target, history)
        next_obs, reward, term, trunc, info = simulator.step(action)
        if term or info.get("failure"):
            break
        record(observations=obs, actions=action, rewards=reward, targets=target)
        observation = next_obs
        if term or trunc:
            break
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=2241, help="hfm_server LISTEN_PORT on 127.0.0.1")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0, help="numpy global seed (observation noise)")
    ap.add_argument("--mode", choices=["train", "deploy"], default="train",
                    help="train: hfm noise + 3 ms delay on; deploy: off")
    ap.add_argument("--out", default=str(ROOT / "results" / "s1_it1080_fge"))
    ap.add_argument("--stub", action="store_true", help="offline stand-in engine instead of FGE (pipeline check)")
    args = ap.parse_args()
    np.random.seed(args.seed)

    config = get_config(docker_port=args.port, max_steps=args.steps, run_mode=args.mode)
    print("observation_operators:", json.dumps([dict(o) for o in config.system.observation_operators], default=str))
    if args.stub:
        from projects.exl_50u.hfm_control.stub_engine import StubEngine
        engine = StubEngine(config.initial_values)
    else:
        from projects.exl_50u.envs.HFMmodel.hfm_predictor import HFMSocketPredictor
        engine = HFMSocketPredictor(config=config.predictor.to_dict())
    sim_cfg = config.simulator.to_dict()
    sim_cfg["engine"] = engine
    simulator = FGESimulator(name="HFM", config=sim_cfg)
    controller = S1Controller(name="S1_it1080", config=config.controller.to_dict())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist = run_closed_loop(controller, simulator, args.steps)
    wall = time.time() - t0
    simulator.close()

    raw = np.asarray([[float(o[k]) for k in ("Ip", "Rmin", "Rmax", "kappa")]
                      + [float(v) for v in list(o["I_PF"])[:12]]
                      + [float(o.get("Z", np.nan)) if np.ndim(o.get("Z", np.nan)) == 0 else np.nan]
                      for o in (i["observation"] for i in hist.get("info", []))], dtype=float)
    tr = controller.trace
    np.savez(out / "trace.npz", raw=raw, actions=np.asarray(hist.get("actions", []), dtype=float),
             **{k: np.asarray([t[k] for t in tr]) for k in ("obs28", "a", "volts_S", "uout7", "target", "rel_err")})
    tgt = np.asarray(config.target_trajectory)[:len(raw)]
    rel = (raw[:, :4] - tgt) / tgt
    keys = list(config.target_keys)
    summary = {"steps_done": len(tr), "steps_req": args.steps, "wall_s": round(wall, 1), "seed": args.seed,
               "mode": args.mode, "port": args.port, "stub": args.stub,
               "policy_global_timestep": controller.net.global_timestep,
               "final": dict(zip(keys, raw[-1, :4].tolist()))}
    for lo, name in ((0, "all"), (max(len(rel) - 50, 0), "last50")):
        summary[f"mean_abs_rel_{name}"] = dict(zip(keys, np.abs(rel[lo:]).mean(0).round(5).tolist()))
    summary["max_coil_ratio"] = float((np.abs(raw[:, 4:15]) / (np.array([30, 14, 14] + [12] * 8) * 1e3)).max())
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
