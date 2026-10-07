#!/usr/bin/env python3
"""Smoke the DINA plant: RESET all shots, then 14795 zero-voltage steps."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from dina_predictor import DinaWarmStartPredictor  # noqa: E402

SHOTS = (14488, 14793, 14794, 14795, 14079)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5570)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--start", action="store_true",
                    help="start one isolated plant on --port")
    args = ap.parse_args()

    if args.start:
        os.system(f"cd {PKG} && python3 scripts/start_plants.py start "
                  f"-n 1 -p {args.port} -c 1 -m 4G --prefix dina_smoke_")
        time.sleep(3)

    pred = DinaWarmStartPredictor(config={
        "host": args.host, "port": args.port, "timeout": 600.0})
    for shot in SHOTS:
        obs = pred.reset(shot=shot)
        print(f"RESET {shot}: t={obs['time_ms']:.1f} ms Ip={obs['Ip']/1e3:.1f} kA "
              f"Rmin={obs['Rmin']:.3f} Rmax={obs['Rmax']:.3f} "
              f"kappa={obs['kappa']:.3f} fail={obs['failure']}")
        if obs["failure"] or not np.isfinite(obs["Ip"]):
            print("RESET failed", file=sys.stderr)
            return 1
        if abs(obs["time_ms"] - 700.0) > 15.0:
            print("time_ms not near 700", file=sys.stderr)
            return 1

    obs = pred.reset(shot=14795)
    last_vs = obs.get("VS_V", 0.0)
    for i in range(args.steps):
        obs = pred.step(np.zeros(11))
        if obs["failure"]:
            print(f"STEP {i} failed: {obs}", file=sys.stderr)
            return 1
        last_vs = obs.get("VS_V", last_vs)
    print(f"14795 {args.steps} zero-V steps → t={obs['time_ms']:.1f} ms "
          f"VS_V={last_vs:.3f}")

    pred.reset(shot=14795)
    print("reconnect RESET ok")
    pred.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
