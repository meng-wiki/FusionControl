#!/usr/bin/env python3
"""Node checks for the CS ±1499 V run. This file does not start training.

``numbers`` and ``command-regression`` need no plant. ``preflight`` is the
job assertion that follows the existing ``preflight-ok`` block. ``probe`` and
``openloop`` need a local plant_server; 14795 uses the old-device mirror and
20561 uses the IMAS mirror. Do not point either command at a remote host.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

# shot, start_ms, noise seeds, window end_ms, disruption ms from the draft §5.3.
OPEN_LOOP = (
    (14795, 660, (411, 421, 431), 1200, 857),
    (14795, 680, (412, 422, 432), 1200, 874),
    (14795, 700, (413, 423, 433), 1200, 881),
    (14795, 720, (414, 424, 434), 1200, 895),
    (14795, 740, (415, 425, 435), 1200, 911),
    (20561, 650, (511, 521, 531), 1150, 830),
    (20561, 670, (512, 522, 532), 1150, 830),
    (20561, 690, (513, 523, 533), 1150, 862),
)
OLD_MIN = np.array([-1499.0, -230.0, -172.0, -172.0, -348.0, -348.0])
OLD_MAX = np.array([100.0, 230.0, 172.0, 172.0, 348.0, 348.0])
RAIL_V = 1469.0


def command_matches_old_box(origin) -> int:
    """a=0 commands the origin on both boxes, at every millisecond of the windows.

    The plant trajectory is therefore unchanged. This does not run the plant
    and does not check the recorded disruption times.
    """
    from .default_ray import ACTION_MAX, ACTION_MIN
    from .start_bias import fixed_slope_volts

    bias = np.asarray(origin, dtype=float).ravel()
    action = np.zeros(bias.size)
    checked = 0
    for shot, start, _seeds, end, _stop in OPEN_LOOP:
        for t_ms in range(int(start), int(end) + 1):
            new = fixed_slope_volts(action, bias, ACTION_MIN, ACTION_MAX)
            old = fixed_slope_volts(action, bias, OLD_MIN, OLD_MAX)
            if not np.allclose(new, bias, atol=1e-9) or not np.allclose(new, old, atol=1e-9):
                raise RuntimeError(
                    f"开环命令电压在 {shot} {t_ms} ms 与旧电压盒不一致，停下，不开训。")
            checked += 1
    return checked


def numbers() -> None:
    """Print the section-2.2 values and exit 1 if any of them disagree."""
    from .default_ray import ACTION_MAX, ACTION_MIN, zero_volt_action
    from .start_bias import fixed_slope, start_bias_volts
    from .voltage_step import voltage_step_scale

    scale = [float(value) for value in voltage_step_scale(ACTION_MIN, ACTION_MAX)]
    origin = float(start_bias_volts(14488, 700)[0])
    checks = {
        "ACTION_MIN[0]": (float(ACTION_MIN[0]), -1499.0),
        "ACTION_MAX[0]": (float(ACTION_MAX[0]), 1499.0),
        "zero_volt_action[0]": (float(zero_volt_action()[0]), 0.0),
        "fixed_slope[0]": (float(fixed_slope(ACTION_MIN, ACTION_MAX)[0]), 1499.0),
        "voltage_step_scale": (scale, [48.0, 13.8, 10.3, 10.3, 20.9, 20.9]),
    }
    failed = False
    for name, (got, want) in checks.items():
        ok = np.allclose(got, want, rtol=0.0, atol=1e-9)
        print(f"{name} = {got}  expected {want}  {'ok' if ok else 'MISMATCH'}")
        failed = failed or not ok
    rounded = round(origin, 2)
    ok = rounded == -35.83
    print(f"start_bias_volts(14488, 700)[0] = {origin:.6f}  two decimals {rounded}  "
          f"{'ok' if ok else 'MISMATCH'}")
    failed = failed or not ok
    real = start_bias_volts(14488, 700)
    checked = command_matches_old_box(real)
    print(f"open-loop command milliseconds checked = {checked}")
    if failed:
        raise SystemExit(1)
    print("numbers-ok", flush=True)


def preflight() -> None:
    """Assertions that follow the existing preflight-ok block. Does not train."""
    import os

    from .default_ray import (
        ACTION_MAX, ACTION_MIN, budget_steps, drop_step, iters_for_budget,
    )
    from .profiles import git_revision
    from .selection import (
        E1_FACTOR, E1_PATIENCE, EARLY_STOP_STEPS, e1_count_from_iteration,
    )
    from .voltage_step import voltage_step_scale

    assert os.environ["DINA_BUDGET_STEPS"] == "1200000"
    assert os.environ["DINA_TRAIN_BATCH"] == "960"
    assert os.environ["DINA_E1_FROM_ITERATION"] == "980"
    assert "DINA_E1_RECORD_ONLY" not in os.environ
    assert "DINA_INITIAL_CHECKPOINT" not in os.environ
    assert budget_steps() == 1_200_000
    assert drop_step(1_200_000) == 921_600
    assert iters_for_budget(1_200_000) == 1250
    assert e1_count_from_iteration() == 980
    assert E1_FACTOR == 0.98 and E1_PATIENCE == 6
    assert EARLY_STOP_STEPS == 200_000
    assert ACTION_MAX[0] == 1499
    assert ACTION_MIN[0] == -1499
    scale = [float(value) for value in voltage_step_scale(ACTION_MIN, ACTION_MAX)]
    assert scale == [48.0, 13.8, 10.3, 10.3, 20.9, 20.9], scale
    revision = git_revision()
    if revision.get("dirty") or not revision.get("head"):
        raise SystemExit("FusionControl 工作区相对 HEAD 有改动，拒绝开训")
    from .default_ray import dina_root
    dina_rev = git_revision(dina_root())
    if dina_rev.get("dirty") or not dina_rev.get("head"):
        raise SystemExit(f"DINA 仓库 {dina_root()} 有改动或不是 git 仓库，拒绝开训")
    print("cs1499-preflight-ok", flush=True)


def _cs_rail_fraction(rows) -> float:
    volts = [float(row.get("V_CS", float("nan"))) for row in rows]
    finite = [value for value in volts if value == value]
    if not finite:
        return float("nan")
    return sum(abs(value) >= RAIL_V for value in finite) / len(finite)


def probe(port: int, launch: bool) -> None:
    """14795 from 700 ms, a=+1 on CS and 0 elsewhere, five steps."""
    from .default_ray import ACTION_MAX, ACTION_MIN, get_config, launch_plants
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .evaluate_suite import _sim_config
    from .start_bias import fixed_slope_volts, start_bias_volts

    if launch:
        port = launch_plants(port, 1, stop_existing=False)[0]

    cfg = get_config(start_docker=False)
    spec = {
        "shot": 14795, "start_ms": 700, "target_mode": "table",
        "apply_noise": False, "cutoff_ms": 1200.0,
    }
    sim_cfg = _sim_config(cfg, spec, 0, 5, port)
    engine = make_engine(cfg, port, 14795)
    sim_cfg["engine"] = engine
    simulator = DinaSimulator(name="cs1499_probe", config=sim_cfg)
    try:
        simulator.reset(seed=0)
        origin = start_bias_volts(14488, 700)
        action = np.zeros(6, dtype=np.float32)
        action[0] = 1.0
        expected_v = float(fixed_slope_volts(action, origin, ACTION_MIN, ACTION_MAX)[0])
        for step in range(1, 6):
            _obs, _reward, _terminated, _truncated, info = simulator.step(action)
            reason = str(info.get("failure_reason") or "")
            if reason == "plant_error" or info.get("error"):
                raise SystemExit(f"第 {step} 步植物报错: {info.get('error') or reason}")
            commanded = float(info.get("cs_command_v"))
            if not commanded > 100.0:
                raise SystemExit(f"第 {step} 步 CS 命令电压 {commanded} V 没有超过 100 V")
            if abs(commanded - expected_v) > 0.1:
                raise SystemExit(
                    f"第 {step} 步 CS 命令电压 {commanded} V，期望 {expected_v} V")
            print(f"probe step {step} cs_command_v={commanded:.2f}", flush=True)
    finally:
        if hasattr(engine, "close"):
            engine.close()
    print("probe-ok", flush=True)


def openloop(port: int, launch: bool, shot_filter: int | None) -> None:
    """Action fixed at 0. Stop if a disruption millisecond disagrees with §5.3."""
    from .default_ray import get_config, launch_plants
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .evaluate_suite import _roll_episode, _sim_config, summarize_episode

    if launch:
        port = launch_plants(port, 1, stop_existing=False)[0]
    cfg = get_config(start_docker=False)
    rows_out = []
    for shot, start, seeds, end, stop in OPEN_LOOP:
        if shot_filter is not None and int(shot) != int(shot_filter):
            continue
        steps = int(end) - int(start)
        for seed in seeds:
            spec = {
                "shot": int(shot), "start_ms": int(start), "target_mode": "table",
                "apply_noise": True, "cutoff_ms": float(end),
            }
            sim_cfg = _sim_config(cfg, spec, int(seed), steps, port)
            engine = make_engine(cfg, port, int(shot))
            sim_cfg["engine"] = engine
            simulator = DinaSimulator(name=f"openloop_{shot}", config=sim_cfg)
            try:
                trace = _roll_episode(simulator, "bias", steps)
            finally:
                if hasattr(engine, "close"):
                    engine.close()
            summary = summarize_episode(trace, max_steps=steps, cutoff_ms=float(end))
            disrupt = summary.get("disrupt_ms")
            kind = str(summary.get("fail_kind") or "")
            rail = _cs_rail_fraction(trace)
            print(
                f"shot={shot} start={start} seed={seed} disrupt_ms={disrupt} "
                f"fail_kind={kind} plant_error={summary.get('plant_error')} "
                f"cs_rail_frac={rail:.4f}",
                flush=True)
            if summary.get("plant_error"):
                raise SystemExit("植物返回 plant_error，停下，不开训。")
            if kind != "破裂" or disrupt is None or abs(float(disrupt) - float(stop)) >= 0.5:
                raise SystemExit(
                    f"{shot} 起点 {start} ms 种子 {seed} 停在 {disrupt}（{kind}），"
                    f"初稿是 {stop} ms 破裂。停下，不开训。")
            rows_out.append((shot, start, seed))
    if not rows_out:
        raise SystemExit("没有匹配的开环条目。")
    print(f"openloop-ok {len(rows_out)}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CS 1499 V 的节点预检。不开训。")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("numbers")
    sub.add_parser("command-regression")
    sub.add_parser("preflight")
    probe_p = sub.add_parser("probe")
    probe_p.add_argument("--port", type=int, default=5591)
    probe_p.add_argument("--launch", action="store_true",
                         help="在本机 127.0.0.1 起一个 plant_server，不连远端")
    loop_p = sub.add_parser("openloop")
    loop_p.add_argument("--port", type=int, default=5591)
    loop_p.add_argument("--launch", action="store_true")
    loop_p.add_argument("--shot", type=int, default=0,
                        help="只跑这一炮。14795 用旧镜像，20561 用 IMAS。0 表示协议里的全部。")
    args = parser.parse_args(argv)
    if args.cmd == "numbers":
        numbers()
    elif args.cmd == "command-regression":
        checked = command_matches_old_box(
            np.array([-35.83, 16.67, 0.0, 4.74, -178.12, -221.99]))
        print(f"command-regression-ok {checked}", flush=True)
    elif args.cmd == "preflight":
        preflight()
    elif args.cmd == "probe":
        probe(args.port, args.launch)
    elif args.cmd == "openloop":
        openloop(args.port, args.launch, args.shot or None)
    else:
        raise SystemExit(f"未知命令 {args.cmd}")


if __name__ == "__main__":
    main()
