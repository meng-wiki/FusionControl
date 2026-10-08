"""Multi-scenario validation, the sealed 14079 test, and the generalization grid."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .references import EVAL_SHOT, TEST_SHOT

VAL_SUITE = (
    {"shot": EVAL_SHOT, "target_mode": "table", "start_ms": 700, "max_steps": 200, "eval_seeds": (0,)},
    {
        "shot": EVAL_SHOT, "target_mode": "anchored_random", "ip_scale": 0.8,
        "shape_flat": (0.29, 1.30, 1.65), "start_ms": 700, "max_steps": 500,
        "eval_seeds": (0, 1),
    },
    {
        "shot": EVAL_SHOT, "target_mode": "anchored_random", "ip_scale": 0.9,
        "shape_flat": (0.31, 1.25, 1.80), "start_ms": 680, "max_steps": 500,
        "eval_seeds": (0, 1),
    },
    {
        "shot": EVAL_SHOT, "target_mode": "own_experiment", "start_ms": 700,
        "max_steps": 500, "eval_seeds": (0,),
    },
)

GRID_SCALES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
_VOLT_KEYS = ("V_CS", "V_PF12", "V_PF34", "V_PF56", "V_PF78", "V_PF910")


def _finite(value, default=float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return number


def summarize_episode(rows, max_steps: int = 0) -> dict:
    """Episode metrics in physical units. Ip is kA, radii are converted to mm."""
    rows = list(rows or [])
    steps = len(rows)
    limit = int(max_steps or steps or 1)
    if not rows:
        return {
            "steps": 0, "max_steps": limit, "survived": 0, "disrupt_ms": None,
            "mae_ip_rel": float("nan"), "mae_ip_kA": float("nan"),
            "rmse_ip_kA": float("nan"), "mae_rmin_mm": float("nan"),
            "mae_rmax_mm": float("nan"), "mae_kappa": float("nan"),
            "mae_ip_rel_ramp": float("nan"), "mae_ip_rel_flat": float("nan"),
            "mean_step_score": float("nan"), "sat_frac": float("nan"),
            "volt_tv": float("nan"), "obs_delay_steps": 0,
        }
    ip = np.array([_finite(row.get("Ip")) for row in rows])
    ip_ref = np.array([_finite(row.get("Ip_ref")) for row in rows])
    rmin = np.array([_finite(row.get("Rmin")) for row in rows])
    rmin_ref = np.array([_finite(row.get("Rmin_ref")) for row in rows])
    rmax = np.array([_finite(row.get("Rmax")) for row in rows])
    rmax_ref = np.array([_finite(row.get("Rmax_ref")) for row in rows])
    kappa = np.array([_finite(row.get("kappa")) for row in rows])
    kappa_ref = np.array([_finite(row.get("kappa_ref")) for row in rows])
    reward = np.array([_finite(row.get("reward"), 0.0) for row in rows])
    rel = np.abs(ip - ip_ref) / np.maximum(np.abs(ip_ref), 1e-6)
    ip_err = ip - ip_ref
    failed = any(bool(row.get("failure")) for row in rows)
    survived = int(steps >= limit and not failed)
    disrupt = next((row.get("time_ms") for row in rows if row.get("failure")), None)
    peak = np.nanmax(ip_ref) if ip_ref.size else 0.0
    reached = np.where(np.isfinite(ip_ref) & (ip_ref >= 0.98 * peak))[0] if peak else []
    split = int(reached[0]) if len(reached) else steps
    ramp = rel[:split] if split else rel[:0]
    flat = rel[split:] if split < steps else rel[:0]

    volts = []
    for key in _VOLT_KEYS:
        if key in rows[0]:
            volts.append([_finite(row.get(key), 0.0) for row in rows])
    if volts:
        from .default_ray import ACTION_MAX, ACTION_MIN

        voltage = np.asarray(volts, dtype=float).T
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        width = min(voltage.shape[1], lo.size)
        near = (
            np.abs(voltage[:, :width] - lo[:width]) < 1.0
        ) | (
            np.abs(voltage[:, :width] - hi[:width]) < 1.0
        )
        sat = float(np.mean(np.any(near, axis=1)))
        tv = float(np.sum(np.abs(np.diff(voltage, axis=0)))) if voltage.shape[0] > 1 else 0.0
    else:
        sat = float("nan")
        tv = float("nan")
    return {
        "steps": steps,
        "max_steps": limit,
        "survived": survived,
        "disrupt_ms": None if disrupt is None else float(disrupt),
        "mae_ip_rel": float(np.nanmean(rel)),
        "mae_ip_kA": float(np.nanmean(np.abs(ip_err))),
        "rmse_ip_kA": float(np.sqrt(np.nanmean(ip_err ** 2))),
        "mae_rmin_mm": float(np.nanmean(np.abs(rmin - rmin_ref)) * 1000.0),
        "mae_rmax_mm": float(np.nanmean(np.abs(rmax - rmax_ref)) * 1000.0),
        "mae_kappa": float(np.nanmean(np.abs(kappa - kappa_ref))),
        "mae_ip_rel_ramp": float(np.nanmean(ramp)) if ramp.size else float("nan"),
        "mae_ip_rel_flat": float(np.nanmean(flat)) if flat.size else float("nan"),
        "mean_step_score": float(np.nanmean(reward) * 100.0),
        "sat_frac": float(sat),
        "volt_tv": tv,
        "obs_delay_steps": int(rows[0].get("obs_delay_steps", 0) or 0),
        "shot": int(rows[0].get("shot", 0) or 0),
        "time_end_ms": float(rows[-1].get("time_ms", 0.0) or 0.0),
    }


def _suite_for(split: str, val_shot: int = EVAL_SHOT):
    if split == "val":
        rows = []
        for spec in VAL_SUITE:
            item = dict(spec)
            item["shot"] = int(val_shot)
            rows.append(item)
        return rows
    if split == "test":
        specs = []
        for seed in range(5):
            specs.append({
                "shot": TEST_SHOT, "target_mode": "fixed", "start_ms": 700,
                "max_steps": 500, "eval_seeds": (seed,), "apply_noise": True,
            })
        specs.append({
            "shot": TEST_SHOT, "target_mode": "fixed", "start_ms": 700,
            "max_steps": 500, "eval_seeds": (0,), "apply_noise": False,
        })
        return specs
    if split == "grid":
        specs = []
        for scale in GRID_SCALES:
            specs.append({
                "shot": EVAL_SHOT, "target_mode": "anchored_random",
                "ip_scale": float(scale), "shape_flat": (0.31, 1.25, 1.9),
                "start_ms": 700, "max_steps": 500, "eval_seeds": (0, 1),
            })
        return specs
    raise ValueError(f"未知 split: {split}")


def _override_for(spec: dict) -> dict | None:
    mode = spec.get("target_mode", "table")
    if mode in ("table", "fixed"):
        return {"mode": mode}
    if mode == "own_experiment":
        return {"mode": "own_experiment"}
    scale = float(spec.get("ip_scale", 1.0))
    return {
        "mode": "anchored_random",
        "anchor": None,
        "ip_flat_kA": 500.0 * scale,
        "shape_flat": tuple(spec.get("shape_flat", (0.31, 1.25, 1.9))),
        "ip_ramp_ms": float(spec.get("ip_ramp_ms", 100.0)),
        "shape_ramp_ms": float(spec.get("shape_ramp_ms", 50.0)),
    }


def _sim_config(cfg, spec: dict, seed: int, max_steps: int, port: int | None):
    base = cfg.simulator.to_dict() if hasattr(cfg.simulator, "to_dict") else dict(cfg.simulator)
    shot = int(spec["shot"])
    base.update({
        "shot": shot,
        "fixed_shot": shot,
        "train_shots": [shot],
        "is_evaluation": True,
        "apply_obs_noise": bool(spec.get("apply_noise", False)),
        "apply_obs_delay": True,
        "target_mode": spec.get("target_mode", "table"),
        "target_override": _override_for(spec),
        "start_ms_override": int(spec.get("start_ms", 700)),
        "max_steps": int(max_steps),
        "base_max_steps": int(max_steps),
        "full_max_steps": int(max_steps),
        "physics_dr": {"enabled": False},
        "seed": int(seed),
        "ignore_curriculum_file": True,
        "curriculum_level": 0.0,
    })
    return base


def _roll_episode(simulator, action_fn, max_steps: int) -> list[dict]:
    from .default_ray import zero_volt_action

    obs, _info = simulator.reset(seed=int(simulator.config.get("seed", 0)))
    rows = []
    for _ in range(int(max_steps)):
        if action_fn is None:
            action = np.asarray(zero_volt_action(), dtype=np.float32)
        else:
            action = np.asarray(action_fn(obs), dtype=np.float32).ravel()
        obs, reward, terminated, truncated, info = simulator.step(action)
        meas = simulator.physical_measurement(info if isinstance(info, dict) else {})
        target = np.asarray(info.get("target", np.zeros(4)), dtype=float)
        err = meas - target
        params = info.get("target_params") or {}
        volts = np.asarray(getattr(simulator, "_last_command", np.zeros(6)), dtype=float).ravel()
        pair_index = tuple(range(min(6, volts.size)))
        row = {
            "time_ms": float(info.get("time_ms", 0.0) or 0.0),
            "shot": int(info.get("shot", 0) or 0),
            "reward": float(reward),
            "failure": bool(info.get("failure") or info.get("error")),
            "Ip": float(meas[0]),
            "Rmin": float(meas[1]),
            "Rmax": float(meas[2]),
            "kappa": float(meas[3]),
            "Ip_ref": float(target[0]) if target.size else float("nan"),
            "Rmin_ref": float(target[1]) if target.size > 1 else float("nan"),
            "Rmax_ref": float(target[2]) if target.size > 2 else float("nan"),
            "kappa_ref": float(target[3]) if target.size > 3 else float("nan"),
            "Ip_err": float(err[0]),
            "obs_delay_steps": int(info.get("obs_delay_steps", 0) or 0),
            "target_mode": params.get("mode", ""),
            "ip_scale": params.get("ip_scale"),
            "start_ms": int(info.get("start_ms", spec_start(info)) or 0),
        }
        for key, index in zip(_VOLT_KEYS, pair_index):
            row[key] = float(volts[index]) if volts.size > index else float("nan")
        coils = np.asarray(info.get("I_PF", np.zeros(12)), dtype=float).ravel()
        for index in range(11):
            row[f"I_PF{index}"] = float(coils[index]) if coils.size > index else float("nan")
        rows.append(row)
        if terminated or truncated or row["failure"]:
            break
    return rows


def spec_start(info) -> int:
    try:
        return int((info.get("target_params") or {}).get("start_ms", 700))
    except (TypeError, ValueError):
        return 700


def _action_fn(checkpoint, observation_dim: int):
    if not checkpoint:
        return None
    if str(checkpoint) == "teacher":
        # Residual-teacher env with a zero residual executes the v1 teacher.
        return lambda _obs: np.zeros(6, dtype=np.float32)
    from fusion_control.controller.rl.ray_controller import RayController

    path = Path(checkpoint)
    policy = path / "policies" / "default_policy"
    model_path = str(policy if policy.is_dir() else path)
    controller = RayController(name="DINA_Suite", config={
        "model_path": model_path,
        "observation_dim": int(observation_dim),
        "action_dim": 6,
        "action_low": -1.0,
        "action_high": 1.0,
        "algorithm": "PPO",
        "device": "cpu",
        "deterministic": True,
    })
    if not controller.is_initialized:
        raise RuntimeError(f"策略没有加载成功: {model_path}")

    def fn(obs):
        return np.asarray(controller.policy(obs), dtype=np.float32).ravel()

    return fn


def run_suite(cfg, checkpoint=None, split: str = "val", max_steps: int | None = None,
              eval_seeds=None, limit: int | None = None, port: int | None = None,
              plant_mode: str | None = None, ports=None) -> list[dict]:
    """Run the requested split. One row per episode, suitable for episodes.csv."""
    import os

    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    if plant_mode:
        os.environ["DINA_PLANT_MODE"] = plant_mode
    val_shot = int(getattr(cfg, "eval_shot", EVAL_SHOT))
    specs = _suite_for(split, val_shot=val_shot)
    episodes = []
    for spec in specs:
        seeds = list(spec.get("eval_seeds", (0,)))
        if eval_seeds is not None:
            seeds = list(eval_seeds)
        for seed in seeds:
            episodes.append((spec, int(seed)))
    if limit is not None:
        episodes = episodes[:int(limit)]
    obs_dim = int(getattr(cfg, "observation_dim", 8))
    action_fn = _action_fn(checkpoint, obs_dim)
    host_port = port
    if host_port is None:
        host_port = getattr(cfg, "socket_eval_port", None)
    def one(item):
        (spec, seed), use_port = item
        steps = int(max_steps or spec.get("max_steps", 200))
        sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
        sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]))
        simulator = DinaSimulator(name=f"DINA_{split}_{spec['shot']}", config=sim_cfg)
        try:
            trace = _roll_episode(simulator, action_fn, steps)
        finally:
            engine = sim_cfg.get("engine")
            if hasattr(engine, "close"):
                try:
                    engine.close()
                except Exception:
                    pass
        summary = summarize_episode(trace, max_steps=steps)
        summary.update({
            "split": split,
            "shot": int(spec["shot"]),
            "target_mode": spec.get("target_mode", ""),
            "ip_scale": spec.get("ip_scale"),
            "start_ms": int(spec.get("start_ms", summary.get("start_ms", 700)) or 700),
            "eval_seed": int(seed),
            "max_steps": steps,
            "obs_delay_steps": int(summary.get("obs_delay_steps", 0) or 0),
        })
        return summary

    port_list = list(ports or []) or [host_port]
    items = [(ep, port_list[i % len(port_list)]) for i, ep in enumerate(episodes)]
    if len(port_list) <= 1:
        return [one(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    for start in range(0, len(items), len(port_list)):
        with ThreadPoolExecutor(max_workers=len(port_list)) as pool:
            rows.extend(pool.map(one, items[start:start + len(port_list)]))
    return rows


def write_episodes(path: Path, rows: list[dict]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method", "train_seed", "ckpt", "split", "shot", "target_mode", "ip_scale",
        "start_ms", "eval_seed", "max_steps", "steps", "survived", "disrupt_ms",
        "mae_ip_rel", "mae_ip_kA", "rmse_ip_kA", "mae_rmin_mm", "mae_rmax_mm",
        "mae_kappa", "mae_ip_rel_ramp", "mae_ip_rel_flat", "mean_step_score",
        "sat_frac", "volt_tv", "obs_delay_steps",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main():
    import argparse
    import os

    from .profiles import build_config

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on val/test/grid")
    parser.add_argument("--split", default="val")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--profile", default="full")
    parser.add_argument("--eval-seeds", default="0")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    parser.add_argument("--plant-mode", default="")
    parser.add_argument("--run-dir", default="",
                        help="从该训练目录的 run_meta.json 读取观测、PF3/PF4 与残差设置")
    parser.add_argument("--teacher", action="store_true",
                        help="评估 v1 教师本身（教师残差 + 零残差动作）")
    parser.add_argument("--pf34", default=None, choices=["on", "off"])
    parser.add_argument("--ports", default="", help="并行评估用的 plant 端口，例如 5560-5569")
    args = parser.parse_args()
    if args.plant_mode:
        os.environ["DINA_PLANT_MODE"] = args.plant_mode
    cfg = build_config(profile=args.profile, start_plants=args.plant_mode == "native",
                       record=False, pf34=args.pf34)
    if args.run_dir:
        from .profiles import apply_run_meta
        apply_run_meta(cfg, args.run_dir)
    if args.teacher:
        from .default_ray import teacher_path
        residual = dict(cfg.simulator.residual or {})
        residual.update({"enabled": True, "base": "teacher",
                         "teacher_path": residual.get("teacher_path") or teacher_path()})
        cfg.simulator.residual = residual
        args.checkpoint = "teacher"
    seeds = _parse_seeds(args.eval_seeds)
    rows = run_suite(
        cfg, args.checkpoint or None, split=args.split,
        max_steps=args.max_steps or None,
        eval_seeds=seeds,
        limit=args.limit or None,
        plant_mode=args.plant_mode or None,
        ports=_parse_seeds(args.ports) if args.ports else None,
    )
    out = Path(args.out or "episodes.csv")
    write_episodes(out, rows)
    print(json.dumps({"rows": len(rows), "out": str(out)}, ensure_ascii=False))


def _parse_seeds(text: str) -> list[int]:
    raw = str(text).strip()
    if "-" in raw and "," not in raw:
        lo, hi = raw.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in raw.split(",") if part.strip()]


if __name__ == "__main__":
    main()
