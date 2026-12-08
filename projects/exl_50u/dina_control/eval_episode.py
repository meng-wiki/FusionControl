# -*- coding: utf-8 -*-
"""One noise-free 14795 episode on the evaluation plant."""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from .references import EVAL_SHOT
from .start_bias import ORIGIN_SHOT

_OFFSET_INDEX = {
    "cs": 0,
    "pf1": 1, "pf2": 1, "pf1=pf2": 1, "pf12": 1,
    "pf3": 2, "pf4": 2, "pf3=pf4": 2, "pf34": 2,
    "pf5": 3, "pf6": 3, "pf5=pf6": 3, "pf56": 3,
    "pf7": 4, "pf8": 4, "pf7=pf8": 4, "pf78": 4,
    "pf9": 5, "pf10": 5, "pf9=pf10": 5, "pf910": 5,
}


def parse_volt_offset(text: str) -> np.ndarray:
    """Parse 'CS=-150,PF7=-20' into a 6-d voltage offset."""
    offset = np.zeros(6, dtype=float)
    raw = (text or "").strip()
    if not raw:
        return offset
    for part in raw.split(","):
        piece = part.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ValueError(f"电压偏置应为 名字=伏特，得到 {piece}")
        name, value = piece.split("=", 1)
        key = name.strip().lower()
        if key not in _OFFSET_INDEX:
            raise ValueError(f"未知线圈 {name}")
        offset[_OFFSET_INDEX[key]] = float(value)
    return offset


def apply_volt_offset(action, offset_volts) -> np.ndarray:
    """Add a voltage offset on top of a normalized action, then clip to the box."""
    from .default_ray import ACTION_MAX, ACTION_MIN

    action = np.asarray(action, dtype=float).ravel()
    offset = np.asarray(offset_volts, dtype=float).ravel()
    lo = np.asarray(ACTION_MIN, dtype=float)
    hi = np.asarray(ACTION_MAX, dtype=float)
    volts = (action + 1.0) * 0.5 * (hi - lo) + lo
    volts = np.clip(volts + offset, lo, hi)
    norm = (volts - lo) / (hi - lo) * 2.0 - 1.0
    return norm.astype(np.float32)


def _ip_ka(info: dict) -> float:
    raw = info.get("Ip")
    if raw is None:
        return float("nan")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float("nan")
    if abs(value) > 5000.0:
        return value / 1000.0
    return value


def run_validation_episode(port: int, action_fn, max_steps: int = 200,
                           shot: int = EVAL_SHOT, host: str = "127.0.0.1",
                           trace_out: list | None = None,
                           reward_scale: float = 0.01,
                           volt_offset: str = "",
                           observation_dim: int | None = None,
                           obs_version: str = "v1",
                           obs_blocks=None,
                           apply_obs_delay: bool = True,
                           sim_overrides: dict | None = None,
                           run_meta: dict | None = None) -> dict:
    """Step the evaluation plant and return a finite episode return.

    action_fn(obs) -> 6-d action in [-1, 1]. Observation noise stays off.
    The episode stops on plant failure or at max_steps. The return is the
    sum of per-step scores, the same quantity Ray logs.
    sim_overrides carries the policy-facing settings of the training env
    (residual base, PF3/PF4 wiring); without them a residual policy's output
    is applied as the full voltage.
    """
    from .default_ray import ACTION_MAX, ACTION_MIN
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .obs_v2 import DEFAULT_BLOCKS, obs_dim
    from .obs_v5 import resolved_obs_version

    version = resolved_obs_version(run_meta) if run_meta is not None else str(obs_version or "v1")
    blocks = obs_blocks or DEFAULT_BLOCKS
    if observation_dim is None or run_meta is not None:
        if version == "v7":
            from .obs_v7 import OBS_V7_TOTAL
            observation_dim = OBS_V7_TOTAL
        elif version == "v6":
            from .obs_v6 import OBS_V6_TOTAL
            observation_dim = OBS_V6_TOTAL
        elif version == "v5":
            from .obs_v5 import OBS_V5_TOTAL
            observation_dim = OBS_V5_TOTAL
        elif version == "v4":
            from .obs_v4 import OBS_V4_TOTAL
            observation_dim = OBS_V4_TOTAL
        elif version == "v3":
            from .critic_obs import OBS_WITH_CRITIC_DIM
            observation_dim = OBS_WITH_CRITIC_DIM
        elif version == "v2":
            observation_dim = obs_dim(blocks)
        else:
            observation_dim = 8
    predictor = make_engine(
        {"predictor": {
            "host": host, "port": int(port), "shot": int(shot),
            "action_dim": 11, "timeout": 600.0, "auto_connect": False,
        }, "trainer": {"debugging": {"seed": 0}}},
        port=int(port), shot=int(shot),
    )
    sim_config = {
        "engine": predictor,
        "shot": int(shot),
        "fixed_shot": int(shot),
        "train_shots": [int(shot)],
        "is_evaluation": True,
        "apply_obs_noise": False,
        "apply_obs_delay": bool(apply_obs_delay),
        "obs_version": version,
        "obs_blocks": list(blocks),
        "max_steps": int(max_steps),
        "base_max_steps": int(max_steps),
        "full_max_steps": int(max_steps),
        "target_mode": "table" if int(shot) != 14079 else "fixed",
        "physics_dr": {"enabled": False},
        "ignore_curriculum_file": True,
        "action_dim": 6,
        "observation_dim": int(observation_dim),
        "reward_scale": float(reward_scale),
        "terminal_penalty": -1000.0,
        "action_operators": [{
            "name": "rescale",
            "params": {
                "min_value": list(ACTION_MIN),
                "max_value": list(ACTION_MAX),
                "forward_mode": False,
            },
        }],
    }
    sim_config.update(dict(sim_overrides or {}))
    if run_meta is not None:
        sim_config["obs_version"] = version
        integral = run_meta.get("integral") or (run_meta.get("simulator") or {}).get("integral")
        if version in ("v5", "v6", "v7") and integral:
            sim_config["integral"] = dict(integral)
        else:
            sim_config.pop("integral", None)
    simulator = DinaSimulator(name=f"DINA_eval_{shot}", config=sim_config)
    total = 0.0
    steps = 0
    finished = False
    failed = False
    offset = parse_volt_offset(volt_offset)
    use_offset = bool(np.any(offset))
    rel_rows = []
    ip_window = []
    flat_bias = []
    z_end = [float("nan")] * 4
    plant_error = 0
    bias_open_ms = float("nan")
    try:
        obs, _info = simulator.reset()
        for _ in range(int(max_steps)):
            action = np.asarray(action_fn(obs), dtype=np.float32).ravel()
            if use_offset:
                action = apply_volt_offset(action, offset)
            started = time.perf_counter()
            obs, reward, terminated, truncated, info = simulator.step(action)
            total += float(reward)
            steps += 1
            rel = info.get("rel_err") if isinstance(info, dict) else None
            if rel is not None:
                rel_rows.append([abs(float(value)) for value in list(rel)[:4]])
            time_ms = info.get("time_ms") if isinstance(info, dict) else None
            ip_ka = _ip_ka(info if isinstance(info, dict) else {})
            if (time_ms is not None and math.isfinite(ip_ka)
                    and 800.0 <= float(time_ms) <= 900.0):
                ip_window.append(ip_ka)
            phase = str(info.get("phase") or "") if isinstance(info, dict) else ""
            target = info.get("target") if isinstance(info, dict) else None
            if phase == "flat" and target is not None and not info.get("failure"):
                target = np.asarray(target, dtype=float).ravel()
                if target.size >= 4 and math.isfinite(ip_ka):
                    flat_bias.append((
                        float(target[0]) - ip_ka,
                        (float(target[1]) - float(info.get("Rmin", float("nan")))) * 1000.0,
                        (float(target[2]) - float(info.get("Rmax", float("nan")))) * 1000.0,
                        float(target[3]) - float(info.get("kappa", float("nan"))),
                    ))
            z_state = list(info.get("z_int") or []) if isinstance(info, dict) else []
            channels = list(info.get("z_channels") or []) if isinstance(info, dict) else []
            if len(z_state) >= 3:
                if channels:
                    named = {
                        str(name): float(z_state[index])
                        for index, name in enumerate(channels) if index < len(z_state)
                    }
                    z_end = [
                        named.get("ip", float("nan")),
                        named.get("rmin", float("nan")),
                        named.get("rmax", float("nan")),
                        named.get("kappa", float("nan")),
                    ]
                else:
                    z_end = [
                        float(z_state[0]), float(z_state[1]), float(z_state[2]), float("nan"),
                    ]
            if isinstance(info, dict) and "z_kappa" in info:
                try:
                    z_end[3] = float(info["z_kappa"])
                except (TypeError, ValueError):
                    pass
            if isinstance(info, dict):
                try:
                    gate = float(info.get("bias_gate"))
                except (TypeError, ValueError):
                    gate = float("nan")
                if (gate >= 0.5 and time_ms is not None and not math.isfinite(bias_open_ms)):
                    bias_open_ms = float(time_ms)
            if isinstance(info, dict) and str(info.get("failure_reason") or "") == "plant_error":
                plant_error = 1
            if trace_out is not None:
                raw_ip = info.get("Ip")
                trace_out.append({
                    "ip": float("nan") if raw_ip is None else float(raw_ip),
                    "dt": time.perf_counter() - started,
                    "time_ms": float("nan") if time_ms is None else float(time_ms),
                })
            if info.get("failure") or info.get("error"):
                failed = True
                break
            if terminated or truncated:
                finished = bool(truncated) and not info.get("failure")
                failed = bool(info.get("failure"))
                break
        else:
            finished = True
    finally:
        try:
            predictor.close()
        except Exception:
            pass
    if rel_rows:
        rel_mean = np.mean(np.asarray(rel_rows, dtype=float), axis=0)
    else:
        rel_mean = np.full(4, np.nan)
    return {
        "shot": int(shot),
        "port": int(port),
        "steps": steps,
        "return": total,
        "finished": finished,
        "failed": failed,
        "trace": list(trace_out or []),
        "rel_err_mean": [float(value) for value in rel_mean],
        "ip_800_900": float(np.mean(ip_window)) if ip_window else float("nan"),
        "bias_ip_flat_kA": float(np.mean([item[0] for item in flat_bias])) if flat_bias else float("nan"),
        "bias_rmin_flat_mm": float(np.mean([item[1] for item in flat_bias])) if flat_bias else float("nan"),
        "bias_rmax_flat_mm": float(np.mean([item[2] for item in flat_bias])) if flat_bias else float("nan"),
        "bias_kappa_flat": float(np.mean([item[3] for item in flat_bias])) if flat_bias else float("nan"),
        "z_ip": z_end[0],
        "z_rmin": z_end[1],
        "z_rmax": z_end[2],
        "z_kappa": z_end[3],
        "bias_gate_open_ms": bias_open_ms,
        "plant_error": int(plant_error),
        "obs_version": version,
        "origin_shot": int(ORIGIN_SHOT),
    }


def _zero_action(_obs):
    return np.zeros(6, dtype=np.float32)


def _zero_volts(_obs):
    from .default_ray import zero_volt_action
    return np.asarray(zero_volt_action(), dtype=np.float32)


def _checkpoint_action(model_path: str, observation_dim: int = 8):
    from fusion_control.controller.rl.ray_controller import RayController

    controller = RayController(name="DINA_Eval", config={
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
        raise RuntimeError(f"无法加载策略: {model_path}")

    def fn(obs):
        return np.asarray(controller.policy(obs), dtype=np.float32).ravel()

    return fn


def main():
    parser = argparse.ArgumentParser(description="Run one 14795 evaluation episode")
    parser.add_argument("--port", type=int, default=5591)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--zero-volts", action="store_true",
                        help="Hold every coil at 0 V instead of the box midpoint")
    parser.add_argument("--volt-offset", default="",
                        help="Diagnostic voltage added to the policy, e.g. CS=-150")
    args = parser.parse_args()
    if args.checkpoint:
        action_fn = _checkpoint_action(args.checkpoint)
    elif args.zero_volts:
        action_fn = _zero_volts
    else:
        action_fn = _zero_action
    result = run_validation_episode(
        args.port, action_fn, max_steps=args.max_steps, volt_offset=args.volt_offset)
    names = ("err_ip", "err_rmin", "err_rmax", "err_kappa")
    errors = " ".join(
        f"{name}={result['rel_err_mean'][index]:.4f}" for index, name in enumerate(names))
    shown = result["return"] * 100.0
    print(
        f"eval_return={shown:.6f} steps={result['steps']} "
        f"shot={result['shot']} port={result['port']} "
        f"finished={int(result['finished'])} failed={int(result['failed'])} "
        f"{errors} ip_800_900={result['ip_800_900']:.3f}"
    )


if __name__ == "__main__":
    main()
