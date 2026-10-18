"""Validation suite, the sealed 14079 test and the in-distribution grid (plan 5).

Every episode runs to CUTOFF_MS and is summarized separately for the ramp
(< 800 ms) and the flat top (800-1200 ms).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .references import CUTOFF_MS, EVAL_SHOT, T_FLAT_MS, TEST_SHOT, TWO_PHASE_MODE, phase_of

STARTS_MS = (660, 680, 700, 720, 740)
GRID_FLATS_KA = (350.0, 400.0, 450.0, 500.0, 550.0)
# Three shapes inside SHAPE_RANGES (plan 5.1 item 4): (Rmin, Rmax, kappa).
GRID_SHAPES = ((0.28, 1.22, 1.55), (0.30, 1.27, 1.70), (0.31, 1.31, 1.85))
NOISY_SEEDS = (1, 2)
TRANSITION_WINDOW_MS = (780.0, 840.0)


def steps_to_cutoff(start_ms: float) -> int:
    """Evaluation episodes always run to CUTOFF_MS (460-540 steps for 660-740 ms)."""
    return int(round(CUTOFF_MS - float(start_ms)))


def _two_phase_spec(shot: int, flat: float, shape, start: int, seeds=(0,), noise=False) -> dict:
    return {
        "shot": int(shot), "target_mode": TWO_PHASE_MODE, "ip_flat_kA": float(flat),
        "shape_flat": tuple(shape), "start_ms": int(start),
        "max_steps": steps_to_cutoff(start), "eval_seeds": tuple(seeds),
        "apply_noise": bool(noise), "in_dist": True,
    }


def _table_specs(shot: int, target_mode: str, start: int = 700) -> list[dict]:
    """One noise-free episode plus noisy repeats with different seeds (plan 5.1 item 5)."""
    base = {"shot": int(shot), "target_mode": target_mode, "start_ms": int(start),
            "max_steps": steps_to_cutoff(start), "in_dist": True}
    return [dict(base, eval_seeds=(0,), apply_noise=False),
            dict(base, eval_seeds=NOISY_SEEDS, apply_noise=True)]


VAL_SUITE = tuple(
    _table_specs(EVAL_SHOT, "table")
    + [
        _two_phase_spec(EVAL_SHOT, 450.0, GRID_SHAPES[1], 680),
        _two_phase_spec(EVAL_SHOT, 400.0, GRID_SHAPES[0], 720),
        _two_phase_spec(EVAL_SHOT, 500.0, GRID_SHAPES[2], 700),
        {"shot": EVAL_SHOT, "target_mode": "own_experiment", "start_ms": 700,
         "max_steps": steps_to_cutoff(700), "eval_seeds": (0,), "in_dist": True},
        # 14795 device, shape taken from the 14079 table. Ip stays the 500 kA table.
        {"shot": EVAL_SHOT, "target_mode": "table_14079_shape", "start_ms": 700,
         "max_steps": steps_to_cutoff(700), "eval_seeds": (0,), "apply_noise": False,
         "in_dist": True},
    ]
)

# Kept for callers that still import it; the grid is in absolute kA now.
GRID_SCALES = tuple(flat / 500.0 for flat in GRID_FLATS_KA)
_VOLT_KEYS = ("V_CS", "V_PF12", "V_PF34", "V_PF56", "V_PF78", "V_PF910")
_SHAPE_KEYS = (("rmin", "Rmin", 1000.0, "mm"), ("rmax", "Rmax", 1000.0, "mm"),
               ("kappa", "kappa", 1.0, ""))


def _finite(value, default=float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return number


def _mean(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _phase_metrics(prefix: str, mask, ip, ip_ref, shape, shape_ref) -> dict:
    out = {}
    rel = np.abs(ip - ip_ref) / np.maximum(np.abs(ip_ref), 1e-6)
    out[f"mae_ip_rel_{prefix}"] = _mean(rel[mask])
    out[f"mae_ip_kA_{prefix}"] = _mean(np.abs(ip - ip_ref)[mask])
    for (name, _key, factor, unit), meas, ref in zip(_SHAPE_KEYS, shape, shape_ref):
        suffix = f"_{unit}" if unit else ""
        out[f"mae_{name}{suffix}_{prefix}"] = _mean((np.abs(meas - ref) * factor)[mask])
    out[f"steps_{prefix}"] = int(np.sum(mask))
    return out


def _volt_du_rms(rows) -> float:
    """RMS of normalized per-step voltage change. Smaller is smoother."""
    from .obs_v3 import VOLT_HALF_RANGE_V
    if len(rows) < 2:
        return float("nan")
    volts = []
    for row in rows:
        if "V_CS" not in row:
            return float("nan")
        volts.append([_finite(row.get(key), 0.0) for key in _VOLT_KEYS])
    voltage = np.asarray(volts, dtype=float)
    width = min(voltage.shape[1], VOLT_HALF_RANGE_V.size)
    delta = np.diff(voltage[:, :width], axis=0) / VOLT_HALF_RANGE_V[:width]
    return float(np.sqrt(np.mean(delta ** 2)))


def _info_channel(info, key: str, index: int) -> float:
    values = list(info.get(key) or [])
    if len(values) <= index:
        return float("nan")
    try:
        return float(values[index])
    except (TypeError, ValueError):
        return float("nan")


def _info_flag(info, key: str, index: int) -> bool:
    values = list(info.get(key) or [])
    if len(values) <= index:
        return False
    return bool(values[index])


def _trace_extras(rows, failed: bool = False, over_limit: bool = False,
                  disrupt: float | None = None) -> dict:
    """Wall contact, integral state, death segment, and kappa overshoot."""
    from .references import T_FLAT_MS
    from .wall import WALL_LEAVE_WINDOW_MS

    nan = float("nan")
    rows = list(rows or [])
    if not rows:
        return {
            "flat_wall_frac": nan, "kappa_overshoot": nan, "wall_leave_ms": None,
            "disrupt_within_30ms": 0, "death_segment": "",
            "int_ip_sat_flat": nan, "int_pause_flat": nan, "int_ip_mean_flat": nan,
        }
    time_ms = np.array([_finite(row.get("time_ms"), nan) for row in rows])
    failure = np.array([bool(row.get("failure")) for row in rows])
    alive = ~failure
    if failure.any():
        alive[int(np.argmax(failure)):] = False
    flat = alive & np.isfinite(time_ms) & (time_ms >= T_FLAT_MS)
    contact = np.array([bool(row.get("wall_contact")) for row in rows])
    on = np.array([bool(row.get("on_wall")) for row in rows])
    kappa = np.array([_finite(row.get("kappa")) for row in rows])
    kappa_ref = np.array([_finite(row.get("kappa_ref")) for row in rows])
    overshoot = nan
    if alive.any():
        delta = kappa - kappa_ref
        chosen = delta[alive & np.isfinite(delta)]
        if chosen.size:
            overshoot = float(np.max(chosen))
    leave = None
    seen = False
    for mask_on, stamp in zip(on, time_ms):
        if mask_on:
            seen = True
            continue
        if seen and leave is None and np.isfinite(stamp):
            leave = float(stamp)
            break
    within = 0
    if failed and leave is not None and disrupt is not None:
        dt = float(disrupt) - float(leave)
        within = int(0.0 <= dt <= WALL_LEAVE_WINDOW_MS)
    if over_limit:
        segment = "overlimit"
    elif not failed:
        segment = "survived"
    elif disrupt is None:
        segment = ""
    elif float(disrupt) < T_FLAT_MS:
        segment = "ramp"
    elif float(disrupt) < 1000.0:
        segment = "flat_800_1000"
    else:
        segment = "flat_1000_1200"
    sat = pause = mean_int = nan
    if flat.any():
        sat_flags = np.array([bool(row.get("int_at_clip_0")) for row in rows])
        pause_flags = np.array([bool(row.get("int_paused_0")) for row in rows])
        integrals = np.array([_finite(row.get("e_int_0")) for row in rows])
        sat = float(np.mean(sat_flags[flat]))
        pause = float(np.mean(pause_flags[flat]))
        chosen_int = np.abs(integrals[flat & np.isfinite(integrals)])
        mean_int = float(chosen_int.mean()) if chosen_int.size else nan
    return {
        "flat_wall_frac": float(np.mean(contact[flat])) if flat.any() else nan,
        "kappa_overshoot": overshoot,
        "wall_leave_ms": leave,
        "disrupt_within_30ms": within,
        "death_segment": segment,
        "int_ip_sat_flat": sat,
        "int_pause_flat": pause,
        "int_ip_mean_flat": mean_int,
    }


def flat_ip_block_fraction(rows) -> float:
    """Share of flat-top steps whose Ip integral is at the clip or paused."""
    from .references import T_FLAT_MS

    flat = []
    for row in rows or []:
        if row.get("failure"):
            continue
        phase = row.get("phase")
        time_ms = row.get("time_ms")
        try:
            stamp = float(time_ms)
        except (TypeError, ValueError):
            stamp = float("nan")
        on_flat = phase == "flat" or (phase in (None, "") and math.isfinite(stamp) and stamp >= T_FLAT_MS)
        if on_flat:
            flat.append(row)
    if not flat:
        return 0.0
    blocked = 0
    for row in flat:
        if bool(row.get("int_at_clip_0")) or bool(row.get("int_paused_0")):
            blocked += 1
    return blocked / len(flat)


def should_widen_integral(fraction: float, limit: float = 0.10) -> bool:
    """Raise the integral clip to ±5 only when blocked flat steps exceed 10%."""
    try:
        number = float(fraction)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > float(limit)


def summarize_episode(rows, max_steps: int = 0, cutoff_ms: float = CUTOFF_MS) -> dict:
    """Episode metrics in physical units, split into ramp (< 800 ms) and flat (800-1200 ms).

    Errors count only the steps before a disruption. Ip is kA, radii are mm.
    """
    rows = list(rows or [])
    steps = len(rows)
    limit = int(max_steps or steps or 1)
    nan = float("nan")
    if not rows:
        empty = {
            "steps": 0, "max_steps": limit, "survived": 0, "disrupt_ms": None,
            "disrupt_phase": "", "survive_ramp": nan, "survive_full": 0,
            "mae_ip_rel": nan, "mae_ip_kA": nan, "rmse_ip_kA": nan, "mae_rmin_mm": nan,
            "mae_rmax_mm": nan, "mae_kappa": nan, "mean_step_score": nan, "sat_frac": nan,
            "volt_tv": nan, "obs_delay_steps": 0, "ip_800_900": nan,
            "max_ip_rel_780_840": nan, "cs_v_mean_ramp": nan,
        }
        for prefix in ("ramp", "flat"):
            empty.update(_phase_metrics(prefix, np.zeros(0, dtype=bool), *(np.zeros(0),) * 2,
                                        (np.zeros(0),) * 3, (np.zeros(0),) * 3))
        return empty
    time_ms = np.array([_finite(row.get("time_ms"), 0.0) for row in rows])
    failure = np.array([bool(row.get("failure")) for row in rows])
    ip = np.array([_finite(row.get("Ip")) for row in rows])
    ip_ref = np.array([_finite(row.get("Ip_ref")) for row in rows])
    shape = tuple(np.array([_finite(row.get(key)) for row in rows]) for _n, key, _f, _u in _SHAPE_KEYS)
    shape_ref = tuple(np.array([_finite(row.get(f"{key}_ref")) for row in rows])
                      for _n, key, _f, _u in _SHAPE_KEYS)
    reward = np.array([_finite(row.get("reward"), 0.0) for row in rows])
    alive = ~failure
    if failure.any():
        alive[int(np.argmax(failure)):] = False
    ramp = alive & (time_ms < T_FLAT_MS)
    flat = alive & (time_ms >= T_FLAT_MS) & (time_ms <= cutoff_ms + 1e-6)
    rel = np.abs(ip - ip_ref) / np.maximum(np.abs(ip_ref), 1e-6)
    ip_err = ip - ip_ref
    over_limit = any(bool(row.get("current_overlimit")) for row in rows)
    failed = bool(failure.any())
    disrupt = float(time_ms[int(np.argmax(failure))]) if failed else None
    end_ms = float(time_ms[-1])
    reached_cutoff = end_ms >= cutoff_ms - 1e-6
    survive_full = int(not failed and not over_limit and (reached_cutoff or steps >= limit))
    start_ms = _finite(rows[0].get("start_ms"), end_ms - steps)
    if start_ms >= T_FLAT_MS:
        survive_ramp = nan
    else:
        survive_ramp = float(not failed or (disrupt is not None and disrupt >= T_FLAT_MS))
        if not failed and end_ms < T_FLAT_MS:
            survive_ramp = nan
    window = alive & (time_ms >= TRANSITION_WINDOW_MS[0]) & (time_ms <= TRANSITION_WINDOW_MS[1])
    plateau = alive & (time_ms >= 800.0) & (time_ms <= 900.0)
    volts = []
    for key in _VOLT_KEYS:
        if key in rows[0]:
            volts.append([_finite(row.get(key), 0.0) for row in rows])
    cs_ramp = nan
    if volts:
        from .default_ray import ACTION_MAX, ACTION_MIN

        voltage = np.asarray(volts, dtype=float).T
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        width = min(voltage.shape[1], lo.size)
        near = (np.abs(voltage[:, :width] - lo[:width]) < 1.0) | (
            np.abs(voltage[:, :width] - hi[:width]) < 1.0)
        sat = float(np.mean(np.any(near, axis=1)))
        tv = float(np.sum(np.abs(np.diff(voltage, axis=0)))) if voltage.shape[0] > 1 else 0.0
        cs_ramp = _mean(voltage[ramp, 0]) if ramp.any() else nan
    else:
        sat = nan
        tv = nan
    out = {
        "steps": steps,
        "max_steps": limit,
        "survived": survive_full,
        "survive_full": survive_full,
        "survive_ramp": survive_ramp,
        "disrupt_ms": disrupt,
        "disrupt_phase": "" if disrupt is None else phase_of(disrupt),
        "mae_ip_rel": _mean(rel[alive]),
        "mae_ip_kA": _mean(np.abs(ip_err)[alive]),
        "rmse_ip_kA": float(np.sqrt(_mean(ip_err[alive] ** 2))) if alive.any() else nan,
        "mae_rmin_mm": _mean((np.abs(shape[0] - shape_ref[0]) * 1000.0)[alive]),
        "mae_rmax_mm": _mean((np.abs(shape[1] - shape_ref[1]) * 1000.0)[alive]),
        "mae_kappa": _mean(np.abs(shape[2] - shape_ref[2])[alive]),
        "ip_800_900": _mean(ip[plateau]),
        "max_ip_rel_780_840": float(np.nanmax(rel[window])) if window.any() else nan,
        "max_ip_kA_780_840": float(np.nanmax(np.abs(ip_err[window]))) if window.any() else nan,
        "cs_v_mean_ramp": cs_ramp,
        "mean_step_score": float(np.nanmean(reward) * 100.0),
        "sat_frac": float(sat),
        "volt_tv": tv,
        "obs_delay_steps": int(rows[0].get("obs_delay_steps", 0) or 0),
        "current_overlimit": int(over_limit),
        "volt_du_rms": _volt_du_rms(rows),
        **_trace_extras(rows, failed=failed, over_limit=over_limit, disrupt=disrupt),
        "shot": int(rows[0].get("shot", 0) or 0),
        "time_end_ms": end_ms,
        "catch_up": bool(rows[0].get("catch_up", False)),
    }
    out.update(_phase_metrics("ramp", ramp, ip, ip_ref, shape, shape_ref))
    out.update(_phase_metrics("flat", flat, ip, ip_ref, shape, shape_ref))
    return out


def _suite_for(split: str, val_shot: int = EVAL_SHOT):
    if split == "val":
        rows = []
        for spec in VAL_SUITE:
            item = dict(spec)
            item["shot"] = int(val_shot)
            rows.append(item)
        return rows
    if split == "test":
        # 14079, 400 kA table (plan 5.2), 700 -> 1200 ms, 500 steps.
        return _table_specs(TEST_SHOT, "fixed", 700)
    if split == "table14795":
        return _table_specs(EVAL_SHOT, "table", 700)
    if split == "table14795_clean":
        # 14795 table, 700 -> 1200 ms, one episode, no noise. Physics
        # randomization is already off in _sim_config.
        return [_table_specs(EVAL_SHOT, "table", 700)[0]]
    if split == "grid":
        return _grid_specs(val_shot)
    if split == "roll4":
        return list(_roll4_specs(val_shot))
    if split == "semi15":
        return list(_semi15_specs(val_shot))
    if split == "grid_rest":
        return _grid_rest_specs(val_shot)
    raise ValueError(f"未知 split: {split}")


def _grid_specs(shot: int) -> list[dict]:
    specs = []
    for flat in GRID_FLATS_KA:
        for shape in GRID_SHAPES:
            for start in STARTS_MS:
                specs.append(_two_phase_spec(shot, flat, shape, start))
    return specs


def _roll4_specs(shot: int) -> tuple:
    """Four episodes scored while training is still running."""
    clean = dict(_table_specs(shot, "table", 700)[0])
    noisy = dict(clean)
    noisy["apply_noise"] = True
    noisy["eval_seeds"] = (1,)
    return (
        clean,
        noisy,
        _two_phase_spec(shot, 500.0, (0.28, 1.22, 1.55), 680),
        _two_phase_spec(shot, 400.0, (0.30, 1.27, 1.70), 700),
    )


def _semi15_specs(shot: int) -> list[dict]:
    """5 starts x 3 shapes, flat current rotating through the five levels."""
    specs = []
    index = 0
    for shape in GRID_SHAPES:
        for start in STARTS_MS:
            specs.append(_two_phase_spec(shot, GRID_FLATS_KA[index % len(GRID_FLATS_KA)], shape, start))
            index += 1
    return specs


def _spec_key(spec: dict) -> tuple:
    shape = tuple(float(v) for v in spec.get("shape_flat") or ())
    return (float(spec.get("ip_flat_kA", -1)), shape, int(spec.get("start_ms", -1)))


def _grid_rest_specs(shot: int) -> list[dict]:
    held = {_spec_key(spec) for spec in _semi15_specs(shot)}
    return [spec for spec in _grid_specs(shot) if _spec_key(spec) not in held]


def _override_for(spec: dict) -> dict | None:
    mode = spec.get("target_mode", "table")
    if mode in ("table", "fixed", "table_14079_shape"):
        return {"mode": mode}
    if mode == "own_experiment":
        return {"mode": "own_experiment"}
    if mode == TWO_PHASE_MODE:
        # Linear ramp, no start offset, no flat-top set-point change (plan 5.1 item 1).
        return {
            "mode": TWO_PHASE_MODE,
            "anchor": None,
            "ip_flat_kA": float(spec.get("ip_flat_kA", 500.0)),
            "shape_flat": tuple(spec.get("shape_flat", (0.31, 1.25, 1.9))),
            "ip_profile": "linear",
            "shape_profile": "linear",
        }
    scale = float(spec.get("ip_scale", 1.0))
    return {
        "mode": "anchored_random",
        "anchor": None,
        "ip_flat_kA": 500.0 * scale,
        "shape_flat": tuple(spec.get("shape_flat", (0.31, 1.25, 1.9))),
        "ip_ramp_ms": float(spec.get("ip_ramp_ms", 100.0)),
        "shape_ramp_ms": float(spec.get("shape_ramp_ms", 50.0)),
    }


def _sim_config(cfg, spec: dict, seed: int, max_steps: int, port=None):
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
        "cutoff_ms": float(base.get("cutoff_ms") or CUTOFF_MS),
        "physics_dr": {"enabled": False},
        "seed": int(seed),
        "ignore_curriculum_file": True,
        "curriculum_level": 0.0,
        "curriculum_mode": "fixed",
    })
    return base


def _roll_episode(simulator, action_fn, max_steps: int) -> list[dict]:
    """action_fn None commands 0 V; "bias" holds the network output at 0 (bias only)."""
    obs, _info = simulator.reset(seed=int(simulator.config.get("seed", 0)))
    rows = []
    for _ in range(int(max_steps)):
        if action_fn is None:
            action = simulator.zero_volt_policy_action()
        elif action_fn == "bias":
            action = np.zeros(simulator.action_dim, dtype=np.float32)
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
            "current_overlimit": bool(info.get("current_overlimit")),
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
            "phase": info.get("phase", ""),
            "on_wall": bool(info.get("on_wall")),
            "wall_contact": bool(info.get("wall_contact")),
            "e_int_0": _info_channel(info, "e_int", 0),
            "int_paused_0": _info_flag(info, "int_paused", 0),
            "int_at_clip_0": _info_flag(info, "int_at_clip", 0),
            "catch_up": bool(params.get("catch_up", False)),
            "ip_800_target_kA": params.get("ip_800_kA"),
        }
        for key, index in zip(_VOLT_KEYS, pair_index):
            row[key] = float(volts[index]) if volts.size > index else float("nan")
        coils = np.asarray(info.get("I_PF", np.zeros(12)), dtype=float).ravel()
        for index in range(11):
            row[f"I_PF{index}"] = float(coils[index]) if coils.size > index else float("nan")
        rows.append(row)
        if terminated or truncated or row["failure"] or row["current_overlimit"]:
            break
    return rows


def spec_start(info) -> int:
    try:
        return int((info.get("target_params") or {}).get("start_ms", 700))
    except (TypeError, ValueError):
        return 700


def _action_fn(checkpoint, observation_dim: int):
    if not checkpoint or str(checkpoint) == "zero":
        return None
    if str(checkpoint) == "bias":
        return "bias"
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


def _endpoint(item):
    """Port int, (host, port) pair, or "host:port" string -> (host or None, port)."""
    if item is None:
        return None, None
    if isinstance(item, (tuple, list)):
        return str(item[0]), int(item[1])
    text = str(item)
    if ":" in text:
        host, port = text.rsplit(":", 1)
        return host, int(port)
    return None, int(text)


def run_episode(cfg, spec: dict, seed: int, endpoint, action_fn, split: str,
                max_steps: int | None = None) -> dict:
    """Roll one suite episode on one plant endpoint and return its summary row."""
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    use_host, use_port = _endpoint(endpoint)
    steps = int(max_steps or spec.get("max_steps", 200))
    sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
    sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]), host=use_host)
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
    summary = summarize_episode(trace, max_steps=steps,
                                cutoff_ms=float(sim_cfg.get("cutoff_ms") or CUTOFF_MS))
    shape = spec.get("shape_flat")
    summary.update({
        "split": split,
        "shot": int(spec["shot"]),
        "target_mode": spec.get("target_mode", ""),
        "ip_scale": spec.get("ip_scale"),
        "ip_flat_kA": spec.get("ip_flat_kA"),
        "shape_flat": "" if shape is None else "/".join(f"{v:g}" for v in shape),
        "in_dist": bool(spec.get("in_dist", False)),
        "apply_noise": bool(spec.get("apply_noise", False)),
        "label": "800 ms 后补爬" if summary.get("catch_up") else "",
        "start_ms": int(spec.get("start_ms", summary.get("start_ms", 700)) or 700),
        "eval_seed": int(seed),
        "max_steps": steps,
        "obs_delay_steps": int(summary.get("obs_delay_steps", 0) or 0),
    })
    return summary


def suite_episodes(cfg, split: str, eval_seeds=None) -> list[tuple[dict, int]]:
    """(spec, seed) pairs of a split, in the fixed order run_suite uses."""
    val_shot = int(getattr(cfg, "eval_shot", EVAL_SHOT))
    episodes = []
    for spec in _suite_for(split, val_shot=val_shot):
        seeds = list(spec.get("eval_seeds", (0,)))
        if eval_seeds is not None:
            seeds = list(eval_seeds)
        for seed in seeds:
            episodes.append((spec, int(seed)))
    return episodes


def run_suite(cfg, checkpoint=None, split: str = "val", max_steps: int | None = None,
              eval_seeds=None, limit: int | None = None, port: int | None = None,
              plant_mode: str | None = None, ports=None, action_fn=None) -> list[dict]:
    """Run the requested split. One row per episode, suitable for episodes.csv.

    ports may hold ints (local plants) or host:port endpoints on other nodes.
    """
    import os

    if plant_mode:
        os.environ["DINA_PLANT_MODE"] = plant_mode
    episodes = suite_episodes(cfg, split, eval_seeds)
    if limit is not None:
        episodes = episodes[:int(limit)]
    obs_dim = int(getattr(cfg, "observation_dim", 8))
    if action_fn is None:
        action_fn = _action_fn(checkpoint, obs_dim)
    host_port = port
    if host_port is None:
        host_port = getattr(cfg, "socket_eval_port", None)
    def one(item):
        (spec, seed), endpoint = item
        return run_episode(cfg, spec, seed, endpoint, action_fn, split, max_steps)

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


EPISODE_FIELDS = (
    "method", "train_seed", "ckpt", "split", "shot", "target_mode", "ip_scale",
    "ip_flat_kA", "shape_flat", "in_dist", "catch_up", "label", "apply_noise",
    "start_ms", "eval_seed", "max_steps", "steps", "survived", "survive_ramp",
    "survive_full", "disrupt_ms", "disrupt_phase", "time_end_ms",
    "mae_ip_rel", "mae_ip_kA", "rmse_ip_kA", "mae_rmin_mm", "mae_rmax_mm", "mae_kappa",
    "mae_ip_rel_ramp", "mae_ip_kA_ramp", "mae_rmin_mm_ramp", "mae_rmax_mm_ramp",
    "mae_kappa_ramp", "steps_ramp",
    "mae_ip_rel_flat", "mae_ip_kA_flat", "mae_rmin_mm_flat", "mae_rmax_mm_flat",
    "mae_kappa_flat", "steps_flat",
    "ip_800_900", "max_ip_rel_780_840", "max_ip_kA_780_840", "cs_v_mean_ramp",
    "mean_step_score", "sat_frac", "volt_tv", "obs_delay_steps",
    "current_overlimit", "volt_du_rms",
)


def write_episodes(path: Path, rows: list[dict]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(EPISODE_FIELDS)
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
    parser.add_argument("--split", default="val",
                        choices=["val", "grid", "grid_rest", "semi15", "roll4",
                                 "test", "table14795", "table14795_clean"])
    parser.add_argument("--checkpoint", default="",
                        help="检查点目录；zero = 全 0 V 基线，bias = 网络输出恒为 0（只施加起点偏置）")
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
    parser.add_argument("--ports", default="",
                        help="并行评估用的 plant：端口 5560-5569，或 host:port 列表 / @登记目录")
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
        ports=_parse_ports(args.ports) if args.ports else None,
    )
    out = Path(args.out or "episodes.csv")
    write_episodes(out, rows)
    print(json.dumps({"rows": len(rows), "out": str(out)}, ensure_ascii=False))


def _parse_ports(text: str) -> list:
    raw = str(text).strip()
    if ":" in raw or raw.startswith("@"):
        from .multinode import parse_endpoints
        return [tuple(item) for item in parse_endpoints(raw)]
    return _parse_seeds(raw)


def _parse_seeds(text: str) -> list[int]:
    raw = str(text).strip()
    if "-" in raw and "," not in raw:
        lo, hi = raw.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in raw.split(",") if part.strip()]


if __name__ == "__main__":
    main()
