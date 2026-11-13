"""Per-iteration diagnostics for the 20561 run.

Episode callbacks accumulate step sums. The driver writes one ``diag.csv`` row
and, on checkpoint iterations, ``checkpoint_catalog.json``. Figures refresh
every 10 iterations.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .coil_limits import COIL_NAMES
from .curriculum import STARTS
from .references import TRAIN_SHOTS, fail_segment
from .voltage_step import PENALTY_CAP

PHASES = ("ramp", "flat")
MODES = ("two_phase", "table")
CHANNELS = ("ip", "rmin", "rmax", "kappa")
INTEGRAL_CHANNELS = ("ip", "rmin", "rmax", "kappa")
INTEGRAL_CLIP = 5.0
BIAS_CHANNELS = ("ip", "rmax", "kappa")


def _ok(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _add(data: dict, key: str, value: float) -> None:
    data[key] = float(data.get(key, 0.0)) + float(value)


def note_step(episode) -> None:
    """Fold this step into episode accumulators. Safe to call next to the old metrics."""
    info = episode.last_info_for() if hasattr(episode, "last_info_for") else None
    if not isinstance(info, dict) or not hasattr(episode, "user_data"):
        return
    data = episode.user_data
    if _ok(info.get("p_dv")):
        _add(data, "diag_pdv_sum", info["p_dv"])
        _add(data, "diag_pdv_n", 1.0)
        if float(info["p_dv"]) >= float(PENALTY_CAP) - 0.001:
            _add(data, "diag_pdv_cap_n", 1.0)
    if _ok(info.get("p_coil")) and not info.get("failure"):
        _add(data, "diag_pcoil_sum", info["p_coil"])
        _add(data, "diag_pcoil_n", 1.0)
    samples = list(info.get("dv_x") or [])
    if samples:
        bucket = data.setdefault("diag_dv_samples", [[] for _ in range(6)])
        counted = False
        for index, value in enumerate(samples[:6]):
            if not _ok(value):
                continue
            bucket[index].append(float(value))
            _add(data, f"diag_dv_sum_{index}", value)
            _add(data, "diag_dv_count", 1.0)
            if float(value) > 1.0:
                _add(data, "diag_dv_gt1", 1.0)
            counted = True
        if counted:
            _add(data, "diag_dv_n", 1.0)
    if not info.get("failure"):
        if _ok(info.get("percent_reward")):
            _add(data, "diag_percent_sum", info["percent_reward"])
            _add(data, "diag_percent_n", 1.0)
        scores = [value for value in list(info.get("channel_score") or [])[:4] if _ok(value)]
        if len(scores) == 4:
            for index, value in enumerate(scores):
                _add(data, f"diag_score_sum_{index}", value)
            _add(data, "diag_score_n", 1.0)
        phase = str(info.get("phase") or "")
        params = info.get("target_params") if isinstance(info.get("target_params"), dict) else {}
        mode = str(params.get("mode") or "")
        errors = list(info.get("abs_err") or [])
        if phase in PHASES and len(errors) >= 4 and all(_ok(value) for value in errors[:4]):
            for index, value in enumerate(errors[:4]):
                _add(data, f"diag_abs_{phase}_{index}", value)
            _add(data, f"diag_abs_{phase}_n", 1.0)
            if mode in MODES:
                for index, value in enumerate(errors[:4]):
                    _add(data, f"diag_abs_{mode}_{phase}_{index}", value)
                _add(data, f"diag_abs_{mode}_{phase}_n", 1.0)
        rel = list(info.get("rel_err") or [])
        try:
            start_ms = int(float(info.get("start_ms")))
        except (TypeError, ValueError):
            start_ms = None
        try:
            time_ms = float(info.get("time_ms"))
        except (TypeError, ValueError):
            time_ms = float("nan")
        # Flat top is 800–1100 ms. A row without a clock still uses the phase label.
        if time_ms == time_ms:
            on_clock = 800.0 <= time_ms < 1100.0
        else:
            on_clock = phase == "flat"
        on_flat_top = on_clock and len(rel) >= 4 and all(_ok(value) for value in rel[:4])
        if on_flat_top and start_ms in STARTS:
            for index, value in enumerate(rel[:4]):
                _add(data, f"diag_relflat_{start_ms}_{index}", abs(float(value)))
            _add(data, f"diag_relflat_{start_ms}_n", 1.0)
        if on_flat_top and mode in MODES:
            for index, value in enumerate(rel[:4]):
                _add(data, f"diag_relflat_{mode}_{index}", abs(float(value)))
            _add(data, f"diag_relflat_{mode}_n", 1.0)
    ratios = list(info.get("ipf_ratio") or [])
    peaks = data.setdefault("diag_ipf_peak", [0.0] * 11)
    if ratios:
        _add(data, "diag_ipf_n", 1.0)
        for index, value in enumerate(ratios[:11]):
            if not _ok(value):
                continue
            peaks[index] = max(float(peaks[index]), float(value))
            if float(value) > 0.9:
                _add(data, f"diag_over_{index}", 1.0)
    z_state = list(info.get("z_int") or [])
    gate = list(info.get("int_gate") or [])
    clip = float(info["int_clip"]) if _ok(info.get("int_clip")) else INTEGRAL_CLIP
    if len(z_state) >= 3 and len(gate) >= 3 and all(_ok(value) for value in list(z_state[:3]) + list(gate[:3])):
        _add(data, "diag_int_n", 1.0)
        for index, value in enumerate(z_state[:3]):
            at_cap = abs(abs(float(value)) - clip) <= 1e-4
            _add(data, f"diag_int_abs_{index}", abs(float(value)))
            _add(data, f"diag_int_cap_{index}", 1.0 if at_cap else 0.0)
            _add(data, f"diag_int_active_{index}", 1.0 if float(gate[index]) >= 0.5 else 0.0)
        if (len(z_state) >= 4 and len(gate) >= 4
                and _ok(z_state[3]) and _ok(gate[3])):
            at_cap = abs(abs(float(z_state[3])) - clip) <= 1e-4
            _add(data, "diag_int_abs_3", abs(float(z_state[3])))
            _add(data, "diag_int_cap_3", 1.0 if at_cap else 0.0)
            _add(data, "diag_int_active_3", 1.0 if float(gate[3]) >= 0.5 else 0.0)
    if _ok(info.get("bias_pen")):
        _add(data, "diag_bias_pen_sum", info["bias_pen"])
        _add(data, "diag_bias_n", 1.0)
    means = list(info.get("bias_m") or [])
    if len(means) >= 3 and all(_ok(value) for value in means[:3]):
        _add(data, "diag_bias_m_n", 1.0)
        for index, value in enumerate(means[:3]):
            _add(data, f"diag_bias_m_abs_{index}", abs(float(value)))
    if _ok(info.get("bias_gate")):
        _add(data, "diag_bias_gate_n", 1.0)
        if float(info["bias_gate"]) >= 0.5:
            _add(data, "diag_bias_gate_on", 1.0)
            if "diag_bias_open_ms" not in data and _ok(info.get("time_ms")):
                data["diag_bias_open_ms"] = float(info["time_ms"])
    reason = str(info.get("failure_reason") or "")
    try:
        data["diag_start_ms"] = int(float(info.get("start_ms")))
    except (TypeError, ValueError):
        pass
    try:
        data["diag_shot"] = int(float(info.get("shot")))
    except (TypeError, ValueError):
        pass
    if info.get("failure") and _ok(info.get("time_ms")):
        data["diag_fail_ms"] = float(info["time_ms"])
    if info.get("failure") and reason.startswith("coil_limit"):
        data["diag_coil"] = 1.0
        data["diag_coil_name"] = reason.split(":", 1)[-1]
        data["diag_disrupt"] = 0.0
        data["diag_nonfinite"] = 0.0
        data["diag_plant_error"] = 0.0
    elif info.get("failure") and reason == "plant_error":
        # A plant exception is not a disruption. It still ends the episode.
        data["diag_plant_error"] = 1.0
        data["diag_disrupt"] = 0.0
        data["diag_coil"] = 0.0
        data["diag_nonfinite"] = 0.0
    elif info.get("failure"):
        data["diag_disrupt"] = 1.0
        data["diag_coil"] = 0.0
        data["diag_nonfinite"] = 1.0 if reason == "nonfinite" else 0.0
        data["diag_plant_error"] = 0.0
    else:
        data["diag_disrupt"] = 0.0
        data["diag_coil"] = 0.0
        data["diag_nonfinite"] = 0.0
        data["diag_plant_error"] = 0.0
    offset = list(info.get("start_offset") or [])
    if len(offset) >= 2 and _ok(offset[0]) and _ok(offset[1]):
        data["diag_off_abs_cs"] = abs(float(offset[0]))
        data["diag_off_abs_pf12"] = abs(float(offset[1]))


def commit_episode(episode) -> None:
    if not hasattr(episode, "user_data") or not hasattr(episode, "custom_metrics"):
        return
    data = episode.user_data
    metrics = episode.custom_metrics
    for key, value in list(data.items()):
        if key.startswith("diag_") and _ok(value):
            metrics[key] = float(value)
    for index, value in enumerate(list(data.get("diag_ipf_peak") or [])[:11]):
        metrics[f"diag_ipf_peak_{index}"] = float(value)
    for index, values in enumerate(list(data.get("diag_dv_samples") or [])[:6]):
        if values:
            metrics[f"diag_dv_p95_{index}"] = float(np.percentile(np.asarray(values, dtype=float), 95))
    metrics["diag_disrupt"] = float(data.get("diag_disrupt") or 0.0)
    metrics["diag_plant_error"] = float(data.get("diag_plant_error") or 0.0)
    metrics["diag_coil_term"] = float(data.get("diag_coil") or 0.0)
    name = str(data.get("diag_coil_name") or "")
    for index, coil in enumerate(COIL_NAMES):
        metrics[f"diag_coil_term_{index}"] = 1.0 if name == coil else 0.0
    length = int(getattr(episode, "length", 0) or 0)
    metrics["diag_early_disrupt"] = 1.0 if data.get("diag_disrupt") and length < 80 else 0.0
    dead = 1.0 if data.get("diag_disrupt") or data.get("diag_coil") or data.get("diag_plant_error") else 0.0
    metrics["diag_dead"] = dead
    metrics["diag_nonfinite"] = float(data.get("diag_nonfinite") or 0.0)
    metrics["diag_completed"] = 0.0 if dead else 1.0
    try:
        start = int(data.get("diag_start_ms"))
    except (TypeError, ValueError):
        start = None
    if start in STARTS:
        metrics[f"diag_dead_{start}"] = dead
        metrics[f"diag_start_n_{start}"] = 1.0
    try:
        shot = int(data.get("diag_shot"))
    except (TypeError, ValueError):
        shot = None
    if shot in TRAIN_SHOTS:
        metrics[f"diag_dead_shot_{shot}"] = dead
        metrics[f"diag_shot_n_{shot}"] = 1.0
    metrics["diag_fail_ramp"] = 0.0
    metrics["diag_fail_flat"] = 0.0
    metrics["diag_fail_down"] = 0.0
    if dead and _ok(data.get("diag_fail_ms")):
        segment = fail_segment(float(data["diag_fail_ms"]))
        if segment == "爬升":
            metrics["diag_fail_ramp"] = 1.0
        elif segment == "平顶":
            metrics["diag_fail_flat"] = 1.0
        else:
            metrics["diag_fail_down"] = 1.0
    if _ok(data.get("diag_off_abs_cs")):
        cs_abs = float(data["diag_off_abs_cs"])
        lo = cs_abs < 75.0
        metrics["diag_off_abs_cs"] = cs_abs
        metrics["diag_off_lo_dead"] = dead if lo else 0.0
        metrics["diag_off_lo_n"] = 1.0 if lo else 0.0
        metrics["diag_off_hi_dead"] = 0.0 if lo else dead
        metrics["diag_off_hi_n"] = 0.0 if lo else 1.0
    if _ok(data.get("diag_off_abs_pf12")):
        metrics["diag_off_abs_pf12"] = float(data["diag_off_abs_pf12"])
    if dead and _ok(data.get("diag_fail_ms")):
        hist = getattr(episode, "hist_data", None)
        if isinstance(hist, dict):
            hist["diag_fail_ms"] = [float(data["diag_fail_ms"])]
            if start in STARTS:
                hist[f"diag_fail_ms_{start}"] = [float(data["diag_fail_ms"])]


def _dig(result: dict, path: str):
    if path in result:
        return result[path]
    current = result
    for part in path.split("/"):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _num(value, default=float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _metric(result: dict, name: str) -> float:
    runners = result.get("env_runners") if isinstance(result.get("env_runners"), dict) else {}
    custom = runners.get("custom_metrics") if isinstance(runners, dict) else {}
    if isinstance(custom, dict):
        for key in (f"{name}_mean", name):
            if key in custom:
                return _num(custom[key])
    return float("nan")


def fail_times_from_result(result: dict, key: str = "diag_fail_ms") -> list[float]:
    """Failure times (ms) carried in this iteration's smoothed hist_stats."""
    runners = result.get("env_runners") if isinstance(result.get("env_runners"), dict) else {}
    hist = runners.get("hist_stats") if isinstance(runners, dict) else None
    if not isinstance(hist, dict):
        hist = result.get("hist_stats") if isinstance(result.get("hist_stats"), dict) else {}
    raw = hist.get(key) or []
    if isinstance(raw, (int, float)):
        raw = [raw]
    return [float(value) for value in raw if _ok(value)]


def new_fail_times(previous: list[float], current: list[float]) -> list[float]:
    """Fail times that entered the smoothing window since ``previous``.

    Ray reports the recent episode window, not only this iteration. The count
    difference is this iteration's new failures. A time that leaves and enters
    in the same step cancels; that collision is rare next to the median.
    """
    from collections import Counter

    added = Counter(float(value) for value in current) - Counter(float(value) for value in previous)
    out = []
    for value, count in sorted(added.items()):
        out.extend([float(value)] * int(count))
    return out


def fail_ms_p50(groups) -> float:
    """Median failure time, in ms, over failed episodes in ``groups``."""
    values = [float(value) for group in groups for value in group if _ok(value)]
    if not values:
        return float("nan")
    return float(np.median(np.asarray(values, dtype=float)))


def _ratio(result: dict, total: str, count: str) -> float:
    denom = _metric(result, count)
    if not math.isfinite(denom) or denom <= 0:
        return float("nan")
    return _metric(result, total) / denom


def checkpoint_name(iteration: int, frequency: int, stopped: bool) -> str | None:
    """Ray checkpoint directory name for this iteration, if one will be saved."""
    iteration = int(iteration)
    frequency = max(int(frequency), 1)
    if iteration <= 0:
        return None
    if iteration % frequency != 0 and not stopped:
        return None
    index = iteration // frequency - (1 if iteration % frequency == 0 else 0)
    if index < 0:
        return None
    return f"checkpoint_{index:06d}"


def note_checkpoint(run_dir: Path, iteration: int, env_steps: float,
                    frequency: int, stopped: bool) -> None:
    name = checkpoint_name(iteration, frequency, stopped)
    if name is None:
        return
    path = Path(run_dir) / "checkpoint_catalog.json"
    try:
        catalog = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        catalog = {}
    if not isinstance(catalog, dict):
        catalog = {}
    catalog[name] = {
        "iteration": int(iteration),
        "env_steps": None if not math.isfinite(float(env_steps)) else float(env_steps),
    }
    path.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")


def _diag_row(result: dict, iteration: int, action_std: list[float]) -> dict:
    row = {
        "iteration": int(iteration),
        "env_steps": _num(_dig(result, "num_env_steps_sampled_lifetime")),
        "curriculum_level": _num(_dig(result, "dina/curriculum_level")),
        "sample_s": _num(_dig(result, "timers/sample_time_ms")) / 1000.0,
        "learn_s": _num(_dig(result, "timers/learn_time_ms")) / 1000.0,
        "kl": _num(_dig(result, "info/learner/default_policy/learner_stats/kl")),
        "cur_kl_coeff": _num(_dig(result, "info/learner/default_policy/learner_stats/cur_kl_coeff")),
        "entropy": _num(_dig(result, "info/learner/default_policy/learner_stats/entropy")),
        "policy_loss": _num(_dig(result, "info/learner/default_policy/learner_stats/policy_loss")),
        "vf_loss": _num(_dig(result, "info/learner/default_policy/learner_stats/vf_loss")),
        "vf_explained_var": _num(_dig(result, "info/learner/default_policy/learner_stats/vf_explained_var")),
        "lr": _num(_dig(result, "info/learner/default_policy/learner_stats/cur_lr")),
        "return_mean": _num(_dig(result, "env_runners/episode_return_mean")),
        "return_min": _num(_dig(result, "env_runners/episode_return_min")),
        "return_max": _num(_dig(result, "env_runners/episode_return_max")),
        "percent_reward": _ratio(result, "diag_percent_sum", "diag_percent_n"),
        "p_coil": _ratio(result, "diag_pcoil_sum", "diag_pcoil_n"),
        "p_dv": _ratio(result, "diag_pdv_sum", "diag_pdv_n"),
        "dv_gt1_frac": _ratio(result, "diag_dv_gt1", "diag_dv_count"),
        "p_dv_cap_frac": _ratio(result, "diag_pdv_cap_n", "diag_pdv_n"),
        "disrupt_rate": _metric(result, "diag_disrupt"),
        "plant_error_rate": _metric(result, "diag_plant_error"),
        "coil_limit_rate": _metric(result, "diag_coil_term"),
        "nonfinite_rate": _metric(result, "diag_nonfinite"),
        "fail_rate": _metric(result, "diag_dead"),
        "fail_rate_ramp": _metric(result, "diag_fail_ramp"),
        "fail_rate_flat": _metric(result, "diag_fail_flat"),
        "fail_rate_down": _metric(result, "diag_fail_down"),
        "start_offset_abs_cs": _metric(result, "diag_off_abs_cs"),
        "start_offset_abs_pf12": _metric(result, "diag_off_abs_pf12"),
        "fail_rate_off_lo": _ratio(result, "diag_off_lo_dead", "diag_off_lo_n"),
        "fail_rate_off_hi": _ratio(result, "diag_off_hi_dead", "diag_off_hi_n"),
        "offset_amp": _num(_dig(result, "dina/offset_amp")),
        "terminal_penalty": _num(_dig(result, "dina/terminal_penalty")),
        "progress_p": _num(_dig(result, "dina/progress_p")),
        "lr_decay_start": _num(_dig(result, "dina/lr_decay_start")),
        "early_disrupt_rate": _metric(result, "diag_early_disrupt"),
        "episode_len_mean": _num(_dig(result, "env_runners/episode_len_mean")),
        "full_horizon_frac": _metric(result, "diag_completed"),
        "reach_800_frac": _num(_dig(result, "dina/survive_800")),
        "err_ip": _num(_dig(result, "dina/err_ip")),
        "err_rmin": _num(_dig(result, "dina/err_rmin")),
        "err_rmax": _num(_dig(result, "dina/err_rmax")),
        "err_kappa": _num(_dig(result, "dina/err_kappa")),
        "smooth_penalty": _num(_dig(
            result, "info/learner/default_policy/model/smooth_penalty")),
        "smooth_temporal_penalty": _num(_dig(
            result, "info/learner/default_policy/model/smooth_temporal_penalty")),
        "smooth_temporal_raw": _num(_dig(
            result, "info/learner/default_policy/model/smooth_temporal_raw")),
        "smooth_temporal_active_frac": _num(_dig(
            result, "info/learner/default_policy/model/smooth_temporal_active_frac")),
        "caps_z_sq": _num(_dig(
            result, "info/learner/default_policy/model/caps_z_sq")),
        "caps_err_sq": _num(_dig(
            result, "info/learner/default_policy/model/caps_err_sq")),
        "smooth_exempt_active": _num(_dig(
            result, "info/learner/default_policy/model/smooth_exempt_active")),
    }
    if not math.isfinite(row["reach_800_frac"]):
        row["reach_800_frac"] = _metric(result, "survive_800")
    for index in range(6):
        row[f"action_std_{index}"] = action_std[index] if index < len(action_std) else float("nan")
        row[f"dv_mean_{index}"] = _ratio(result, f"diag_dv_sum_{index}", "diag_dv_n")
        row[f"dv_p95_{index}"] = _metric(result, f"diag_dv_p95_{index}")
    for index, _name in enumerate(CHANNELS):
        row[f"score_{CHANNELS[index]}"] = _ratio(result, f"diag_score_sum_{index}", "diag_score_n")
    for phase in PHASES:
        for index, name in enumerate(CHANNELS):
            row[f"mae_{name}_{phase}"] = _ratio(result, f"diag_abs_{phase}_{index}", f"diag_abs_{phase}_n")
            for mode in MODES:
                row[f"mae_{name}_{phase}_{mode}"] = _ratio(
                    result, f"diag_abs_{mode}_{phase}_{index}", f"diag_abs_{mode}_{phase}_n")
    for shot in TRAIN_SHOTS:
        row[f"fail_rate_shot_{shot}"] = _ratio(
            result, f"diag_dead_shot_{shot}", f"diag_shot_n_{shot}")
    for mode in MODES:
        for index, name in enumerate(CHANNELS):
            row[f"rel_flat_{mode}_{name}"] = _ratio(
                result, f"diag_relflat_{mode}_{index}", f"diag_relflat_{mode}_n")
    for start in STARTS:
        row[f"fail_rate_start_{start}"] = _ratio(
            result, f"diag_dead_{start}", f"diag_start_n_{start}")
        row[f"fail_rate_{start}"] = row[f"fail_rate_start_{start}"]
        row[f"fail_ms_p50_start_{start}"] = _num(_dig(result, f"dina/fail_ms_p50_start_{start}"))
        for index, name in enumerate(CHANNELS):
            row[f"rel_flat_{start}_{name}"] = _ratio(
                result, f"diag_relflat_{start}_{index}", f"diag_relflat_{start}_n")
    for index, name in enumerate(INTEGRAL_CHANNELS):
        row[f"int_active_frac_{name}"] = _ratio(result, f"diag_int_active_{index}", "diag_int_n")
        row[f"int_abs_mean_{name}"] = _ratio(result, f"diag_int_abs_{index}", "diag_int_n")
        row[f"int_cap_frac_{name}"] = _ratio(result, f"diag_int_cap_{index}", "diag_int_n")
    row["bias_pen_mean"] = _ratio(result, "diag_bias_pen_sum", "diag_bias_n")
    row["bias_gate_frac"] = _ratio(result, "diag_bias_gate_on", "diag_bias_gate_n")
    row["bias_first_open_ms"] = _metric(result, "diag_bias_open_ms")
    for index, name in enumerate(BIAS_CHANNELS):
        row[f"bias_m_abs_{name}"] = _ratio(result, f"diag_bias_m_abs_{index}", "diag_bias_m_n")
    for index in range(11):
        row[f"ipf_peak_{index}"] = _metric(result, f"diag_ipf_peak_{index}")
        row[f"ipf_over90_{index}"] = _ratio(result, f"diag_over_{index}", "diag_ipf_n")
        row[f"coil_term_{index}"] = _metric(result, f"diag_coil_term_{index}")
    row["lr_decay_gate_fail"] = _num(_dig(result, "dina/lr_decay_gate_fail"))
    row["fail_ms_p50"] = _num(_dig(result, "dina/fail_ms_p50"))
    return row


def append_diag(run_dir: Path, result: dict, iteration: int, action_std: list[float]) -> Path:
    path = Path(run_dir) / "diag.csv"
    row = _diag_row(result, iteration, action_std)
    fields = list(row.keys())
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return path


def copy_diag_metrics(result: dict) -> None:
    """Mirror ``diag_*`` custom metrics into ``result['dina']`` so progress.csv keeps them."""
    runners = result.get("env_runners") if isinstance(result.get("env_runners"), dict) else {}
    custom = runners.get("custom_metrics") if isinstance(runners, dict) else {}
    if not isinstance(custom, dict):
        return
    dina = result.setdefault("dina", {})
    if not isinstance(dina, dict):
        return
    for key, value in custom.items():
        if not str(key).startswith("diag_") or not str(key).endswith("_mean"):
            continue
        dina[str(key)[:-5]] = _num(value)
