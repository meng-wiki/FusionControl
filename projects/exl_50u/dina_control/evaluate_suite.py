"""Validation suite, the sealed 14079 test and the in-distribution grid (plan 5).

Every episode runs to CUTOFF_MS and is summarized separately for the ramp
(< 800 ms) and the flat top (800-1200 ms).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .coil_limits import COIL_LIMIT_A
from .references import (
    CUTOFF_MS, EVAL_SHOT, T_FLAT_MS, TEST_SHOT, TWO_PHASE_MODE, cutoff_for_shot,
    fail_segment, phase_of,
)
from .start_bias import ORIGIN_SHOT

# PF3 is I_PF[3]. The ratio is |I| / 12 kA. Slope uses the last 50 steps.
_PF3_INDEX = 3
_PF3_LIMIT_A = float(COIL_LIMIT_A[_PF3_INDEX])
_PF3_STEP = 200
_PF3_SLOPE_STEPS = 50
_RMAX_FIRST_STEPS = 20

STARTS_MS = (660, 680, 700, 720, 740)
GRID_FLATS_KA = (350.0, 400.0, 450.0, 500.0, 550.0)
# Three shapes inside SHAPE_RANGES (plan 5.1 item 4): (Rmin, Rmax, kappa).
GRID_SHAPES = ((0.28, 1.22, 1.55), (0.30, 1.27, 1.70), (0.31, 1.31, 1.85))
NOISY_SEEDS = (1, 2)
TRANSITION_WINDOW_MS = (780.0, 840.0)
# Fast eval, confirmation and the 20561 test. Every episode is noisy.
FAST_STARTS = ((660, 101), (680, 105), (700, 102), (720, 103), (740, 104))
# Fast eval, the training-shot control and confirmation stop 200 ms after the start.
FAST_HORIZON_STEPS = 200
EXT_CUTOFF_MS = 1200.0
# Training-shot control. Not an E1/E3 input. One row per start, mixed shots.
TRAIN_CONTROL = (
    (14488, 660, 101),
    (14793, 680, 105),
    (14793, 700, 102),
    (14794, 720, 103),
    (14488, 740, 104),
)
CONFIRM_TABLE = (
    (660, 201), (700, 202), (720, 203), (740, 204),
    (660, 205), (700, 206), (720, 207), (740, 208),
    (700, 209),
    (680, 213), (680, 214),
)
CONFIRM_RANDOM = (
    (450.0, (0.30, 1.27, 1.70), 660, 210),
    (400.0, (0.28, 1.22, 1.55), 720, 211),
    (500.0, (0.31, 1.31, 1.85), 700, 212),
)
# 20561 test seed sequence is 301, 302, 303, 304. This episode keeps 302,
# the seed previously paired with 700 ms. Control runs 600–1100 ms (500 steps).
# Not 700/740, and not through 1140 ms. The plant has no 600 ms checkpoint;
# this spec does not invent one.
TEST_20561_SEED = 302
TEST_20561_START_MS = 600
TEST_20561_END_MS = 1100.0
TEST_20561_STEPS = int(round(TEST_20561_END_MS - TEST_20561_START_MS))
TEST_20561 = (
    (TEST_20561_START_MS, TEST_20561_SEED, "T3"),
)


def steps_to_cutoff(start_ms: float) -> int:
    """Evaluation episodes always run to CUTOFF_MS (460-540 steps for 660-740 ms)."""
    return int(round(CUTOFF_MS - float(start_ms)))


def _noisy_table(shot: int, start: int, seed: int, group: str = "table") -> dict:
    # 20561 tests stop at 1100 ms. Other shots still use their discharge cutoff.
    end = float(TEST_20561_END_MS) if int(shot) == TEST_SHOT else cutoff_for_shot(shot)
    return _windowed_table(shot, start, seed, group, steps=int(round(end - float(start))), cutoff=end)


def _windowed_table(shot: int, start: int, seed: int, group: str,
                    *, steps: int, cutoff: float) -> dict:
    return {
        "shot": int(shot), "target_mode": "table", "start_ms": int(start),
        "max_steps": int(steps), "cutoff_ms": float(cutoff),
        "eval_seeds": (int(seed),), "apply_noise": True, "in_dist": True,
        "group": group,
    }


def _fast_window(shot: int, start: int, seed: int, group: str = "table") -> dict:
    """Noisy table episode that ends at the training horizon (start + 200 ms)."""
    return _windowed_table(
        shot, start, seed, group,
        steps=FAST_HORIZON_STEPS, cutoff=float(start) + FAST_HORIZON_STEPS,
    )


def _two_phase_spec(shot: int, flat: float, shape, start: int, seeds=(0,), noise=False) -> dict:
    return {
        "shot": int(shot), "target_mode": TWO_PHASE_MODE, "ip_flat_kA": float(flat),
        "shape_flat": tuple(shape), "start_ms": int(start),
        "max_steps": steps_to_cutoff(start), "eval_seeds": tuple(seeds),
        "apply_noise": bool(noise), "in_dist": True, "group": "two_phase",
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
        _two_phase_spec(EVAL_SHOT, 450.0, GRID_SHAPES[1], 700),
        _two_phase_spec(EVAL_SHOT, 400.0, GRID_SHAPES[0], 700),
        _two_phase_spec(EVAL_SHOT, 500.0, GRID_SHAPES[2], 700),
    ]
)


def fast_eval_specs(shot: int = EVAL_SHOT) -> list[dict]:
    return [_fast_window(shot, start, seed) for start, seed in FAST_STARTS]


def train_control_specs() -> list[dict]:
    """Five noisy table episodes on the training shots. Not an early-stop input."""
    return [_fast_window(shot, start, seed) for shot, start, seed in TRAIN_CONTROL]


def confirm_specs(shot: int = EVAL_SHOT) -> list[dict]:
    rows = [_fast_window(shot, start, seed) for start, seed in CONFIRM_TABLE]
    for flat, shape, start, seed in CONFIRM_RANDOM:
        spec = _two_phase_spec(shot, flat, shape, start, seeds=(seed,), noise=True)
        spec["max_steps"] = FAST_HORIZON_STEPS
        spec["cutoff_ms"] = float(start) + FAST_HORIZON_STEPS
        rows.append(spec)
    return rows


def fast_eval_ext_specs(shot: int = EVAL_SHOT) -> list[dict]:
    """Same five starts and seeds as the fast eval, rolled to 1200 ms. Diagnostic only."""
    return [
        _windowed_table(
            shot, start, seed, "table",
            steps=int(round(EXT_CUTOFF_MS - float(start))), cutoff=EXT_CUTOFF_MS,
        )
        for start, seed in FAST_STARTS
    ]


def test_20561_specs() -> list[dict]:
    """One noisy 20561 table episode, 600 ms to 1100 ms (500 steps), seed 302."""
    rows = []
    for start, seed, label in TEST_20561:
        steps = int(round(float(TEST_20561_END_MS) - float(start)))
        spec = _windowed_table(
            TEST_SHOT, int(start), int(seed), "table",
            steps=steps, cutoff=float(TEST_20561_END_MS),
        )
        spec["label"] = label
        rows.append(spec)
    return rows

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
            "bias_ip_flat_kA": nan, "bias_rmin_flat_mm": nan, "bias_rmax_flat_mm": nan,
            "bias_kappa_flat": nan, "bias_r0_flat_mm": nan, "bias_a_flat_mm": nan,
            "bias_rmin_ramp_mm": nan, "bias_rmax_ramp_mm": nan,
            "rmax_err0_mm": nan, "ip_err0_kA": nan, "bias_ip_ramp_kA": nan,
            "mae_rmax_mm_first20": nan, "pf3_ratio_end": nan, "pf3_slope_A_per_ms": nan,
            "pf3_ttl_ms": nan,
            "z_ip": nan, "z_rmin": nan, "z_rmax": nan, "z_kappa": nan,
            "bias_gate_open_ms": nan, "disrupt_bias_gate": nan, "disrupt_bias_m": "",
            "fail_kind": "", "fail_segment": "",
            "e_200": nan, "e_flat_out": nan, "e_down": nan, "e_out": nan,
            "plant_error": 0,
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
    failed = bool(failure.any())
    fail_index = int(np.argmax(failure)) if failed else 0
    reasons = [str(row.get("failure_reason") or "") for row in rows]
    plant_error = int(any(reason == "plant_error" for reason in reasons))
    fail_reason = reasons[fail_index] if failed else ""
    disrupt = float(time_ms[fail_index]) if failed and not plant_error else None
    fail_ms = float(time_ms[fail_index]) if failed else float("nan")
    end_ms = float(time_ms[-1])
    reached_cutoff = end_ms >= cutoff_ms - 1e-6
    survive_full = int(not failed and (reached_cutoff or steps >= limit))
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
    rmin_bias_mm = (shape_ref[0] - shape[0]) * 1000.0
    rmax_bias_mm = (shape_ref[1] - shape[1]) * 1000.0
    pf3_ratio = _pf3_ratio_end(
        rows, survived_to_end=bool(survive_full) and limit >= _PF3_STEP)
    pf3_slope = _pf3_slope(rows, time_ms)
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
        "bias_ip_flat_kA": _mean((ip_ref - ip)[flat]) if flat.any() else nan,
        "bias_rmin_flat_mm": _mean(rmin_bias_mm[flat]) if flat.any() else nan,
        "bias_rmax_flat_mm": _mean(rmax_bias_mm[flat]) if flat.any() else nan,
        "bias_kappa_flat": _mean((shape_ref[2] - shape[2])[flat]) if flat.any() else nan,
        "bias_r0_flat_mm": _mean((0.5 * (rmin_bias_mm + rmax_bias_mm))[flat]) if flat.any() else nan,
        "bias_a_flat_mm": _mean((0.5 * (rmax_bias_mm - rmin_bias_mm))[flat]) if flat.any() else nan,
        "bias_rmin_ramp_mm": _mean(rmin_bias_mm[ramp]) if ramp.any() else nan,
        "bias_rmax_ramp_mm": _mean(rmax_bias_mm[ramp]) if ramp.any() else nan,
        "rmax_err0_mm": _signed0(shape_ref[1], shape[1], 1000.0),
        "ip_err0_kA": _signed0(ip_ref, ip, 1.0),
        "bias_ip_ramp_kA": _mean((ip_ref - ip)[ramp]) if ramp.any() else nan,
        "mae_rmax_mm_first20": _first20_rmax_mae(shape[1], shape_ref[1], alive),
        "pf3_ratio_end": pf3_ratio,
        "pf3_slope_A_per_ms": pf3_slope,
        "pf3_ttl_ms": _pf3_ttl_ms(rows, time_ms, pf3_ratio, pf3_slope),
        "z_ip": _finite(rows[-1].get("z_ip")),
        "z_rmin": _finite(rows[-1].get("z_rmin")),
        "z_rmax": _finite(rows[-1].get("z_rmax")),
        "z_kappa": _finite(rows[-1].get("z_kappa")),
        "bias_gate_open_ms": _bias_gate_open_ms(rows, time_ms),
        "disrupt_bias_gate": _finite(rows[fail_index].get("bias_gate")) if failed else nan,
        "disrupt_bias_m": str(rows[fail_index].get("bias_m") or "") if failed else "",
        "fail_kind": _fail_kind(fail_reason, failed),
        "fail_segment": "" if not failed or fail_ms != fail_ms else fail_segment(fail_ms),
        "plant_error": plant_error,
        "max_ip_rel_780_840": float(np.nanmax(rel[window])) if window.any() else nan,
        "max_ip_kA_780_840": float(np.nanmax(np.abs(ip_err[window]))) if window.any() else nan,
        "cs_v_mean_ramp": cs_ramp,
        "mean_step_score": float(np.nanmean(reward) * 100.0),
        "sat_frac": float(sat),
        "volt_tv": tv,
        "obs_delay_steps": int(rows[0].get("obs_delay_steps", 0) or 0),
        "shot": int(rows[0].get("shot", 0) or 0),
        "time_end_ms": end_ms,
        "catch_up": bool(rows[0].get("catch_up", False)),
    }
    out.update(_phase_metrics("ramp", ramp, ip, ip_ref, shape, shape_ref))
    out.update(_phase_metrics("flat", flat, ip, ip_ref, shape, shape_ref))
    rels = _relative_means(ip, ip_ref, shape, shape_ref, alive)
    out["rel_ip"], out["rel_rmin"], out["rel_rmax"], out["rel_kappa"] = rels
    out["e_bar"] = float(np.mean(rels)) if survive_full and np.all(np.isfinite(rels)) else nan
    end_200 = float(start_ms) + float(FAST_HORIZON_STEPS)
    out["e_200"] = _segment_ebar(
        ip, ip_ref, shape, shape_ref, alive & (time_ms <= end_200 + 1e-6))
    out["e_flat_out"] = _segment_ebar(
        ip, ip_ref, shape, shape_ref,
        alive & (time_ms > end_200 + 1e-6) & (time_ms >= T_FLAT_MS) & (time_ms <= 1100.0 + 1e-6))
    out["e_down"] = _segment_ebar(
        ip, ip_ref, shape, shape_ref,
        alive & (time_ms > 1100.0) & (time_ms <= float(cutoff_ms) + 1e-6))
    out["e_out"] = _segment_ebar(
        ip, ip_ref, shape, shape_ref,
        alive & (time_ms > end_200 + 1e-6) & (time_ms <= float(cutoff_ms) + 1e-6))
    out.update(_step_penalty_metrics(rows))
    return out


def _first20_rmax_mae(meas, ref, alive) -> float:
    """Rmax MAE, in mm, on the first 20 alive steps after the start."""
    index = np.arange(meas.shape[0])
    mask = alive & (index < _RMAX_FIRST_STEPS)
    if not np.any(mask):
        return float("nan")
    return _mean((np.abs(meas - ref) * 1000.0)[mask])


def _signed0(ref, meas, scale: float) -> float:
    """Target minus measurement on the first logged step. NaN when either is missing."""
    if len(ref) == 0 or len(meas) == 0:
        return float("nan")
    target = float(ref[0])
    value = float(meas[0])
    if target != target or value != value:
        return float("nan")
    return (target - value) * float(scale)


def _pf3_ratio_end(rows, *, survived_to_end: bool = False) -> float:
    """|I_PF3| / 12 kA at the 200-step window.

    A log of at least 200 rows uses step 200, so a 1200 ms roll still reports
    the training-window sample. A shorter log uses the last row only when the
    episode reached that window (fast eval records 198 rows). Death before
    the end stays NaN.
    """
    if not rows:
        return float("nan")
    if len(rows) >= _PF3_STEP:
        row = rows[_PF3_STEP - 1]
    elif survived_to_end:
        row = rows[-1]
    else:
        return float("nan")
    raw = row.get("I_PF3")
    if raw not in ("", None):
        amp = _finite(raw)
        if amp == amp:
            return abs(amp) / _PF3_LIMIT_A
    ratios = row.get("ipf_ratio") or []
    try:
        value = float(ratios[_PF3_INDEX])
    except (TypeError, ValueError, IndexError):
        return float("nan")
    return value if value == value else float("nan")


def _pf3_ttl_ms(rows, time_ms, ratio: float, slope: float) -> float:
    """When |I_PF3| would hit 12 kA if the window-end slope held.

    ``window_end + (1 - ratio) * 12 kA / |slope|``. NaN unless the episode
    reaches the 200-step window, and NaN when the slope is 0 or missing.
    Diagnostic only: not an E1, E3 or best input.
    """
    nan = float("nan")
    if not rows:
        return nan
    failure = [bool(row.get("failure")) for row in rows]
    index = _PF3_STEP - 1 if len(rows) >= _PF3_STEP else len(rows) - 1
    if any(failure[:index + 1]):
        return nan
    if ratio != ratio or slope != slope or float(slope) == 0.0:
        return nan
    end = float(time_ms[index])
    if end != end:
        return nan
    return end + (1.0 - float(ratio)) * _PF3_LIMIT_A / abs(float(slope))


def _pf3_slope(rows, time_ms) -> float:
    """Signed linear slope of I_PF3 over the last 50 steps, A/ms."""
    signed = np.array([
        _finite(row.get("I_PF3")) if row.get("I_PF3") not in ("", None) else float("nan")
        for row in rows
    ], dtype=float)
    width = min(_PF3_SLOPE_STEPS, signed.size)
    if width < 2:
        return float("nan")
    return _lin_slope(np.asarray(time_ms, dtype=float)[-width:], signed[-width:])


def _lin_slope(time_ms, values) -> float:
    t = np.asarray(time_ms, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y)
    t = t[mask]
    y = y[mask]
    if t.size < 2:
        return float("nan")
    centered = t - float(t.mean())
    denom = float(np.dot(centered, centered))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(centered, y - float(y.mean())) / denom)


def _segment_ebar(ip, ip_ref, shape, shape_ref, mask) -> float:
    """Mean of the four relative errors on ``mask``. NaN when the mask is empty."""
    rels = _relative_means(ip, ip_ref, shape, shape_ref, mask)
    if not np.all(np.isfinite(rels)):
        return float("nan")
    return float(np.mean(rels))


def _fail_kind(reason: str, failed: bool) -> str:
    """破裂, 线圈超限:<name>, or plant_error. Empty when the episode survived."""
    if not failed:
        return ""
    text = str(reason or "")
    if text == "plant_error":
        return "plant_error"
    if text.startswith("coil_limit"):
        name = text.split(":", 1)[-1] or "coil"
        return f"线圈超限:{name}"
    return "破裂"


def _bias_gate_open_ms(rows, time_ms) -> float:
    """First millisecond at which the shared flat-top gate is open."""
    for row, stamp in zip(rows, time_ms):
        try:
            gate = float(row.get("bias_gate"))
        except (TypeError, ValueError):
            continue
        if gate >= 0.5 and stamp == stamp:
            return float(stamp)
    return float("nan")


def _relative_means(ip, ip_ref, shape, shape_ref, mask) -> list[float]:
    """Mean |meas - target| / |target| on the masked steps, one entry per channel."""
    if not np.any(mask):
        return [float("nan")] * 4
    rel_ip = np.abs(ip - ip_ref) / np.maximum(np.abs(ip_ref), 1e-6)
    out = [_mean(rel_ip[mask])]
    for meas, ref in zip(shape, shape_ref):
        rel = np.abs(meas - ref) / np.maximum(np.abs(ref), 1e-6)
        out.append(_mean(rel[mask]))
    return out


def _step_penalty_metrics(rows) -> dict:
    pdv, pcoil = [], []
    ratios, peaks = [], np.zeros(11, dtype=float)
    reason = ""
    for row in rows:
        value = _finite(row.get("p_dv"), float("nan"))
        if value == value:
            pdv.append(value)
        coil = _finite(row.get("p_coil"), float("nan"))
        if coil == coil:
            pcoil.append(coil)
        sample = row.get("dv_x")
        if sample:
            ratios.append(np.asarray(sample, dtype=float).ravel()[:6])
        ipf = row.get("ipf_ratio")
        if ipf:
            peaks = np.maximum(peaks, np.abs(np.asarray(ipf, dtype=float).ravel()[:11]))
        text = str(row.get("failure_reason") or "")
        if text:
            reason = text
    dv_mean = np.full(6, float("nan"))
    dv_p95 = np.full(6, float("nan"))
    gt1 = float("nan")
    if ratios:
        stack = np.vstack([np.pad(item, (0, max(0, 6 - item.size)))[:6] for item in ratios])
        dv_mean = np.mean(stack, axis=0)
        dv_p95 = np.percentile(stack, 95, axis=0)
        gt1 = float(np.mean(stack > 1.0))
    return {
        "p_dv_mean": _mean(pdv),
        "p_coil_mean": _mean(pcoil),
        "failure_reason": reason,
        "coil_limit": int(reason.startswith("coil_limit")),
        "dv_gt1_frac": gt1,
        "dv_mean": ",".join(f"{value:.4g}" for value in dv_mean),
        "dv_p95": ",".join(f"{value:.4g}" for value in dv_p95),
        "ipf_peak": ",".join(f"{value:.4f}" for value in peaks),
    }


def _suite_for(split: str, val_shot: int = EVAL_SHOT):
    if split == "val":
        rows = []
        for spec in VAL_SUITE:
            item = dict(spec)
            item["shot"] = int(val_shot)
            rows.append(item)
        return rows
    if split == "fast":
        return fast_eval_specs(val_shot)
    if split == "confirm":
        return confirm_specs(val_shot)
    if split == "test":
        # 20561, its own table, noisy, 600 ms to 1100 ms. Seed 302.
        return test_20561_specs()
    if split == "table14795":
        return _table_specs(EVAL_SHOT, "table", 700)
    if split == "table14795_clean":
        # 14795 table, 700 -> 1200 ms, one episode, no noise. Physics
        # randomization is already off in _sim_config.
        return [_table_specs(EVAL_SHOT, "table", 700)[0]]
    if split == "grid":
        specs = []
        for flat in GRID_FLATS_KA:
            for shape in GRID_SHAPES:
                for start in STARTS_MS:
                    specs.append(_two_phase_spec(val_shot, flat, shape, start))
        return specs
    raise ValueError(f"未知 split: {split}")


def _override_for(spec: dict) -> dict | None:
    mode = spec.get("target_mode", "table")
    if mode in ("table", "fixed"):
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
        "cutoff_ms": float(spec.get("cutoff_ms") or cutoff_for_shot(shot)),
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
            "catch_up": bool(params.get("catch_up", False)),
            "ip_800_target_kA": params.get("ip_800_kA"),
            "p_dv": _finite(info.get("p_dv"), float("nan")),
            "p_coil": _finite(info.get("p_coil"), float("nan")),
            "failure_reason": str(info.get("failure_reason") or ""),
            "dv_x": [float(value) for value in list(info.get("dv_x") or [])[:6]],
            "ipf_ratio": [float(value) for value in list(info.get("ipf_ratio") or [])[:11]],
        }
        z_state = list(info.get("z_int") or [])
        channels = [str(name) for name in (info.get("z_channels") or ("ip", "rmin", "rmax"))]
        named = {
            name: float(z_state[index])
            for index, name in enumerate(channels) if index < len(z_state)
        }
        row["z_ip"] = named.get("ip", float("nan"))
        row["z_rmin"] = named.get("rmin", float("nan"))
        row["z_kappa"] = named.get("kappa", float("nan"))
        row["z_rmax"] = named.get("rmax", float("nan"))
        row["bias_gate"] = _finite(info.get("bias_gate"), float("nan"))
        means = list(info.get("bias_m") or [])
        row["bias_m"] = ",".join(
            f"{float(value):.6g}" for value in means[:3]
        ) if means else ""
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


_RLLIB_LOCK = threading.Lock()
_RLLIB_READY = False


def ensure_rllib_loaded() -> None:
    """Import ``ray.rllib.algorithms.ppo`` once before any worker thread does.

    Several threads constructing a policy for the first time otherwise race
    inside ``ray.rllib`` and raise ``cannot access submodule 'algorithms'``.
    """
    global _RLLIB_READY
    if _RLLIB_READY:
        return
    with _RLLIB_LOCK:
        if _RLLIB_READY:
            return
        import ray.rllib.algorithms.ppo  # noqa: F401
        _RLLIB_READY = True


def _action_fn(checkpoint, observation_dim: int):
    if not checkpoint or str(checkpoint) == "zero":
        return None
    if str(checkpoint) == "bias":
        return "bias"
    if str(checkpoint) == "teacher":
        # Residual-teacher env with a zero residual executes the v1 teacher.
        return lambda _obs: np.zeros(6, dtype=np.float32)
    from .asymmetric_critic import ensure_registered

    with _RLLIB_LOCK:
        global _RLLIB_READY
        if not _RLLIB_READY:
            import ray.rllib.algorithms.ppo  # noqa: F401
            _RLLIB_READY = True
        ensure_registered()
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


def run_suite(cfg, checkpoint=None, split: str = "val", max_steps: int | None = None,
              eval_seeds=None, limit: int | None = None, port: int | None = None,
              plant_mode: str | None = None, ports=None, action_fn=None) -> list[dict]:
    """Run the requested split. One row per episode, suitable for episodes.csv.

    ports may hold ints (local plants) or host:port endpoints on other nodes.
    """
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
    ensure_rllib_loaded()
    if action_fn is None:
        action_fn = _action_fn(checkpoint, obs_dim)
    host_port = port
    if host_port is None:
        host_port = getattr(cfg, "socket_eval_port", None)
    def one(item):
        (spec, seed), endpoint = item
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
            "group": spec.get("group", ""),
            "label": spec.get("label") or ("800 ms 后补爬" if summary.get("catch_up") else ""),
            "start_ms": int(spec.get("start_ms", summary.get("start_ms", 700)) or 700),
            "origin_shot": int(ORIGIN_SHOT),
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


def run_jobs(cfg, jobs, ports=None) -> list[dict]:
    """Run explicit (checkpoint, spec, seed) jobs, several plants at a time."""
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    obs_dim = int(getattr(cfg, "observation_dim", 8))
    ensure_rllib_loaded()
    action_fns = {}
    for job in jobs:
        key = str(job["checkpoint"])
        if key not in action_fns:
            action_fns[key] = _action_fn(key, obs_dim)

    def action_for(checkpoint):
        return action_fns[str(checkpoint)]

    port_list = list(ports or []) or [getattr(cfg, "socket_eval_port", None)]

    def one(item):
        job, endpoint = item
        spec = dict(job["spec"])
        seed = int(job.get("seed", (spec.get("eval_seeds") or (0,))[0]))
        use_host, use_port = _endpoint(endpoint)
        steps = int(job.get("max_steps") or spec.get("max_steps") or 200)
        sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
        sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]), host=use_host)
        simulator = DinaSimulator(name=f"DINA_job_{spec['shot']}", config=sim_cfg)
        try:
            trace = _roll_episode(simulator, action_for(job["checkpoint"]), steps)
        finally:
            engine = sim_cfg.get("engine")
            if hasattr(engine, "close"):
                try:
                    engine.close()
                except Exception:
                    pass
        summary = summarize_episode(
            trace, max_steps=steps, cutoff_ms=float(sim_cfg.get("cutoff_ms") or CUTOFF_MS))
        shape = spec.get("shape_flat")
        summary.update({
            "shot": int(spec["shot"]),
            "target_mode": spec.get("target_mode", ""),
            "group": spec.get("group", ""),
            "label": spec.get("label", ""),
            "apply_noise": bool(spec.get("apply_noise", False)),
            "start_ms": int(spec.get("start_ms", 700)),
            "origin_shot": int(ORIGIN_SHOT),
            "eval_seed": int(seed),
            "max_steps": steps,
            "checkpoint": str(job.get("checkpoint") or ""),
            "shape_flat": "" if shape is None else "/".join(f"{value:g}" for value in shape),
        })
        return summary

    items = [(job, port_list[index % len(port_list)]) for index, job in enumerate(jobs)]
    if len(port_list) <= 1 or len(items) <= 1:
        return [one(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    for start in range(0, len(items), len(port_list)):
        with ThreadPoolExecutor(max_workers=len(port_list)) as pool:
            rows.extend(pool.map(one, items[start:start + len(port_list)]))
    return rows


EPISODE_FIELDS = (
    "method", "train_seed", "ckpt", "split", "shot", "origin_shot", "target_mode", "ip_scale",
    "ip_flat_kA", "shape_flat", "in_dist", "catch_up", "label", "apply_noise",
    "start_ms", "eval_seed", "max_steps", "steps", "survived", "survive_ramp",
    "survive_full", "disrupt_ms", "disrupt_phase", "fail_kind", "fail_segment", "time_end_ms",
    "mae_ip_rel", "mae_ip_kA", "rmse_ip_kA", "mae_rmin_mm", "mae_rmax_mm", "mae_kappa",
    "mae_ip_rel_ramp", "mae_ip_kA_ramp", "mae_rmin_mm_ramp", "mae_rmax_mm_ramp",
    "mae_kappa_ramp", "steps_ramp",
    "mae_ip_rel_flat", "mae_ip_kA_flat", "mae_rmin_mm_flat", "mae_rmax_mm_flat",
    "mae_kappa_flat", "steps_flat",
    "ip_800_900", "max_ip_rel_780_840", "max_ip_kA_780_840", "cs_v_mean_ramp",
    "mean_step_score", "sat_frac", "volt_tv", "obs_delay_steps",
    "e_bar", "e_200", "e_flat_out", "e_down", "e_out",
    "rel_ip", "rel_rmin", "rel_rmax", "rel_kappa",
    "p_dv_mean", "p_coil_mean", "failure_reason", "coil_limit", "plant_error",
    "bias_ip_flat_kA", "bias_rmin_flat_mm", "bias_rmax_flat_mm", "bias_kappa_flat",
    "bias_rmin_ramp_mm", "bias_rmax_ramp_mm", "mae_rmax_mm_first20",
    "rmax_err0_mm", "ip_err0_kA", "bias_ip_ramp_kA",
    "bias_r0_flat_mm", "bias_a_flat_mm",
    "pf3_ratio_end", "pf3_slope_A_per_ms", "pf3_ttl_ms",
    "z_ip", "z_rmin", "z_rmax", "z_kappa",
    "bias_gate_open_ms", "disrupt_bias_gate", "disrupt_bias_m",
    "dv_gt1_frac", "dv_mean", "dv_p95", "ipf_peak", "group",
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
                        choices=["val", "grid", "test", "table14795", "table14795_clean"])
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
