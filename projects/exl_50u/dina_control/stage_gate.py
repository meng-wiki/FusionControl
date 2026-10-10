"""Exit 0 when a campaign stage meets its bar, otherwise exit 1.

Stages a240k / a900k / b are the error-observation retrain gates (plan section
6). m1 / cont / m2 / m3 / pick are the earlier teacher-based campaign.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from .monitor import action_std_from_entropy


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series([math.nan] * len(frame), index=frame.index)
    return pd.to_numeric(frame[name], errors="coerce")


def _last_finite(series: pd.Series) -> float:
    finite = series[np_isfinite(series)]
    if finite.empty:
        return float("nan")
    return float(finite.iloc[-1])


def np_isfinite(series: pd.Series) -> pd.Series:
    return series.apply(lambda value: math.isfinite(float(value)) if value == value else False)


def load_progress(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _pseudo(episodes: pd.DataFrame | None, scale: float = 0.8) -> tuple[bool, float]:
    """(all alive, mean Ip MAE) of the anchored s=0.8 episodes on the validation shot."""
    if episodes is None or episodes.empty or "ip_scale" not in episodes.columns:
        return False, float("nan")
    rows = _scale_rows(episodes[episodes["target_mode"] == "anchored_random"], scale)
    if rows.empty:
        return False, float("nan")
    alive = int(pd.to_numeric(rows["survived"], errors="coerce").min()) == 1
    return bool(alive), float(pd.to_numeric(rows["mae_ip_rel"], errors="coerce").mean())


# A pseudo-test episode may end at most this much earlier than the teacher's.
PSEUDO_DISRUPT_TOL_MS = 10.0


TEACHER_FULL_VAL = "teacher_val_full.csv"
_PAIR_KEYS = ("start_ms", "eval_seed", "max_steps")


def _num_or_nan(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _episode_end(row) -> float:
    """Disruption time of one episode row; +inf if it survived."""
    if _num_or_nan(row.get("survived")) == 1.0:
        return math.inf
    return _num_or_nan(row.get("disrupt_ms"))


def pseudo_vs_teacher(episodes: pd.DataFrame | None, teacher: pd.DataFrame | None,
                      scale: float = 0.8) -> tuple[bool, dict]:
    """Pseudo-test bar shared by M1, continuation and M3.

    Each anchored s=0.8 episode passes if it survives, or if it ends no earlier
    than the teacher episode with the same start_ms / eval_seed / max_steps
    minus PSEUDO_DISRUPT_TOL_MS. An episode without a matching teacher
    episode must survive.
    """
    rows = _scale_rows(episodes[episodes["target_mode"] == "anchored_random"], scale) \
        if episodes is not None and len(episodes) and "target_mode" in episodes.columns else pd.DataFrame()
    teach = _scale_rows(teacher[teacher["target_mode"] == "anchored_random"], scale) \
        if teacher is not None and len(teacher) and "target_mode" in teacher.columns else pd.DataFrame()
    if rows.empty:
        return False, {"pseudo_end_ms": float("nan"), "teacher_pseudo_end_ms": float("nan"),
                       "pseudo_unmatched": 0, "pseudo_not_before_teacher": False}
    keys = [key for key in _PAIR_KEYS if key in rows.columns and key in teach.columns]
    ok = True
    unmatched = 0
    ends, teacher_ends = [], []
    for _, row in rows.iterrows():
        end = _episode_end(row)
        ends.append(end)
        match = teach
        for key in keys:
            match = match[pd.to_numeric(match[key], errors="coerce") == _num_or_nan(row[key])]
        if match.empty:
            unmatched += 1
            ok = ok and math.isinf(end)
            continue
        ref_end = min(_episode_end(item) for _, item in match.iterrows())
        teacher_ends.append(ref_end)
        ok = ok and not math.isnan(end) and not math.isnan(ref_end) \
            and end >= ref_end - PSEUDO_DISRUPT_TOL_MS
    return bool(ok), {
        "pseudo_end_ms": float(min(ends)),
        "teacher_pseudo_end_ms": float(min(teacher_ends)) if teacher_ends else float("nan"),
        "pseudo_unmatched": unmatched,
        "pseudo_not_before_teacher": bool(ok),
    }


def _val_step_score(episodes: pd.DataFrame | None, target_mode: str) -> float:
    """Step-weighted mean_step_score of the validation episodes with this target mode."""
    if episodes is None or episodes.empty or "target_mode" not in episodes.columns:
        return float("nan")
    rows = episodes[episodes["target_mode"] == target_mode]
    score = _col(rows, "mean_step_score")
    steps = _col(rows, "steps")
    mask = score.notna() & steps.notna() & (steps > 0)
    if not mask.any():
        return float("nan")
    return float((score[mask] * steps[mask]).sum() / steps[mask].sum())


def run_target_mode(progress_path: str) -> str:
    """Training target mode from the run_meta.json above a progress.csv, or ''."""
    if not progress_path:
        return ""
    for parent in Path(progress_path).resolve().parents[:5]:
        meta = parent / "run_meta.json"
        if meta.is_file():
            sim = json.loads(meta.read_text(encoding="utf-8")).get("simulator") or {}
            return str(sim.get("target_mode") or "")
    return ""


def m1_ok(progress: pd.DataFrame, reference: pd.DataFrame | None,
          episodes: pd.DataFrame | None = None, ref_episodes: pd.DataFrame | None = None,
          teacher_episodes: pd.DataFrame | None = None,
          target_mode: str = "", ref_target_mode: str = "") -> tuple[bool, dict]:
    """10-iteration gate of round 3 (rl-optimization-plan-v3 section 7.3).

    The reference run (v1 observation, table target, same prior) is mandatory:
    a missing reference fails the gate instead of passing it.

    The clean score is only compared within one target mode. When the run and
    the reference trained on different target modes (mixed vs table), both are
    compared on the validation episodes of the reference's mode instead of the
    training per_step_clean.

    Pseudo-test survival is relative to the teacher: the run passes if it
    survives, or disrupts no earlier than the teacher minus
    PSEUDO_DISRUPT_TOL_MS. Without teacher episodes it must survive.
    """
    if reference is None or reference.empty:
        return False, {"error": "参照组 M1-C 的 progress.csv 缺失，判据不通过"}
    ip = _col(progress, "dina/eval_ip_800_900")
    eval_err = _col(progress, "dina/eval_err_ip")
    err = _col(progress, "dina/err_ip_anchored_random")
    err_window = err.iloc[4:10] if len(err) >= 5 else err
    err_window = err_window[np_isfinite(err_window)]
    trend = float(err_window.iloc[-1] - err_window.iloc[0]) if len(err_window) >= 2 else float("nan")
    early = _col(progress, "dina/early_frac").tail(3)
    same_mode = (not target_mode or not ref_target_mode or target_mode == ref_target_mode)
    if same_mode:
        clean_basis = "train_per_step_clean"
        clean = _last_finite(_col(progress, "dina/per_step_clean"))
        ref_clean = _last_finite(_col(reference, "dina/per_step_clean"))
    else:
        clean_basis = f"val_{ref_target_mode}_mean_step_score"
        clean = _val_step_score(episodes, ref_target_mode)
        ref_clean = _val_step_score(ref_episodes, ref_target_mode)
    alive, pseudo_mae = _pseudo(episodes)
    ref_alive, ref_mae = _pseudo(ref_episodes)
    teacher_alive, teacher_mae = _pseudo(teacher_episodes)
    pseudo_ok, pseudo_detail = pseudo_vs_teacher(episodes, teacher_episodes)
    detail = {
        "eval_ip_800_900": _last_finite(ip),
        "eval_err_ip": _last_finite(eval_err),
        "err_anchored": _last_finite(err),
        "err_trend_5_10": trend,
        "early_max_last3": float(early.max()) if len(early) else 1.0,
        "clean_basis": clean_basis,
        "target_mode": target_mode, "ref_target_mode": ref_target_mode,
        "clean": clean,
        "ref_clean": ref_clean,
        "pseudo_alive": alive,
        **pseudo_detail, "pseudo_tol_ms": PSEUDO_DISRUPT_TOL_MS,
        "pseudo_mae": pseudo_mae,
        "ref_pseudo_mae": ref_mae, "teacher_pseudo_mae": teacher_mae,
        "cs_v_mean": _last_finite(_col(progress, "dina/cs_v_mean")),
    }
    ok = (
        detail["early_max_last3"] <= 0.10
        and math.isfinite(detail["eval_ip_800_900"]) and detail["eval_ip_800_900"] >= 450.0
        and math.isfinite(detail["eval_err_ip"]) and detail["eval_err_ip"] <= 0.08
        and math.isfinite(detail["err_anchored"]) and detail["err_anchored"] <= 0.10
        and math.isfinite(trend) and trend <= 0.0
        and math.isfinite(clean) and math.isfinite(ref_clean) and clean >= ref_clean
        and pseudo_ok and math.isfinite(pseudo_mae) and pseudo_mae <= 0.12
        and math.isfinite(ref_mae) and pseudo_mae <= ref_mae
        and (not math.isfinite(teacher_mae) or pseudo_mae <= teacher_mae)
    )
    return bool(ok), detail


# "Score not decreasing": mean of the last SCORE_WINDOW iterations must be at
# least the mean of the SCORE_WINDOW before it minus one sample standard
# deviation of that earlier window (its iteration-to-iteration noise).
SCORE_WINDOW = 5


def score_not_decreasing(clean: pd.Series, window: int = SCORE_WINDOW) -> tuple[bool, dict]:
    finite = clean[np_isfinite(clean)].astype(float)
    if len(finite) < 2 * window:
        return False, {"clean_last_mean": float("nan"), "clean_prev_mean": float("nan"),
                       "clean_tol": float("nan"), "not_decreasing": False}
    last = finite.iloc[-window:]
    prev = finite.iloc[-2 * window:-window]
    tol = float(prev.std(ddof=1))
    ok = float(last.mean()) >= float(prev.mean()) - tol
    return bool(ok), {"clean_last_mean": float(last.mean()), "clean_prev_mean": float(prev.mean()),
                      "clean_tol": tol, "not_decreasing": bool(ok)}


def continuation_ok(progress: pd.DataFrame, episodes: pd.DataFrame,
                    teacher_episodes: pd.DataFrame | None = None) -> tuple[bool, dict]:
    table = episodes[(episodes["target_mode"] == "table") & (episodes["shot"] == 14795)]
    anchored = episodes[episodes["target_mode"] == "anchored_random"] if len(episodes) else episodes
    scales = pd.to_numeric(anchored["ip_scale"], errors="coerce") if len(anchored) and "ip_scale" in anchored.columns else pd.Series(dtype=float)
    pseudo = anchored[scales.sub(0.8).abs() < 1e-6] if len(scales) else anchored.iloc[0:0]
    table_mae = float(pd.to_numeric(table["mae_ip_rel"], errors="coerce").mean()) if len(table) else 1.0
    pseudo_mae = float(pd.to_numeric(pseudo["mae_ip_rel"], errors="coerce").mean()) if len(pseudo) else 1.0
    pseudo_alive = bool(len(pseudo) and int(pd.to_numeric(pseudo["survived"], errors="coerce").min()) == 1)
    pseudo_ok, pseudo_detail = pseudo_vs_teacher(episodes, teacher_episodes)
    clean = _col(progress, "dina/per_step_clean")
    not_decreasing, score_detail = score_not_decreasing(clean)
    early = _col(progress, "dina/early_frac")
    detail = {
        "table_mae": table_mae,
        "pseudo_mae": pseudo_mae,
        "pseudo_alive": pseudo_alive,
        **pseudo_detail, "pseudo_tol_ms": PSEUDO_DISRUPT_TOL_MS,
        "clean": _last_finite(clean),
        **score_detail,
        "early": _last_finite(early),
    }
    ok = (
        table_mae <= 0.05 and pseudo_ok and pseudo_mae <= 0.10
        and not_decreasing and detail["early"] <= 0.10
    )
    return bool(ok), detail


def m2_ok(cont_eps: pd.DataFrame, m2_eps: pd.DataFrame) -> tuple[bool, dict]:
    detail = {}
    ok = True
    for scale in (0.7, 0.8, 0.9):
        left = _scale_rows(cont_eps, scale)
        right = _scale_rows(m2_eps, scale)
        left_alive = float(pd.to_numeric(left["survived"], errors="coerce").mean()) if len(left) else 0.0
        right_alive = float(pd.to_numeric(right["survived"], errors="coerce").mean()) if len(right) else 0.0
        left_mae = float(pd.to_numeric(left["mae_ip_rel"], errors="coerce").mean()) if len(left) else 1.0
        right_mae = float(pd.to_numeric(right["mae_ip_rel"], errors="coerce").mean()) if len(right) else 1.0
        better = left_alive >= right_alive and left_mae <= 0.8 * right_mae
        detail[str(scale)] = {
            "cont_alive": left_alive, "m2_alive": right_alive,
            "cont_mae": left_mae, "m2_mae": right_mae, "ok": better,
        }
        ok = ok and better
    return bool(ok), detail


def _scale_rows(frame: pd.DataFrame, scale: float) -> pd.DataFrame:
    if frame is None or frame.empty or "ip_scale" not in frame.columns:
        return frame.iloc[0:0] if frame is not None else pd.DataFrame()
    values = pd.to_numeric(frame["ip_scale"], errors="coerce")
    return frame[values.sub(scale).abs() < 1e-6]


def m3_ok(progress: pd.DataFrame, episodes: pd.DataFrame,
          teacher_episodes: pd.DataFrame | None = None) -> tuple[bool, dict]:
    level = _col(progress, "dina/curriculum_level")
    forced = _col(progress, "dina/curriculum_forced")
    clean = _col(progress, "dina/per_step_clean")
    vf = _col(progress, "info/learner/default_policy/learner_stats/vf_explained_var")
    entropy = _col(progress, "info/learner/default_policy/learner_stats/entropy")
    std = entropy.apply(lambda value: action_std_from_entropy(value) if math.isfinite(float(value)) else float("nan"))
    recover = _recovers(level, clean)
    anchored = episodes[episodes["target_mode"] == "anchored_random"] if len(episodes) and "target_mode" in episodes.columns else episodes.iloc[0:0]
    scales = pd.to_numeric(anchored["ip_scale"], errors="coerce") if len(anchored) and "ip_scale" in anchored.columns else pd.Series(dtype=float)
    pseudo = anchored[scales.sub(0.8).abs() < 1e-6] if len(scales) else anchored.iloc[0:0]
    alive = bool(len(pseudo) and int(pd.to_numeric(pseudo["survived"], errors="coerce").min()) == 1)
    pseudo_ok, pseudo_detail = pseudo_vs_teacher(episodes, teacher_episodes)
    last_std = _last_finite(std)
    detail = {
        "level": _last_finite(level),
        "forced": _last_finite(forced),
        "recover": recover,
        "vf": _last_finite(vf),
        "action_std": last_std,
        "pseudo_alive": alive,
        **pseudo_detail, "pseudo_tol_ms": PSEUDO_DISRUPT_TOL_MS,
    }
    ok = (
        detail["level"] >= 0.75 and detail["forced"] <= 1.0 and recover
        and detail["vf"] > 0.5 and 0.05 <= last_std <= 0.35 and pseudo_ok
    )
    return bool(ok), detail


def _recovers(level: pd.Series, clean: pd.Series) -> bool:
    previous = None
    for index, value in level.items():
        if not math.isfinite(float(value)):
            continue
        if previous is not None and float(value) > previous + 1e-9:
            before = clean.loc[:index].iloc[:-1]
            before = before[np_isfinite(before)]
            if before.empty:
                return False
            baseline = float(before.iloc[-1])
            window = clean.loc[index:].iloc[:10]
            window = window[np_isfinite(window)]
            if window.empty or float(window.max()) < 0.9 * baseline:
                return False
        previous = float(value)
    return True


def pick_winner(a_progress: str, b_progress: str, a_episodes: str = "", b_episodes: str = "") -> str:
    if a_episodes and b_episodes:
        _, a_mae = _pseudo(pd.read_csv(a_episodes))
        _, b_mae = _pseudo(pd.read_csv(b_episodes))
        if math.isfinite(a_mae) and math.isfinite(b_mae):
            return "A" if a_mae <= b_mae else "B"
    a = load_progress(a_progress)
    b = load_progress(b_progress)
    a_ip = _last_finite(_col(a, "dina/eval_ip_800_900"))
    b_ip = _last_finite(_col(b, "dina/eval_ip_800_900"))
    if b_ip > a_ip + 1e-6:
        return "B"
    if a_ip > b_ip + 1e-6:
        return "A"
    a_clean = _last_finite(_col(a, "dina/per_step_clean"))
    b_clean = _last_finite(_col(b, "dina/per_step_clean"))
    return "B" if b_clean > a_clean else "A"


# ---------------------------------------------------------------------------
# Error-observation retrain gates (plan section 6). All thresholds are absolute
# and split into ramp (< 800 ms) and flat top (800-1200 ms). Training windows
# are counted in environment steps.
# ---------------------------------------------------------------------------

STEP_COLUMNS = ("num_env_steps_sampled_lifetime", "num_env_steps_sampled", "timesteps_total")
EARLY_WINDOW_STEPS = 30_000
ERR_WINDOW_STEPS = 120_000
# "Not rising": second-half mean of the error window may exceed the first half by this much.
ERR_RISE_TOL = 0.005

A240K = {"episode_len_min": 120.0, "table_ip_800_900_min": 350.0, "cs_v_mean_max": -100.0}

PHASE_GATES = {
    "a900k": {
        "early_max": 0.10, "train_err_ramp": 0.10, "train_err_flat": 0.08,
        "table_ip_800_900": 450.0, "table_mae_ramp": 0.08, "table_mae_flat": 0.05,
        "grid_survive_ramp": 0.90, "grid_survive_full": 0.80,
        "grid_mae_ramp": 0.08, "grid_mae_flat": 0.06,
        "grid_shape_ramp": (12.0, 50.0, 0.08), "grid_shape_flat": (10.0, 40.0, 0.06),
    },
    "b": {
        "early_max": 0.05, "train_err_ramp": 0.08, "train_err_flat": 0.06,
        "table_ip_800_900": 480.0, "table_mae_ramp": 0.06, "table_mae_flat": 0.04,
        "grid_survive_ramp": 0.97, "grid_survive_full": 0.90,
        "grid_mae_ramp": 0.06, "grid_mae_flat": 0.04,
        "grid_shape_ramp": (10.0, 45.0, 0.07), "grid_shape_flat": (8.0, 35.0, 0.05),
    },
}
B_EXTRA = {"level": 1.0, "forced_max": 1.0, "vf_min": 0.5, "std_lo": 0.05, "std_hi": 0.35,
           "seeds_needed": 4}
_SHAPE_COLS = ("mae_rmin_mm", "mae_rmax_mm", "mae_kappa")


def _steps(progress: pd.DataFrame) -> pd.Series:
    for name in STEP_COLUMNS:
        if name in progress.columns:
            return _col(progress, name)
    return pd.Series(range(1, len(progress) + 1), index=progress.index, dtype=float)


def _window(progress: pd.DataFrame, column: str, span: int) -> pd.Series:
    if progress is None or progress.empty:
        return pd.Series(dtype=float)
    steps = _steps(progress)
    values = _col(progress, column)
    last = float(steps.max()) if steps.notna().any() else float("nan")
    if not math.isfinite(last):
        return values.iloc[0:0]
    picked = values[steps >= last - float(span)]
    return picked[np_isfinite(picked)].astype(float)


def _not_rising(series: pd.Series, tol: float = ERR_RISE_TOL) -> bool:
    if len(series) < 2:
        return False
    half = len(series) // 2
    return float(series.iloc[half:].mean()) <= float(series.iloc[:half].mean()) + tol


def _mean_col(frame: pd.DataFrame, column: str) -> float:
    if frame is None or frame.empty or column not in frame.columns:
        return float("nan")
    values = pd.to_numeric(frame[column], errors="coerce")
    values = values[values.notna()]
    return float(values.mean()) if len(values) else float("nan")


def table_rows(episodes: pd.DataFrame, shot: int = 14795) -> pd.DataFrame:
    if episodes is None or episodes.empty or "target_mode" not in episodes.columns:
        return pd.DataFrame()
    rows = episodes[episodes["target_mode"].astype(str) == "table"]
    if "shot" in rows.columns:
        rows = rows[pd.to_numeric(rows["shot"], errors="coerce") == shot]
    return rows


def grid_rows(episodes: pd.DataFrame) -> pd.DataFrame:
    if episodes is None or episodes.empty or "split" not in episodes.columns:
        return pd.DataFrame()
    return episodes[episodes["split"].astype(str) == "grid"]


def _clean_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty or "apply_noise" not in rows.columns:
        return rows
    flag = rows["apply_noise"].astype(str).str.lower().isin(("false", "0", "0.0"))
    return rows[flag] if flag.any() else rows


def phase_detail(progress: pd.DataFrame, episodes: pd.DataFrame) -> dict:
    """Every number the A-900k and B gates look at."""
    early = _window(progress, "dina/early_frac", EARLY_WINDOW_STEPS)
    err_ramp = _window(progress, "dina/err_ip_ramp_two_phase", ERR_WINDOW_STEPS)
    err_flat = _window(progress, "dina/err_ip_flat_two_phase", ERR_WINDOW_STEPS)
    table = table_rows(episodes)
    grid = grid_rows(episodes)
    survived = pd.to_numeric(table["survive_full"], errors="coerce") if "survive_full" in table.columns else pd.Series(dtype=float)
    detail = {
        "early_max": float(early.max()) if len(early) else float("nan"),
        "train_err_ramp": float(err_ramp.mean()) if len(err_ramp) else float("nan"),
        "train_err_flat": float(err_flat.mean()) if len(err_flat) else float("nan"),
        "train_err_ramp_not_rising": _not_rising(err_ramp),
        "train_err_flat_not_rising": _not_rising(err_flat),
        "table_episodes": int(len(table)),
        "table_survived": bool(len(survived) and float(survived.min()) == 1.0),
        "table_ip_800_900": _mean_col(_clean_rows(table), "ip_800_900"),
        "table_mae_ramp": _mean_col(table, "mae_ip_rel_ramp"),
        "table_mae_flat": _mean_col(table, "mae_ip_rel_flat"),
        "grid_episodes": int(len(grid)),
        "grid_survive_ramp": _mean_col(grid, "survive_ramp"),
        "grid_survive_full": _mean_col(grid, "survive_full"),
        "grid_mae_ramp": _mean_col(grid, "mae_ip_rel_ramp"),
        "grid_mae_flat": _mean_col(grid, "mae_ip_rel_flat"),
        "grid_shape_ramp": [_mean_col(grid, f"{name}_ramp") for name in _SHAPE_COLS],
        "grid_shape_flat": [_mean_col(grid, f"{name}_flat") for name in _SHAPE_COLS],
        "grid_max_ip_rel_780_840": _mean_col(grid, "max_ip_rel_780_840"),
    }
    return detail


def _le(value, bound) -> bool:
    return math.isfinite(float(value)) and float(value) <= float(bound)


def _ge(value, bound) -> bool:
    return math.isfinite(float(value)) and float(value) >= float(bound)


def phase_gate_ok(progress: pd.DataFrame, episodes: pd.DataFrame,
                  stage: str = "a900k") -> tuple[bool, dict]:
    bar = PHASE_GATES[stage]
    detail = phase_detail(progress, episodes)
    checks = {
        "early": _le(detail["early_max"], bar["early_max"]),
        "train_err_ramp": _le(detail["train_err_ramp"], bar["train_err_ramp"])
        and detail["train_err_ramp_not_rising"],
        "train_err_flat": _le(detail["train_err_flat"], bar["train_err_flat"])
        and detail["train_err_flat_not_rising"],
        "table_survived": detail["table_survived"],
        "table_ip_800_900": _ge(detail["table_ip_800_900"], bar["table_ip_800_900"]),
        "table_mae_ramp": _le(detail["table_mae_ramp"], bar["table_mae_ramp"]),
        "table_mae_flat": _le(detail["table_mae_flat"], bar["table_mae_flat"]),
        "grid_survive_ramp": _ge(detail["grid_survive_ramp"], bar["grid_survive_ramp"]),
        "grid_survive_full": _ge(detail["grid_survive_full"], bar["grid_survive_full"]),
        "grid_mae_ramp": _le(detail["grid_mae_ramp"], bar["grid_mae_ramp"]),
        "grid_mae_flat": _le(detail["grid_mae_flat"], bar["grid_mae_flat"]),
        "grid_shape_ramp": all(_le(v, b) for v, b in zip(detail["grid_shape_ramp"], bar["grid_shape_ramp"])),
        "grid_shape_flat": all(_le(v, b) for v, b in zip(detail["grid_shape_flat"], bar["grid_shape_flat"])),
    }
    if stage == "b":
        level = _last_finite(_col(progress, "dina/curriculum_level"))
        forced = _last_finite(_col(progress, "dina/curriculum_forced"))
        vf = _last_finite(_col(progress, "info/learner/default_policy/learner_stats/vf_explained_var"))
        entropy = _col(progress, "info/learner/default_policy/learner_stats/entropy")
        std = entropy.apply(lambda value: action_std_from_entropy(value)
                            if math.isfinite(float(value)) else float("nan"))
        last_std = _last_finite(std)
        detail.update({"level": level, "forced": forced, "vf": vf, "action_std": last_std})
        checks.update({
            "level": _ge(level, B_EXTRA["level"] - 1e-9),
            "forced": _le(forced, B_EXTRA["forced_max"]),
            "vf": math.isfinite(vf) and vf > B_EXTRA["vf_min"],
            "action_std": _ge(last_std, B_EXTRA["std_lo"]) and _le(last_std, B_EXTRA["std_hi"]),
        })
    detail["checks"] = checks
    return bool(all(checks.values())), detail


def a240k_ok(progress: pd.DataFrame, episodes: pd.DataFrame | None = None) -> tuple[bool, dict]:
    length = _last_finite(_col(progress, "env_runners/episode_len_mean"))
    cs = _last_finite(_col(progress, "dina/cs_v_mean"))
    table = _clean_rows(table_rows(episodes)) if episodes is not None else pd.DataFrame()
    ip = _mean_col(table, "ip_800_900")
    if not math.isfinite(ip):
        ip = _last_finite(_col(progress, "dina/eval_ip_800_900"))
    detail = {"episode_len_mean": length, "table_ip_800_900": ip, "cs_v_mean": cs}
    checks = {
        "episode_len": _ge(length, A240K["episode_len_min"]),
        "table_ip_800_900": _ge(ip, A240K["table_ip_800_900_min"]),
        "cs_v_mean": _le(cs, A240K["cs_v_mean_max"]),
    }
    detail["checks"] = checks
    return bool(all(checks.values())), detail


def b_seeds_ok(results: list[bool]) -> tuple[bool, dict]:
    passed = sum(1 for item in results if item)
    return passed >= B_EXTRA["seeds_needed"], {"passed": passed, "seeds": len(results)}


def _full_teacher(args) -> pd.DataFrame | None:
    """Teacher episodes for cont/M3: --teacher-episodes, else TEACHER_FULL_VAL beside --episodes."""
    path = Path(args.teacher_episodes) if args.teacher_episodes else (
        Path(args.episodes).parent / TEACHER_FULL_VAL if args.episodes else None)
    if path is None or not path.is_file():
        return None
    return pd.read_csv(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["m1", "cont", "m2", "m3", "pick",
                                 "a240k", "a900k", "b", "b-seeds"])
    parser.add_argument("--seed-results", default="",
                        help="b-seeds：逗号分隔的各种子 b 判据输出 json")
    parser.add_argument("--progress", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--episodes", default="")
    parser.add_argument("--other-episodes", default="")
    parser.add_argument("--progress-b", default="")
    parser.add_argument("--ref-episodes", default="")
    parser.add_argument("--teacher-episodes", default="")
    parser.add_argument("--target-mode", default="",
                        help="训练目标模式；默认从 --progress 上层的 run_meta.json 读取")
    parser.add_argument("--ref-target-mode", default="",
                        help="参照组训练目标模式；默认从 --reference 上层的 run_meta.json 读取")
    args = parser.parse_args(argv)
    if args.stage == "pick":
        winner = pick_winner(args.progress, args.progress_b, args.episodes, args.other_episodes)
        print(winner)
        return 0
    if args.stage == "b-seeds":
        flags = []
        for path in [item for item in args.seed_results.split(",") if item.strip()]:
            flags.append(bool(json.loads(Path(path).read_text(encoding="utf-8")).get("ok")))
        ok, detail = b_seeds_ok(flags)
        print(json.dumps({"ok": ok, "detail": detail}, ensure_ascii=False))
        return 0 if ok else 1
    progress = load_progress(args.progress) if args.progress else pd.DataFrame()
    episodes = pd.read_csv(args.episodes) if args.episodes else pd.DataFrame()
    if args.stage == "a240k":
        ok, detail = a240k_ok(progress, episodes)
    elif args.stage in ("a900k", "b"):
        ok, detail = phase_gate_ok(progress, episodes, args.stage)
    elif args.stage == "m1":
        reference = load_progress(args.reference) if args.reference else None
        ref_eps = pd.read_csv(args.ref_episodes) if args.ref_episodes else None
        teacher_eps = pd.read_csv(args.teacher_episodes) if args.teacher_episodes else None
        ok, detail = m1_ok(progress, reference, episodes if len(episodes) else None,
                           ref_eps, teacher_eps,
                           target_mode=args.target_mode or run_target_mode(args.progress),
                           ref_target_mode=args.ref_target_mode or run_target_mode(args.reference))
    elif args.stage == "cont":
        ok, detail = continuation_ok(progress, episodes, _full_teacher(args))
    elif args.stage == "m2":
        other = pd.read_csv(args.other_episodes)
        ok, detail = m2_ok(other, episodes)
    else:
        ok, detail = m3_ok(progress, episodes, _full_teacher(args))
    print(json.dumps({"ok": ok, "detail": detail}, ensure_ascii=False, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
