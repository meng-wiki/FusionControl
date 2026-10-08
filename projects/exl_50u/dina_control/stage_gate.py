"""Exit 0 when a campaign stage meets its bar, otherwise exit 1."""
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


def m1_ok(progress: pd.DataFrame, reference: pd.DataFrame | None,
          episodes: pd.DataFrame | None = None, ref_episodes: pd.DataFrame | None = None,
          teacher_episodes: pd.DataFrame | None = None) -> tuple[bool, dict]:
    """10-iteration gate of round 3 (rl-optimization-plan-v3 section 7.3).

    The reference run (v1 observation, table target, same prior) is mandatory:
    a missing reference fails the gate instead of passing it.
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
    clean = _col(progress, "dina/per_step_clean")
    ref_clean = _last_finite(_col(reference, "dina/per_step_clean"))
    alive, pseudo_mae = _pseudo(episodes)
    ref_alive, ref_mae = _pseudo(ref_episodes)
    teacher_alive, teacher_mae = _pseudo(teacher_episodes)
    detail = {
        "eval_ip_800_900": _last_finite(ip),
        "eval_err_ip": _last_finite(eval_err),
        "err_anchored": _last_finite(err),
        "err_trend_5_10": trend,
        "early_max_last3": float(early.max()) if len(early) else 1.0,
        "clean": _last_finite(clean),
        "ref_clean": ref_clean,
        "pseudo_alive": alive, "pseudo_mae": pseudo_mae,
        "ref_pseudo_mae": ref_mae, "teacher_pseudo_mae": teacher_mae,
        "cs_v_mean": _last_finite(_col(progress, "dina/cs_v_mean")),
    }
    ok = (
        detail["early_max_last3"] <= 0.10
        and math.isfinite(detail["eval_ip_800_900"]) and detail["eval_ip_800_900"] >= 450.0
        and math.isfinite(detail["eval_err_ip"]) and detail["eval_err_ip"] <= 0.08
        and math.isfinite(detail["err_anchored"]) and detail["err_anchored"] <= 0.10
        and math.isfinite(trend) and trend <= 0.0
        and math.isfinite(ref_clean) and detail["clean"] >= ref_clean
        and alive and math.isfinite(pseudo_mae) and pseudo_mae <= 0.12
        and math.isfinite(ref_mae) and pseudo_mae <= ref_mae
        and (not math.isfinite(teacher_mae) or pseudo_mae <= teacher_mae)
    )
    return bool(ok), detail


def continuation_ok(progress: pd.DataFrame, episodes: pd.DataFrame) -> tuple[bool, dict]:
    table = episodes[(episodes["target_mode"] == "table") & (episodes["shot"] == 14795)]
    anchored = episodes[episodes["target_mode"] == "anchored_random"] if len(episodes) else episodes
    scales = pd.to_numeric(anchored["ip_scale"], errors="coerce") if len(anchored) and "ip_scale" in anchored.columns else pd.Series(dtype=float)
    pseudo = anchored[scales.sub(0.8).abs() < 1e-6] if len(scales) else anchored.iloc[0:0]
    table_mae = float(pd.to_numeric(table["mae_ip_rel"], errors="coerce").mean()) if len(table) else 1.0
    pseudo_mae = float(pd.to_numeric(pseudo["mae_ip_rel"], errors="coerce").mean()) if len(pseudo) else 1.0
    pseudo_alive = bool(len(pseudo) and int(pd.to_numeric(pseudo["survived"], errors="coerce").min()) == 1)
    clean = _col(progress, "dina/per_step_clean")
    finite = clean[np_isfinite(clean)]
    rising = bool(len(finite) >= 2 and float(finite.iloc[-1]) > float(finite.iloc[max(0, len(finite) - 5)]))
    early = _col(progress, "dina/early_frac")
    detail = {
        "table_mae": table_mae,
        "pseudo_mae": pseudo_mae,
        "pseudo_alive": pseudo_alive,
        "clean": _last_finite(clean),
        "rising": rising,
        "early": _last_finite(early),
    }
    ok = (
        table_mae <= 0.05 and pseudo_alive and pseudo_mae <= 0.10
        and rising and detail["early"] <= 0.10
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


def m3_ok(progress: pd.DataFrame, episodes: pd.DataFrame) -> tuple[bool, dict]:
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
    last_std = _last_finite(std)
    detail = {
        "level": _last_finite(level),
        "forced": _last_finite(forced),
        "recover": recover,
        "vf": _last_finite(vf),
        "action_std": last_std,
        "pseudo_alive": alive,
    }
    ok = (
        detail["level"] >= 0.75 and detail["forced"] <= 1.0 and recover
        and detail["vf"] > 0.5 and 0.05 <= last_std <= 0.35 and alive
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["m1", "cont", "m2", "m3", "pick"])
    parser.add_argument("--progress", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--episodes", default="")
    parser.add_argument("--other-episodes", default="")
    parser.add_argument("--progress-b", default="")
    parser.add_argument("--ref-episodes", default="")
    parser.add_argument("--teacher-episodes", default="")
    args = parser.parse_args(argv)
    if args.stage == "pick":
        winner = pick_winner(args.progress, args.progress_b, args.episodes, args.other_episodes)
        print(winner)
        return 0
    progress = load_progress(args.progress) if args.progress else pd.DataFrame()
    episodes = pd.read_csv(args.episodes) if args.episodes else pd.DataFrame()
    if args.stage == "m1":
        reference = load_progress(args.reference) if args.reference else None
        ref_eps = pd.read_csv(args.ref_episodes) if args.ref_episodes else None
        teacher_eps = pd.read_csv(args.teacher_episodes) if args.teacher_episodes else None
        ok, detail = m1_ok(progress, reference, episodes if len(episodes) else None,
                           ref_eps, teacher_eps)
    elif args.stage == "cont":
        ok, detail = continuation_ok(progress, episodes)
    elif args.stage == "m2":
        other = pd.read_csv(args.other_episodes)
        ok, detail = m2_ok(other, episodes)
    else:
        ok, detail = m3_ok(progress, episodes)
    print(json.dumps({"ok": ok, "detail": detail}, ensure_ascii=False, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
