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


def m1_ok(progress: pd.DataFrame, reference: pd.DataFrame | None) -> tuple[bool, dict]:
    ip = _col(progress, "dina/eval_ip_800_900")
    finite_ip = ip[np_isfinite(ip)]
    last_ip = float(finite_ip.iloc[-1]) if len(finite_ip) else float("nan")
    first_ip = float(finite_ip.iloc[0]) if len(finite_ip) else float("nan")
    err = _col(progress, "dina/err_ip_anchored_random")
    err_window = err.iloc[4:10] if len(err) >= 5 else err
    err_window = err_window[np_isfinite(err_window)]
    trend = float(err_window.iloc[-1] - err_window.iloc[0]) if len(err_window) >= 2 else 0.0
    early = _col(progress, "dina/early_frac").tail(3)
    clean = _col(progress, "per_step_clean")
    if not np_isfinite(clean).any():
        clean = _col(progress, "dina/per_step_clean")
    cs = _col(progress, "dina/cs_v_mean")
    ref_clean = float("nan")
    if reference is not None and len(reference):
        ref = _col(reference, "dina/per_step_clean")
        ref_clean = _last_finite(ref)
    last_clean = _last_finite(clean)
    detail = {
        "ip": last_ip,
        "ip_up": bool(math.isfinite(last_ip) and math.isfinite(first_ip) and last_ip > first_ip),
        "err": _last_finite(err),
        "err_down": bool(len(err_window) >= 2 and trend < 0.0),
        "early": float(early.max()) if len(early) else 1.0,
        "cs": _last_finite(cs),
        "clean": last_clean,
        "ref_clean": ref_clean,
    }
    ok = (
        math.isfinite(last_ip) and last_ip >= 400.0 and detail["ip_up"]
        and math.isfinite(detail["err"]) and detail["err"] <= 0.12 and detail["err_down"]
        and detail["early"] <= 0.10
        and math.isfinite(detail["cs"]) and detail["cs"] <= -150.0
        and (not math.isfinite(ref_clean) or last_clean >= ref_clean)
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
        table_mae <= 0.08 and pseudo_alive and pseudo_mae <= 0.10
        and detail["clean"] >= 46.0 and rising and detail["early"] <= 0.10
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


def pick_winner(a_progress: str, b_progress: str) -> str:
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
    args = parser.parse_args(argv)
    if args.stage == "pick":
        winner = pick_winner(args.progress, args.progress_b)
        print(winner)
        return 0
    progress = load_progress(args.progress) if args.progress else pd.DataFrame()
    episodes = pd.read_csv(args.episodes) if args.episodes else pd.DataFrame()
    if args.stage == "m1":
        reference = load_progress(args.reference) if args.reference else None
        ok, detail = m1_ok(progress, reference)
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
