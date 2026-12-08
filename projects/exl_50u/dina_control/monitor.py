# -*- coding: utf-8 -*-
"""Live training figure. Polls progress.csv and never runs inside PPO."""
from __future__ import annotations

import ast
import csv
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
import numpy as np

ACTION_DIM = 6
EVAL_INTERVAL = 10


def eval_interval() -> int:
    """Training-time evaluation period. DINA_EVAL_INTERVAL overrides the default."""
    import os
    raw = os.environ.get("DINA_EVAL_INTERVAL", "").strip()
    if not raw:
        return EVAL_INTERVAL
    return max(int(raw), 1)
# PPO 收到的是百分制得分乘 0.01。监控和判停仍按百分制。
SCORE_PER_REWARD = 100.0
_PERCENT_ALREADY = 500.0
_ENTROPY_AT_UNIT_STD = 0.5 * ACTION_DIM * math.log(2.0 * math.pi * math.e)


def action_std_from_entropy(entropy, action_dim: int = ACTION_DIM) -> float:
    """Equal-variance diagonal Gaussian: H = H(sigma=1) + k * ln(sigma)."""
    try:
        value = float(entropy)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(value):
        return float("nan")
    base = 0.5 * action_dim * math.log(2.0 * math.pi * math.e)
    return math.exp((value - base) / action_dim)


def format_monitor_line(iteration, return_mean, length_mean, entropy,
                        vf_explained_var, steps_per_s, eval_return) -> str:
    length = _finite(length_mean)
    ret = _as_percent(_finite(return_mean))
    per_step = ret / length if length and length > 0 else float("nan")
    std = action_std_from_entropy(entropy)
    if eval_return is None:
        eval_text = "n/a"
    elif not math.isfinite(_finite(eval_return)):
        eval_text = "empty"
    else:
        eval_text = f"{_as_percent(float(eval_return)):.4f}"
    return (
        f"iter={int(iteration)} return_mean={_num(ret)} len_mean={_num(length)} "
        f"per_step={_num(per_step)} entropy={_num(_finite(entropy))} "
        f"action_std={_num(std)} vf_explained_var={_num(_finite(vf_explained_var))} "
        f"steps_per_s={_num(_finite(steps_per_s))} eval_return={eval_text}"
    )


def verdict(iterations, returns, lengths, early_frac, action_std,
            per_step=None, eval_steps=None, curriculum=None) -> str:
    """Judge the last ~10 iterations. One-iteration jitter is not a stop signal."""
    n = len(iterations)
    if n < 4:
        return "样本不足"
    window = slice(max(0, n - 10), n)
    ret = np.asarray(returns[window], dtype=float)
    length = np.asarray(lengths[window], dtype=float)
    early = np.asarray(early_frac[window], dtype=float)
    std = np.asarray(action_std[window], dtype=float)
    reasons = []
    ret_slope = _slope(ret)
    len_slope = _slope(length)
    if math.isfinite(ret_slope) and ret_slope < -20.0:
        reasons.append("回报斜率转负")
    if math.isfinite(len_slope) and len_slope < -0.4:
        reasons.append("长度斜率转负")
    early_slope = _slope(early)
    if math.isfinite(early_slope) and early_slope > 0.01:
        reasons.append("早破裂比例上升")
    recent_std = std[np.isfinite(std)][-3:]
    if recent_std.size and float(np.median(recent_std)) > 0.5:
        reasons.append("动作标准差超过 0.5")
    last_iter = float(np.asarray(iterations, dtype=float)[-1])
    if per_step is not None and last_iter >= 20:
        tail = np.asarray(per_step, dtype=float)[max(0, n - 20):]
        finite_scores = tail[np.isfinite(tail)]
        score_slope = _slope(tail)
        if (finite_scores.size and float(np.median(finite_scores)) < 20.0
                and (not math.isfinite(score_slope) or score_slope <= 0.05)):
            reasons.append("每步得分贴着下限")
    if eval_steps is not None:
        steps = np.asarray(eval_steps, dtype=float).ravel()
        finite_steps = steps[np.isfinite(steps)]
        if finite_steps.size >= 3 and float(np.max(finite_steps[-3:])) < 200.0:
            reasons.append("连续 3 次验证破裂")
    if curriculum is not None:
        levels = np.asarray(curriculum, dtype=float)
        tail = levels[max(0, n - 10):]
        finite = tail[np.isfinite(tail)]
        if finite.size >= 2 and float(np.max(finite) - np.min(finite)) > 1e-6:
            reasons = [item for item in reasons if item not in ("每步得分贴着下限", "早破裂比例上升")]
    if reasons:
        return "变差：" + "，".join(reasons)
    if math.isfinite(ret_slope) and ret_slope > 20.0 and (
            not math.isfinite(len_slope) or len_slope >= -0.1):
        return "变好"
    return "持平"


def watch(run_dir: str | Path, interval_s: float = 20.0, once: bool = False) -> str:
    """Redraw figures/monitor.png whenever progress.csv grows. Returns the verdict."""
    run_dir = Path(run_dir)
    last_rows = -1
    text = "样本不足"
    while True:
        csv_path = _find_progress_csv(run_dir)
        if csv_path is not None:
            rows = _read_csv(csv_path)
            if len(rows) != last_rows and rows:
                text = render(run_dir, rows)
                print(text, flush=True)
                last_rows = len(rows)
        if once:
            return text
        time.sleep(interval_s)


def render(run_dir: str | Path, rows: list[dict] | None = None) -> str:
    run_dir = Path(run_dir)
    if rows is None:
        csv_path = _find_progress_csv(run_dir)
        rows = _read_csv(csv_path) if csv_path is not None else []
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    frame = _frame(rows)
    text = verdict(
        frame["iteration"], frame["return_mean"], frame["length"],
        frame["early_frac"], frame["action_std"], frame["per_step"],
        frame["eval_steps"], frame.get("curriculum"))
    _draw(figures / "monitor.png", frame, text)
    stamp = int(time.time())
    html = (
        "<!DOCTYPE html><meta charset=\"utf-8\">"
        "<meta http-equiv=\"refresh\" content=\"20\">"
        f"<title>DINA monitor</title><p>{text}</p><p>{_english(text)}</p>"
        f"<img src=\"monitor.png?t={stamp}\" style=\"max-width:100%\">\n"
    )
    (figures / "monitor.html").write_text(html, encoding="utf-8")
    return text


def _frame(rows: list[dict]) -> dict:
    iteration = _column(rows, "training_iteration")
    ret = _as_percent_series(_column(rows, "env_runners/episode_return_mean"))
    length = _column(rows, "env_runners/episode_len_mean")
    entropy = _column(rows, "info/learner/default_policy/learner_stats/entropy")
    per_step = np.divide(ret, length, out=np.full_like(ret, np.nan), where=length > 0)
    early = np.array([_early_fraction(row) for row in rows], dtype=float)
    full = np.array([_full_fraction(row) for row in rows], dtype=float)
    std = np.array([action_std_from_entropy(value) for value in entropy], dtype=float)
    eval_return = _as_percent_series(
        _column(rows, "evaluation/env_runners/episode_return_mean"))
    return {
        "iteration": iteration,
        "return_mean": ret,
        "return_max": _as_percent_series(_column(rows, "env_runners/episode_return_max")),
        "return_min": _as_percent_series(_column(rows, "env_runners/episode_return_min")),
        "length": length,
        "early_frac": early,
        "full_frac": full,
        "per_step": per_step,
        "entropy": entropy,
        "action_std": std,
        "kl": _column(rows, "info/learner/default_policy/learner_stats/kl"),
        "vf_var": _column(rows, "info/learner/default_policy/learner_stats/vf_explained_var"),
        "eval_return": eval_return,
        "eval_steps": _column(rows, "evaluation/env_runners/episode_len_mean"),
        "err_ip": _column(rows, "dina/err_ip") * 100.0,
        "err_rmin": _column(rows, "dina/err_rmin") * 100.0,
        "err_rmax": _column(rows, "dina/err_rmax") * 100.0,
        "err_kappa": _column(rows, "dina/err_kappa") * 100.0,
        "steps_per_s": _column(rows, "num_env_steps_sampled_throughput_per_sec"),
        "curriculum": _column(rows, "dina/curriculum_level"),
    }


def _draw(path: Path, frame: dict, text: str) -> None:
    x = frame["iteration"]
    fig, axes = plt.subplots(4, 3, sharex=True, figsize=(14, 13))
    _lines(axes[0, 0], x, {
        "mean": frame["return_mean"],
        "max": frame["return_max"],
        "min": frame["return_min"],
    }, "Episode return")
    _lines(axes[0, 1], x, {"length": frame["length"]}, "Episode length")
    twin = axes[0, 1].twinx()
    twin.plot(x, frame["full_frac"], color="tab:green", alpha=0.8, label="reached 200")
    twin.plot(x, frame["early_frac"], color="tab:red", alpha=0.8, label="died before 80")
    twin.set_ylim(0, 1)
    twin.legend(fontsize=7, loc="lower right")
    _lines(axes[0, 2], x, {"per-step": frame["per_step"]}, "Score per step")
    _lines(axes[1, 0], x, {"entropy": frame["entropy"]}, "Action entropy")
    std_axis = axes[1, 0].twinx()
    std_axis.plot(x, frame["action_std"], color="tab:orange", label="action std")
    std_axis.axhline(0.5, color="tab:orange", linestyle="--", linewidth=0.8)
    std_axis.legend(fontsize=7, loc="upper right")
    _lines(axes[1, 1], x, {"kl": frame["kl"]}, "KL")
    _lines(axes[1, 2], x, {"explained var": frame["vf_var"]}, "Value explained variance")
    _eval_markers(axes[2, 0], x, frame["eval_return"], "Eval return (14795)")
    _lines(axes[2, 1], x, {"steps/s": frame["steps_per_s"]}, "Sample throughput")
    _lines(axes[2, 2], x, {
        "Ip": frame["err_ip"],
        "Rmin": frame["err_rmin"],
        "Rmax": frame["err_rmax"],
        "kappa": frame["err_kappa"],
    }, "Mean |relative error| (%)")
    axes[3, 0].axis("off")
    axes[3, 1].axis("off")
    axes[3, 2].axis("off")
    axes[3, 2].text(0.02, 0.6, "Last ~10 iterations:\n" + _english(text), fontsize=11)
    for ax in axes[2, :]:
        ax.set_xlabel("Training iteration")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


_REASON_EN = {
    "回报斜率转负": "return slope turned down",
    "长度斜率转负": "length slope turned down",
    "早破裂比例上升": "early disruptions rose",
    "动作标准差超过 0.5": "action std above 0.5",
    "每步得分贴着下限": "per-step score stuck near the floor",
    "连续 3 次验证破裂": "three eval episodes in a row disrupted",
}


def _english(text: str) -> str:
    if text.startswith("变差"):
        reasons = text.split("：", 1)[-1].split("，")
        translated = [_REASON_EN.get(reason, reason) for reason in reasons]
        return "worsening: " + "; ".join(translated)
    if text == "变好":
        return "improving"
    if text == "持平":
        return "flat"
    return "not enough samples"


def _lines(ax, x, series, title):
    for name, y in series.items():
        ax.plot(x, y, label=name)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if len(series) > 1:
        ax.legend(fontsize=7)


def _eval_markers(ax, x, y, title):
    """Draw eval points even when non-eval iterations are NaN."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.any():
        ax.plot(x[mask], y[mask], marker="o", linestyle="-", label="eval return")
        ax.legend(fontsize=7)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def _early_fraction(row: dict) -> float:
    lengths = _lengths(row)
    if not lengths:
        return float("nan")
    return sum(1 for value in lengths if value < 80) / len(lengths)


def _full_fraction(row: dict) -> float:
    lengths = _lengths(row)
    if not lengths:
        return float("nan")
    return sum(1 for value in lengths if value >= 200) / len(lengths)


def _lengths(row: dict) -> list:
    raw = row.get("env_runners/hist_stats/episode_lengths", "")
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    return [float(value) for value in parsed]


def _find_progress_csv(run_dir: Path) -> Path | None:
    found = sorted(run_dir.rglob("progress.csv"))
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_size)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _column(rows: list[dict], key: str) -> np.ndarray:
    values = []
    for row in rows:
        raw = row.get(key, "")
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            values.append(np.nan)
    return np.asarray(values, dtype=float)


def _slope(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    if int(mask.sum()) < 4:
        return float("nan")
    x = np.arange(values.size, dtype=float)
    return float(np.polyfit(x[mask], values[mask], 1)[0])


def _as_percent(value: float) -> float:
    """Map a PPO return back to the 0–100 step score, unless it already is."""
    if not math.isfinite(value) or abs(value) > _PERCENT_ALREADY:
        return value
    return value * SCORE_PER_REWARD


def _as_percent_series(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size and float(np.max(np.abs(finite))) > _PERCENT_ALREADY:
        return values
    return values * SCORE_PER_REWARD


def _finite(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number


def _num(value) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.4f}"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Watch a DINA Ray run and refresh monitor.png")
    parser.add_argument("run_dir")
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    watch(args.run_dir, interval_s=args.interval, once=args.once)


if __name__ == "__main__":
    main()
