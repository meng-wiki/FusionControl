"""Per-iteration training diagnostics written beside the run, drawn outside the trainer.

The callback appends one row to ``<run>/diagnostics/metrics.csv``. A separate
process redraws ``dashboard.png`` and ``health.txt`` so plotting does not
sit on the training step.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

COLUMNS = (
    "iteration", "env_steps", "time_s",
    "return_mean", "len_mean", "per_step",
    "kl", "kl_coeff", "entropy", "explained_var", "policy_loss", "vf_loss", "grad_gnorm",
    "clip_frac", "temporal_coeff", "temporal_penalty", "smooth_penalty",
    "curriculum_level", "early_frac", "early_disrupt", "mid_disrupt", "overlimit",
    "err_ip_ramp", "err_ip_flat", "err_rmin_ramp", "err_rmin_flat",
    "err_rmax_ramp", "err_rmax_flat", "err_kappa_ramp", "err_kappa_flat",
    "err_kappa_flat_two_phase", "err_kappa_flat_table", "err_kappa_flat_table_variant",
    "err_kappa_flat_lo", "err_kappa_flat_mid", "err_kappa_flat_hi",
    "du_rms", "sat_mean",
    "coil_util_max", "std_0", "std_1", "std_2", "std_3", "std_4", "std_5",
    "roll_survive", "roll_score", "roll_kappa",
    "int_ip_mean_flat", "int_ip_sat_flat", "int_pause_flat",
    "flat_wall_frac", "kappa_overshoot", "wall_leave_ms", "wall_leave_disrupt",
    "death_ramp", "death_flat_early", "death_flat_late",
)


def _num(value, default=float("nan")) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def append_row(run_dir, row: dict) -> Path:
    dest = Path(run_dir) / "diagnostics"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "metrics.csv"
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in COLUMNS})
    return path


def _flag(value, ok, warn) -> str:
    number = _num(value)
    if not math.isfinite(number):
        return "na"
    if ok(number):
        return "ok"
    if warn(number):
        return "watch"
    return "bad"


def health_tokens(row: dict) -> list[str]:
    """One token per watched quantity: ok / watch / bad / na."""
    return [
        f"kl={_flag(row.get('kl'), lambda v: 0.003 <= v <= 0.03, lambda v: v <= 0.05)}",
        f"kl_coeff={_flag(row.get('kl_coeff'), lambda v: v <= 1.0, lambda v: v <= 2.0)}",
        f"clip={_flag(row.get('clip_frac'), lambda v: 0.05 <= v <= 0.3, lambda v: v <= 0.45)}",
        f"ev={_flag(row.get('explained_var'), lambda v: v >= 0.8, lambda v: v >= 0.5)}",
        f"early={_flag(row.get('early_frac'), lambda v: v <= 0.10, lambda v: v <= 0.30)}",
        f"over={_flag(row.get('overlimit'), lambda v: v <= 0.05, lambda v: v <= 0.20)}",
    ]


def write_health(run_dir, rows: list[dict]) -> Path:
    dest = Path(run_dir) / "diagnostics" / "health.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        if int(_num(row.get("iteration"), -1)) % 10 != 0:
            continue
        lines.append(
            f"iter={row.get('iteration')} " + " ".join(health_tokens(row))
        )
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest


def _column(rows, key):
    return np.array([_num(row.get(key)) for row in rows], dtype=float)


def draw_dashboard(run_dir, eval_rows: list[dict] | None = None) -> Path | None:
    """3×3 dashboard. Returns the png path, or None when there is nothing to draw."""
    path = Path(run_dir) / "diagnostics" / "metrics.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = _column(rows, "env_steps")
    if not np.isfinite(x).any():
        x = _column(rows, "iteration")
    fig, axes = plt.subplots(4, 3, figsize=(14, 13), sharex=True)
    panels = (
        (axes[0, 0], "Tracking score and return",
         (("per-step score", "per_step"), ("return / 100", "return_mean"))),
        (axes[0, 1], "How episodes end",
         (("early disrupt", "early_disrupt"), ("mid disrupt", "mid_disrupt"),
          ("current limit", "overlimit"), ("early gate", "early_frac"))),
        (axes[0, 2], "Channel error",
         (("Ip ramp", "err_ip_ramp"), ("Ip flat", "err_ip_flat"),
          ("kappa ramp", "err_kappa_ramp"), ("kappa flat", "err_kappa_flat"),
          ("Rmin flat", "err_rmin_flat"), ("Rmax flat", "err_rmax_flat"))),
        (axes[1, 0], "KL and clip fraction",
         (("KL", "kl"), ("clip fraction", "clip_frac"))),
        (axes[1, 1], "Action std",
         tuple((f"std {i}", f"std_{i}") for i in range(6))),
        (axes[1, 2], "Explained variance", (("explained var", "explained_var"),)),
        (axes[2, 0], "Voltage step and saturation",
         (("du rms", "du_rms"), ("sat fraction", "sat_mean"),
          ("temporal penalty", "temporal_penalty"))),
        (axes[2, 1], "Coil current / limit", (("max |I|/limit", "coil_util_max"),)),
        (axes[2, 2], "In-training 4-episode eval", ()),
        (axes[3, 0], "Flat-top Ip integral",
         (("|integral|", "int_ip_mean_flat"), ("at clip", "int_ip_sat_flat"),
          ("paused", "int_pause_flat"))),
        (axes[3, 1], "Wall contact and kappa overshoot",
         (("flat wall fraction", "flat_wall_frac"),
          ("leave then disrupt", "wall_leave_disrupt"),
          ("kappa overshoot", "kappa_overshoot"))),
        (axes[3, 2], "When episodes die",
         (("ramp", "death_ramp"), ("flat 800-1000", "death_flat_early"),
          ("flat after 1000", "death_flat_late"))),
    )
    level = _column(rows, "curriculum_level")
    for ax, title, series in panels[:8] + panels[9:]:
        for name, key in series:
            y = _column(rows, key)
            if key == "return_mean":
                y = y / 100.0
            ax.plot(x, y, label=name)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if series:
            ax.legend(fontsize=7)
        _level_lines(ax, x, level)
    ax = axes[2, 2]
    ax.set_title("In-training 4-episode eval")
    ax.grid(True, alpha=0.3)
    if eval_rows:
        ex = np.array([_num(row.get("env_steps")) for row in eval_rows])
        ax.plot(ex, [_num(row.get("val_survive_full")) for row in eval_rows], label="survive")
        ax.plot(ex, [ _num(row.get("val_mean_step_score")) / 100.0 for row in eval_rows],
                label="score / 100")
        ax.plot(ex, [_num(row.get("val_mae_kappa")) for row in eval_rows], label="kappa MAE")
        ax.legend(fontsize=7)
    for ax in axes[3]:
        ax.set_xlabel("Environment steps")
    fig.tight_layout()
    out = Path(run_dir) / "diagnostics" / "dashboard.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    write_health(run_dir, rows)
    return out


def _level_lines(ax, x, level) -> None:
    if level.size < 2 or not np.isfinite(level).any():
        return
    changed = np.where(np.diff(level) > 1e-6)[0]
    for index in changed:
        ax.axvline(x[index + 1], color="0.5", linewidth=0.6, linestyle="--")


def main():
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Redraw the training dashboard from metrics.csv")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    seen = -1
    while True:
        path = Path(args.run_dir) / "diagnostics" / "metrics.csv"
        count = 0
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                count = max(sum(1 for _ in handle) - 1, 0)
        if count != seen and count > 0:
            eval_rows = _read_eval(Path(args.run_dir))
            draw_dashboard(args.run_dir, eval_rows)
            seen = count
            print(f"dashboard rows={count}", flush=True)
        if args.once:
            return
        if (Path(args.run_dir) / "STOP").is_file() and count == seen:
            return
        time.sleep(float(args.poll_s))


def _read_eval(run_dir: Path) -> list[dict]:
    path = run_dir / "eval_node" / "val_history.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
