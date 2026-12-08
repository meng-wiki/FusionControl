"""The twelve diagnostic figures named in the 20561 plan. Axis is environment steps in thousands."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .coil_limits import COIL_NAMES
from .selection import PDV_GATE

_CHANNELS = (("ip", "Ip (kA)"), ("rmin", "Rmin (mm)"), ("rmax", "Rmax (mm)"), ("kappa", "kappa"))
_PAIRS = ("CS", "PF1=2", "PF3=4", "PF5=6", "PF7=8", "PF9=10")


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _col(rows, key) -> np.ndarray:
    out = []
    for row in rows:
        try:
            value = float(row.get(key, "nan"))
        except (TypeError, ValueError):
            value = float("nan")
        out.append(value)
    return np.asarray(out, dtype=float)


def _steps(rows) -> np.ndarray:
    return _col(rows, "env_steps") / 1000.0


def _smooth(values, window: int = 20) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return data
    out = np.full(data.shape, np.nan)
    for index in range(data.size):
        piece = data[max(0, index - window + 1):index + 1]
        piece = piece[np.isfinite(piece)]
        if piece.size:
            out[index] = float(piece.mean())
    return out


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _series(ax, x, rows, key, label, smooth: int = 0):
    y = _col(rows, key)
    ax.plot(x, y, linewidth=0.8, alpha=0.35)
    ax.plot(x, _smooth(y, smooth or 1), linewidth=1.4, label=label)


def plot_scheme(run_dir) -> list[str]:
    run_dir = Path(run_dir)
    rows = _read(run_dir / "diag.csv")
    if not rows:
        return []
    out = run_dir / "figures"
    x = _steps(rows)
    written = []
    written.append(_kl(out / "kl.png", x, rows))
    written.append(_entropy(out / "entropy.png", x, rows))
    written.append(_reward(out / "reward.png", x, rows))
    written.append(_survival(out / "survival.png", x, rows))
    written.append(_tracking(out / "tracking_error.png", x, rows))
    written.append(_coil_margin(out / "coil_margin.png", x, rows))
    written.append(_coil_near(out / "coil_near_limit.png", x, rows))
    written.append(_voltage(out / "voltage_step.png", x, rows))
    written.extend(_validation(out, run_dir))
    written.append(_value(out / "value_fn.png", x, rows))
    return [str(path) for path in written]


def _kl(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    kl = _col(rows, "kl")
    ax.plot(x, kl, color="C0", alpha=0.35, label="KL")
    ax.plot(x, _smooth(kl, 20), color="C0", label="KL, 20-iter mean")
    ax.axhline(0.01, color="0.4", linestyle="--", label="KL target 0.01")
    ax.set_ylabel("KL")
    right = ax.twinx()
    right.plot(x, _col(rows, "cur_kl_coeff"), color="C1", label="KL coeff")
    right.set_ylabel("KL coefficient")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("PPO KL Divergence")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)
    return path


def _entropy(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, _col(rows, "entropy"), color="C0", label="entropy")
    ax.set_ylabel("Entropy")
    right = ax.twinx()
    for index, name in enumerate(_PAIRS):
        right.plot(x, _col(rows, f"action_std_{index}"), linewidth=1.0, label=name)
    right.set_ylabel("Action std")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Policy Entropy and Action Std")
    right.legend(loc="upper right", fontsize=7, ncol=2)
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)
    return path


def _reward(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    mean = _col(rows, "return_mean")
    lo, hi = _col(rows, "return_min"), _col(rows, "return_max")
    ax.plot(x, mean, label="return")
    ax.fill_between(x, lo, hi, alpha=0.2)
    ax.set_ylabel("Episode return")
    right = ax.twinx()
    right.plot(x, _col(rows, "percent_reward"), color="C1", label="per-step reward")
    right.plot(x, _col(rows, "p_coil"), color="C3", label="coil penalty")
    right.set_ylabel("Percent per step")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Episode Return and Per-step Reward")
    ax.legend(loc="upper left", fontsize=8)
    right.legend(loc="upper right", fontsize=8)
    _save(fig, path)
    return path


def _survival(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, _col(rows, "disrupt_rate"), label="disruption")
    ax.plot(x, _col(rows, "coil_limit_rate"), label="coil limit")
    ax.plot(x, _col(rows, "early_disrupt_rate"), label="early disruption")
    ax.set_ylabel("Rate")
    right = ax.twinx()
    right.plot(x, _col(rows, "episode_len_mean"), color="0.3", label="length")
    right.set_ylabel("Episode length")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Survival and Termination")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)
    return path


def _tracking(path, x, rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), _CHANNELS):
        ax.plot(x, _col(rows, f"mae_{key}_ramp"), label="ramp")
        ax.plot(x, _col(rows, f"mae_{key}_flat"), label="flat")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[1, 0].set_xlabel("Environment steps (thousands)")
    axes[1, 1].set_xlabel("Environment steps (thousands)")
    fig.suptitle("Training Tracking Error")
    _save(fig, path)
    return path


def _coil_margin(path, x, rows):
    heat = np.vstack([_col(rows, f"ipf_peak_{index}") for index in range(11)])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    image = ax.imshow(heat, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.05,
                      extent=[float(x[0]) if x.size else 0, float(x[-1]) if x.size else 1, 10.5, -0.5])
    ax.set_yticks(range(11))
    ax.set_yticklabels(COIL_NAMES)
    ax.axhline(7, color="white", linewidth=0.6)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Coil Current Peak / Limit")
    fig.colorbar(image, ax=ax, fraction=0.03)
    _save(fig, path)
    return path


def _coil_near(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    for index, name in enumerate(COIL_NAMES):
        width = 2.2 if name in ("PF7", "PF8") else 1.0
        ax.plot(x, _col(rows, f"ipf_over90_{index}"), linewidth=width, label=name)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Fraction of steps")
    ax.set_title("Steps Above 90% of Coil Limit")
    ax.legend(fontsize=7, ncol=3)
    _save(fig, path)
    return path


def _voltage(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, _col(rows, "p_dv"), color="C0", label="P_dV")
    ax.set_ylabel("P_dV (points / step)")
    right = ax.twinx()
    for index, name in enumerate(_PAIRS):
        right.plot(x, _col(rows, f"dv_mean_{index}"), linewidth=1.0, label=f"{name} mean")
    right.plot(x, _col(rows, "dv_gt1_frac"), color="k", linewidth=1.2, label="x > 1")
    right.set_ylabel("|dV| / s  and  fraction")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Voltage Step Penalty per Step")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)
    return path


def _value(path, x, rows):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(x, _col(rows, "vf_explained_var"))
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Explained variance")
    ax.set_title("Value Function Explained Variance")
    _save(fig, path)
    return path


def _validation(out: Path, run_dir: Path) -> list[Path]:
    history = _read(run_dir / "eval_node" / "val_history.csv")
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4))
    if history:
        x = _col(history, "env_steps") / 1000.0
        ax.plot(x, _col(history, "e4"), "o-", label="e4")
        for key, label in (("rel_ip", "Ip"), ("rel_rmin", "Rmin"), ("rel_rmax", "Rmax"), ("rel_kappa", "kappa")):
            ax.plot(x, _col(history, key), label=label)
        best = _col(history, "best_e4")
        ax.plot(x, best, color="k", linestyle="--", label="best e4")
        rules = [row.get("rule") or "" for row in history]
        for index, rule in enumerate(rules):
            if rule:
                ax.scatter([x[index]], [_col(history, "e4")[index]], marker="x", s=60, label=rule)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Mean relative error")
    ax.set_title("Validation Mean Relative Error (Shot 14795)")
    ax.legend(fontsize=7, ncol=2)
    path = out / "val_score.png"
    _save(fig, path)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    if history:
        x = _col(history, "env_steps") / 1000.0
        ax.plot(x, _col(history, "mae_ip_kA"), label="Ip (kA)")
        ax.plot(x, _col(history, "mae_rmin_mm"), label="Rmin (mm)")
        ax.plot(x, _col(history, "mae_rmax_mm"), label="Rmax (mm)")
        ax.plot(x, _col(history, "mae_kappa"), label="kappa")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("Validation Tracking Error (Shot 14795)")
    ax.legend(fontsize=8)
    path = out / "val_error.png"
    _save(fig, path)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    if history:
        x = _col(history, "env_steps") / 1000.0
        ax.plot(x, _col(history, "p_dv"), "o-", label="fast-eval P_dV")
    ax.axhline(PDV_GATE, color="C3", linestyle="--", label=f"{PDV_GATE:g}-point gate")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("P_dV (points / step)")
    ax.set_title("Voltage Step on Validation (Shot 14795)")
    ax.legend(fontsize=8)
    path = out / "voltage_step_val.png"
    _save(fig, path)
    paths.append(path)
    return paths
