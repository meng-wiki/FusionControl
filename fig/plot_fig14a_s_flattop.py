#!/usr/bin/env python3
"""Figure 14(a): S flattop signed bias, original reference, three bests, through 1140 ms."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

FONT = Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")
BASE = Path("/tmp/s-nkuai/actuator-sat/out/s")
SEEDS = (
    (0, 680, "#1a5276", "种子 0，第 680 轮"),
    (1, 1080, "#117a65", "种子 1，第 1080 轮"),
    (2, 1230, "#6c3483", "种子 2，第 1230 轮"),
)
CHANNELS = (
    ("Ip", r"$I_p$ 误差 (kA)", 1.0),
    ("Rmin", r"$R_{\mathrm{min}}$ 误差 (m)", 1.0),
    ("Rmax", r"$R_{\mathrm{max}}$ 误差 (m)", 1.0),
    ("kappa", r"$\kappa$ 误差", 1.0),
)
T_MIN, T_MAX = 800, 1140


def setup() -> None:
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["WenQuanYi Micro Hei"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
    })


def load_seed(seed: int, iteration: int):
    folder = BASE / f"s{seed}" / f"i{iteration:04d}" / "20561" / "traces" / "nominal"
    files = sorted(folder.glob("*.npz"))
    if len(files) != 27:
        raise SystemExit(f"{folder} 有 {len(files)} 条，不是 27")
    series = []
    for path in files:
        with np.load(path) as data:
            t = np.asarray(data["time_ms"], float)
            row = {"t": t}
            for name, _label, _scale in CHANNELS:
                row[name] = np.asarray(data[name], float) - np.asarray(data[f"{name}_ref"], float)
            if np.any(np.asarray(data["failure"], float) > 0):
                raise SystemExit(f"{path.name} 有失败标志")
            if float(t[-1]) < 1140 - 1e-6:
                raise SystemExit(f"{path.name} 停在 {t[-1]}")
        series.append(row)
    return series


def on_grid(series, name: str, grid: np.ndarray) -> np.ndarray:
    rows = []
    for row in series:
        rows.append(np.interp(grid, row["t"], row[name], left=np.nan, right=np.nan))
    return np.vstack(rows)


def main() -> None:
    setup()
    loaded = {seed: load_seed(seed, iteration) for seed, iteration, _color, _label in SEEDS}
    grid = np.arange(T_MIN, T_MAX + 1, dtype=float)
    fig, axes = plt.subplots(4, 1, figsize=(7.6, 9.2), sharex=True)
    for seed, _iteration, color, label in SEEDS:
        for ax, (name, _ylabel, _scale) in zip(axes, CHANNELS):
            values = on_grid(loaded[seed], name, grid)
            if np.isnan(values).any():
                raise SystemExit(f"种子 {seed} 的 {name} 在 {T_MIN}–{T_MAX} 有空样本")
            mid = np.median(values, axis=0)
            low, high = np.percentile(values, [10, 90], axis=0)
            ax.fill_between(grid, low, high, color=color, alpha=0.18, linewidth=0)
            ax.plot(grid, mid, color=color, lw=1.6, label=label)
    for ax, (_name, ylabel, _scale) in zip(axes, CHANNELS):
        ax.axhline(0, color="#666666", lw=0.4)
        ax.axvline(940, color="#922b21", lw=0.8, ls=":")
        ax.set_ylabel(ylabel)
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.set_xlim(T_MIN, T_MAX)
    axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    axes[-1].set_xlabel("时间 (ms)")
    fig.suptitle(
        "20561 平顶段：S 原参考，三个 best 的测量减参考中位数\n"
        "色带是 10%–90%。每条线 27 条。竖线 940 ms 是训练最晚能到的时刻。窗口到 1140 ms。",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_dir = Path("/tmp/cutoff-1140-git/fig")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "fig14a-s-flattop-20561.png"
    fig.savefig(png, dpi=160)
    fig.savefig(Path("/home/nkuai/thesis/fig") / png.name, dpi=160)
    plt.close(fig)
    print("wrote", png)


if __name__ == "__main__":
    main()
