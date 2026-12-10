"""Plot S1 (it 1080) FGE closed-loop runs: python plot_s1_fge.py <run_dir> [<run_dir> ...] --out fig.png"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager
for _f in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",):
    if Path(_f).exists():
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAMES = ["Ip [kA]", "Rmin [m]", "Rmax [m]", "κ"]
PAIRS = ["CS", "PF1-2", "PF3-4", "PF5-6", "PF7-8", "PF9-10"]
COILS = ["CS"] + [f"PF{i}" for i in range(1, 11)]
LIMIT = np.array([30, 14, 14] + [12] * 8) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", nargs="*")
    args = ap.parse_args()
    labels = args.labels or [Path(r).name for r in args.runs]

    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    for run, label in zip(args.runs, labels):
        z = np.load(Path(run) / "trace.npz")
        raw, tgt = z["raw"], z["target"]
        n = min(len(raw), len(tgt))
        t = np.arange(n)
        for k in range(4):
            ax = axes[0, k]
            scale = 1e-3 if k == 0 else 1.0
            ax.plot(t, raw[:n, k] * scale, label=label)
            ax.plot(t, tgt[:n, k] * scale, "k--", lw=0.8)
            ax.set_title(NAMES[k])
        v, act = z["volts_S"], z["expected_actual"]
        for k in range(4):
            ax = axes[1, k]
            idx = [0, 1, 4, 5][k]
            ax.plot(v[:, idx], label=f"{label} S 指令")
            ax.plot(act[:, idx], ":", label=f"{label} PSM 后实际")
            ax.set_title(f"{PAIRS[idx]} 电压 [V]")
        ratio = raw[:n, 4:15] / LIMIT
        axes[2, 0].plot(ratio[:, 0], label=label)
        axes[2, 0].set_title("CS 电流 / 限流")
        axes[2, 1].plot(np.abs(ratio[:, 1:]).max(1), label=label)
        axes[2, 1].set_title("PF1–PF10 |I|/限流 最大值")
        axes[2, 2].plot(z["a"][:, :6])
        axes[2, 2].set_title("策略输出 a（6 维，[-1,1]）")
        rel = (raw[:n, :4] - tgt[:n]) / tgt[:n]
        axes[2, 3].plot(np.abs(rel).mean(1) * 100, label=label)
        axes[2, 3].set_title("四通道平均 |相对误差| [%]")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("步（1 ms）")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=7)
    fig.suptitle("S 种子 1 第 1080 轮 · hfm_control / FGE 闭环", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(args.out)


if __name__ == "__main__":
    main()
