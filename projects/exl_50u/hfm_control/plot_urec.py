"""Plots for one run_s1_fge.py output: tracking / relative error, and actual volts = PSM(UREC) vs S command.

    python projects/exl_50u/hfm_control/plot_urec.py <run_dir with trace.npz> <outdir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from projects.exl_50u.hfm_control.s1_controller import S_ACTION_MAX, S_ACTION_MIN, S_COIL_LIMIT_A, box_normalized  # noqa: E402

PSM = HERE.parent / "envs/HFMmodel/psm_config/fitting_coefficients_v4.mat"
PAIRS = ["CS", "PF1-2", "PF3-4", "PF5-6", "PF7-8", "PF9-10"]
COILS = ["CS"] + [f"PF{i}" for i in range(1, 11)]
CJK_FONT = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
UM = np.array([1500, 231, 231, 173, 173, 173, 173, 348, 348, 348, 348, 80.0])
PAIR_ROWS = [0, 1, 3, 5, 7, 9]
NAMES = ["Ip [kA]", "Rmin [m]", "Rmax [m]", "κ"]
T0_MS = 150.0


def main():
    run, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    if Path(CJK_FONT).exists():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(CJK_FONT)
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    fit = scipy.io.loadmat(PSM)["fit_params"]
    slope, icpt = fit[:, 0], fit[:, 1]
    z = np.load(run / "trace.npz")
    urec12 = z["actions"]
    raw, tgt, v_s, uout7 = z["raw"], z["target"], z["volts_S"], z["uout7"]
    n = min(len(raw), len(tgt), len(urec12))
    t = T0_MS + np.arange(n)
    urec = urec12[:n, PAIR_ROWS]
    v_act = urec * slope[PAIR_ROWS] + icpt[PAIR_ROWS]
    uout = uout7[:n, :6]
    v_s = v_s[:n]

    step_max = np.abs(np.diff(urec12[:n], axis=0)).max(0)
    cap = UM * np.sin(np.deg2rad(7.2))
    bind = np.abs(urec - uout) > 0.5
    rel = (raw[:n, :4] - tgt[:n]) / tgt[:n]
    dv = v_act - v_s
    half = 0.5 * (S_ACTION_MAX - S_ACTION_MIN)

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for k in range(4):
        s = 1e-3 if k == 0 else 1.0
        axes[0, k].plot(t, raw[:n, k] * s, label="实测")
        axes[0, k].plot(t, tgt[:n, k] * s, "k--", lw=1.2, label="目标")
        axes[0, k].set_title(f"{NAMES[k]}：实测 vs 目标")
        axes[1, k].plot(t, rel[:, k] * 100)
        axes[1, k].axhline(0, color="k", lw=0.6)
        axes[1, k].set_title(f"{NAMES[k].split()[0]} 相对误差 (实测−目标)/目标 [%]")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("时间 [ms]")
    axes[0, 0].legend(fontsize=9)
    title = ("S 种子 1 第 1080 轮 · FGE 20440（150→650 ms，ini_20440_150_v4.1，PSM 逆映射，"
             "闭环含 hfm uout_to_urec 7.2°/步，hfm 噪声 6000 A/0.01/0.03/0.03，延迟 3 步，VS 由 PID，偏置 14488@700）")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    f1 = outdir / "s1_urec_tracking.png"
    fig.savefig(f1, dpi=110)

    fig, axes = plt.subplots(3, 4, figsize=(22, 11))
    for j in range(6):
        ax = axes.ravel()[j]
        ax.plot(t, v_s[:, j], lw=1.0, label="S 指令电压 v_S")
        ax.plot(t, v_act[:, j], lw=1.0, label="实际电压 = PSM(UREC)")
        idx = np.where(bind[:, j])[0]
        ax.plot(t[idx], v_act[idx, j], "r.", ms=2.5, label="速率限制生效的步")
        ax.set_title(f"{PAIRS[j]} 电压 [V]（限制生效 {bind[:, j].mean() * 100:.1f}% 步）")
        ax.legend(fontsize=7)
    ax = axes.ravel()[6]
    for j in range(6):
        ax.plot(t, dv[:, j] / half[j] * 100, lw=0.9, label=PAIRS[j])
    ax.set_title("(实际 − S 指令) / 动作半宽 [%]")
    ax.legend(fontsize=7, ncol=3)
    ax = axes.ravel()[7]
    for j in range(6):
        ax.plot(t, box_normalized(v_act[:, j], S_ACTION_MIN[j:j + 1], S_ACTION_MAX[j:j + 1]), lw=0.9, label=PAIRS[j])
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("实际电压（S 盒归一化到 [-1,1]）")
    ax.legend(fontsize=7, ncol=3)
    coil = raw[:n, 4:15] / S_COIL_LIMIT_A
    for r, rng in ((axes.ravel()[8], range(0, 6)), (axes.ravel()[9], range(6, 11))):
        for j in rng:
            r.plot(t, coil[:, j], lw=0.9, label=COILS[j])
        r.set_ylim(-1.05, 1.05)
        r.set_title("线圈电流 / 限流（CS 30 kA，PF1–2 14 kA，其余 12 kA）")
        r.legend(fontsize=7, ncol=3)
    a = np.abs(rel) * 100
    rows = [["全程 150–650", *[f"{x:.2f}" for x in a.mean(0)]],
            ["爬升 150–400", *[f"{x:.2f}" for x in a[:250].mean(0)]],
            ["平顶 400–650", *[f"{x:.2f}" for x in a[250:].mean(0)]],
            ["末 50 步", *[f"{x:.2f}" for x in a[-50:].mean(0)]]]
    ax = axes.ravel()[10]
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["区间", "Ip", "Rmin", "Rmax", "κ"], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.6)
    ax.set_title("平均 |相对误差| [%]")
    vrows = [[PAIRS[j], f"{bind[:, j].mean() * 100:.1f}", f"{np.abs(dv[:, j]).mean():.1f}", f"{np.abs(dv[:, j]).max():.1f}"]
             for j in range(6)]
    ax = axes.ravel()[11]
    ax.axis("off")
    tb = ax.table(cellText=vrows, colLabels=["线圈对", "限制生效%", "|实际−指令| 均值 V", "最大 V"], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.5)
    ax.set_title("速率限制对实际电压的影响")
    for ax in axes.ravel()[:10]:
        ax.grid(alpha=0.3)
        ax.set_xlabel("时间 [ms]")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    f2 = outdir / "s1_urec_voltage_coils.png"
    fig.savefig(f2, dpi=110)

    out = dict(step_max_urec12=step_max.round(2).tolist(), cap_um_sin72=cap.round(2).tolist(),
               rel_err_pct={r[0]: [float(x) for x in r[1:]] for r in rows},
               rate_bind_pct={PAIRS[j]: round(float(bind[:, j].mean() * 100), 1) for j in range(6)},
               dv_mean_V={PAIRS[j]: round(float(np.abs(dv[:, j]).mean()), 2) for j in range(6)},
               dv_max_V={PAIRS[j]: round(float(np.abs(dv[:, j]).max()), 1) for j in range(6)},
               v_act_min=v_act.min(0).round(1).tolist(), v_act_max=v_act.max(0).round(1).tolist(),
               max_coil_ratio=float(np.abs(coil).max().round(3)))
    (outdir / "s1_urec_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f1, f2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
