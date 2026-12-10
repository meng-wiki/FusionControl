"""Plots for one run_s1_fge.py output: tracking / relative error, and actual volts = PSM(UREC) vs S command.

    python projects/exl_50u/hfm_control/plot_urec.py <run_dir with trace.npz> <outdir>

All text is English in Times New Roman. If the font is not installed system-wide, point
TNR_FONT_DIR at a directory holding the Times New Roman .ttf files (e.g. extracted from
the Microsoft core fonts times32.exe); the script stops if the font cannot be found.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from projects.exl_50u.hfm_control.s1_controller import S_ACTION_MAX, S_ACTION_MIN, S_COIL_LIMIT_A, box_normalized  # noqa: E402

PSM = HERE.parent / "envs/HFMmodel/psm_config/fitting_coefficients_v4.mat"
PAIRS = ["CS", "PF1-2", "PF3-4", "PF5-6", "PF7-8", "PF9-10"]
COILS = ["CS"] + [f"PF{i}" for i in range(1, 11)]
UM = np.array([1500, 231, 231, 173, 173, 173, 173, 348, 348, 348, 348, 80.0])
PAIR_ROWS = [0, 1, 3, 5, 7, 9]
NAMES = ["Ip [kA]", "Rmin [m]", "Rmax [m]", "κ"]
T0_MS = 150.0
FONT = "Times New Roman"


def use_times_new_roman():
    font_dir = os.environ.get("TNR_FONT_DIR")
    if font_dir:
        for f in sorted(Path(font_dir).iterdir()):
            if f.suffix.lower() == ".ttf":
                font_manager.fontManager.addfont(str(f))
    try:
        font_manager.findfont(FONT, fallback_to_default=False)
    except ValueError:
        sys.exit(f"{FONT} not found; install it or set TNR_FONT_DIR to a directory with its .ttf files")
    plt.rcParams.update({"font.family": "serif", "font.serif": [FONT], "mathtext.fontset": "custom",
                         "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
                         "axes.unicode_minus": True})


def main():
    run, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    use_times_new_roman()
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
    title = ("S seed 1, iteration 1080 · FGE 20440 (150–650 ms, ini_20440_150_v4.1) · inverse PSM · "
             "hfm uout_to_urec 7.2°/step in loop · hfm noise 6000 A / 0.01 m / 0.03 m / 0.03, 3-step delay · "
             "VS by FGE PID · bias 14488 @ 700 ms")

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for k in range(4):
        s = 1e-3 if k == 0 else 1.0
        axes[0, k].plot(t, raw[:n, k] * s, label="measured")
        axes[0, k].plot(t, tgt[:n, k] * s, "k--", lw=1.2, label="target")
        axes[0, k].set_title(f"{NAMES[k]}: measured vs target")
        axes[0, k].set_ylabel(NAMES[k])
        axes[1, k].plot(t, rel[:, k] * 100)
        axes[1, k].axhline(0, color="k", lw=0.6)
        axes[1, k].set_title(f"{NAMES[k].split()[0]} relative error (measured − target) / target")
        axes[1, k].set_ylabel("relative error [%]")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("time [ms]")
    axes[0, 0].legend(fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    f1 = outdir / "s1_urec_tracking.png"
    fig.savefig(f1, dpi=110)

    fig, axes = plt.subplots(3, 4, figsize=(22, 11))
    for j in range(6):
        ax = axes.ravel()[j]
        ax.plot(t, v_s[:, j], lw=1.0, label="S command v_S")
        ax.plot(t, v_act[:, j], lw=1.0, label="actual = PSM(UREC)")
        idx = np.where(bind[:, j])[0]
        ax.plot(t[idx], v_act[idx, j], "r.", ms=2.5, label="rate limit active")
        ax.set_title(f"{PAIRS[j]} voltage (rate limit active in {bind[:, j].mean() * 100:.1f}% of steps)")
        ax.set_ylabel("voltage [V]")
        ax.legend(fontsize=8)
    ax = axes.ravel()[6]
    for j in range(6):
        ax.plot(t, dv[:, j] / half[j] * 100, lw=0.9, label=PAIRS[j])
    ax.set_title("(actual − S command) / action half-range")
    ax.set_ylabel("[%]")
    ax.legend(fontsize=8, ncol=3)
    ax = axes.ravel()[7]
    for j in range(6):
        ax.plot(t, box_normalized(v_act[:, j], S_ACTION_MIN[j:j + 1], S_ACTION_MAX[j:j + 1]), lw=0.9, label=PAIRS[j])
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("actual voltage, S box-normalized to [−1, 1]")
    ax.set_ylabel("normalized voltage")
    ax.legend(fontsize=8, ncol=3)
    coil = raw[:n, 4:15] / S_COIL_LIMIT_A
    for r, rng in ((axes.ravel()[8], range(0, 6)), (axes.ravel()[9], range(6, 11))):
        for j in rng:
            r.plot(t, coil[:, j], lw=0.9, label=COILS[j])
        r.set_ylim(-1.05, 1.05)
        r.set_title("coil current / limit (CS 30 kA, PF1–2 14 kA, others 12 kA)")
        r.set_ylabel("I / I_limit")
        r.legend(fontsize=8, ncol=3)
    a = np.abs(rel) * 100
    rows = [["full 150–650 ms", *[f"{x:.2f}" for x in a.mean(0)]],
            ["ramp 150–400 ms", *[f"{x:.2f}" for x in a[:250].mean(0)]],
            ["flat-top 400–650 ms", *[f"{x:.2f}" for x in a[250:].mean(0)]],
            ["last 50 steps", *[f"{x:.2f}" for x in a[-50:].mean(0)]]]
    ax = axes.ravel()[10]
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["interval", "Ip", "Rmin", "Rmax", "κ"], loc="center", cellLoc="center",
                  colWidths=[0.40, 0.15, 0.15, 0.15, 0.15])
    tb.auto_set_font_size(False)
    tb.set_fontsize(11)
    tb.scale(1, 1.6)
    ax.set_title("mean |relative error| [%]")
    vrows = [[PAIRS[j], f"{bind[:, j].mean() * 100:.1f}", f"{np.abs(dv[:, j]).mean():.1f}", f"{np.abs(dv[:, j]).max():.1f}"]
             for j in range(6)]
    ax = axes.ravel()[11]
    ax.axis("off")
    tb = ax.table(cellText=vrows, colLabels=["pair", "active [%]", "mean |Δv| [V]", "max |Δv| [V]"],
                  loc="center", cellLoc="center", colWidths=[0.19, 0.25, 0.28, 0.28])
    tb.auto_set_font_size(False)
    tb.set_fontsize(11)
    tb.scale(1, 1.5)
    ax.set_title("rate limit: share of steps active, Δv = actual − S command")
    for ax in axes.ravel()[:10]:
        ax.grid(alpha=0.3)
        ax.set_xlabel("time [ms]")
    fig.suptitle(title, fontsize=12)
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
