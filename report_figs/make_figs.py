"""PNG figures for the M1'' group-meeting report.

    python report_figs/make_figs.py --results <results/DINA_RAY>
Traces come from report_figs/collect_traces.py (report_figs/data/).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = {
    "M1''-C (v1 obs, table target, teacher residual)": "m1c_s0_bc8f898f",
    "M1''-T (v2 obs, mixed target, teacher residual)": "m1t_s0_259879e1",
    "M1''-BC (v2 obs, mixed target, BC init)": "m1bc_s0_cf31eb97",
}
COLORS = {"m1c": "tab:blue", "m1t": "tab:red", "m1bc": "tab:green", "teacher": "black"}
VOLTS = ("V_CS", "V_PF12", "V_PF34", "V_PF56", "V_PF78", "V_PF910")


def _progress(results: Path, run: str) -> pd.DataFrame:
    return pd.read_csv(results / run / "checkpoints/tune/trial-0/progress.csv")


def _save(fig, name: str, tight: bool = True) -> Path:
    path = HERE / name
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_training_curves(results: Path) -> Path:
    panels = (
        ("env_runners/episode_return_mean", "Mean episode return (reward units)"),
        ("dina/per_step_clean", "Per-step score w/o terminal penalty (0-100)"),
        ("dina/early_frac", "Early-disruption fraction (-)"),
        ("dina/err_ip_anchored_random", "Ip rel. error, anchored targets (-)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for (label, run), color in zip(RUNS.items(), ("tab:blue", "tab:red", "tab:green")):
        prog = _progress(results, run)
        for ax, (col, title) in zip(axes.flat, panels):
            ax.plot(prog["training_iteration"], pd.to_numeric(prog[col], errors="coerce"),
                    marker="o", ms=3, color=color, label=label)
            ax.set_title(title)
    axes[1, 0].axhline(0.10, color="gray", ls="--", lw=1, label="gate threshold 0.10")
    axes[1, 1].axhline(0.10, color="gray", ls="--", lw=1)
    axes[1, 1].text(0.02, 0.55, "M1''-C trains on table targets only (no anchored episodes)",
                    transform=axes[1, 1].transAxes, fontsize=8, va="top")
    for ax in axes[1]:
        ax.set_xlabel("Training iteration")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("M1'' short training (10 iterations, 32 DINA plants, 6000 steps/iter)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, "01_m1_training_curves.png", tight=False)


def fig_t_validation(data: Path) -> Path:
    tr = pd.read_csv(data / "trace_m1t_table.csv")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    t = tr["time_ms"]
    axes[0].plot(t, tr["Ip"], color="tab:red", label="Ip (M1''-T)")
    axes[0].plot(t, tr["Ip_ref"], color="k", ls="--", label="Ip target (table)")
    axes[0].axvspan(800, 900, color="gold", alpha=0.2, label="800-900 ms gate window")
    axes[0].set_ylabel("Ip (kA)")
    axes[0].legend(fontsize=8)
    for key, ref, label in (("Rmin", "Rmin_ref", "Rmin"), ("Rmax", "Rmax_ref", "Rmax")):
        line, = axes[1].plot(t, tr[key], label=f"{label}")
        axes[1].plot(t, tr[ref], ls="--", color=line.get_color(), label=f"{label} target")
    axes[1].set_ylabel("Radius (m)")
    axes[1].legend(fontsize=8, ncol=2)
    for key in VOLTS:
        axes[2].plot(t, tr[key], label=key.replace("V_", ""))
    axes[2].set_ylabel("Coil voltage command (V)")
    axes[2].set_xlabel("Time (ms)")
    axes[2].legend(fontsize=8, ncol=6)
    for ax in axes:
        ax.grid(alpha=0.3)
    window = tr[(t >= 800) & (t <= 900)]
    fig.suptitle("M1''-T iter 10, validation shot 14795, table target, 200 steps "
                 f"(fixed eval: Ip 800-900 ms = {window["Ip"].mean():.1f} kA)")
    return _save(fig, "02_m1t_validation_ip_and_voltages.png")


def fig_pseudo(data: Path, campaign: Path) -> Path:
    traces = {
        "teacher": ("v1 teacher", data / "trace_teacher_pseudo.csv"),
        "m1c": ("M1''-C", data / "trace_m1c_pseudo.csv"),
        "m1t": ("M1''-T", data / "trace_m1t_pseudo.csv"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    target_drawn = False
    for key, (label, path) in traces.items():
        tr = pd.read_csv(path)
        end = tr["time_ms"].iloc[-1]
        disrupted = bool(tr["failure"].astype(str).str.lower().eq("true").iloc[-1])
        tag = f"disrupt {end:.0f} ms" if disrupted else "survived"
        axes[0].plot(tr["time_ms"], tr["Ip"], color=COLORS[key], label=f"{label} ({tag})")
        if disrupted:
            axes[0].axvline(end, color=COLORS[key], ls=":", lw=1)
        if not target_drawn:
            axes[0].plot(tr["time_ms"], tr["Ip_ref"], color="gray", ls="--",
                         label="Ip target (anchored, s=0.8 -> 400 kA)")
            target_drawn = True
        axes[1].plot(tr["time_ms"], 100 * (tr["Ip"] - tr["Ip_ref"]).abs() / tr["Ip_ref"].abs(),
                     color=COLORS[key], label=label)
    axes[0].set_ylabel("Ip (kA)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("|Ip - target| / target (%)")
    axes[1].set_xlabel("Time (ms)")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    summary = []
    for name in ("teacher_val", "m1c_val", "m1t_val"):
        frame = pd.read_csv(campaign / f"{name}.csv")
        row = frame[frame["target_mode"] == "anchored_random"].iloc[0]
        summary.append(f"{name.split('_')[0]}: {row['disrupt_ms']:.0f} ms, MAE {row['mae_ip_rel']:.3f}")
    fig.suptitle("Pseudo-test 14795, anchored s=0.8, start 700 ms, 200 steps\n"
                 "campaign val.csv: " + "; ".join(summary), fontsize=10)
    return _save(fig, "03_pseudo_test_ip_vs_teacher.png")


def fig_cont(results: Path) -> Path:
    prog_t = _progress(results, "m1t_s0_259879e1")
    prog_c = _progress(results, "m1cont_s0_259879e1")
    offset = int(prog_t["training_iteration"].max())
    panels = (
        ("dina/per_step_clean", "Per-step score w/o terminal penalty (0-100)"),
        ("dina/early_frac", "Early-disruption fraction (-)"),
        ("dina/err_ip_anchored_random", "Ip rel. error, anchored targets (-)"),
        ("env_runners/episode_len_mean", "Mean episode length (steps)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(prog_t["training_iteration"], pd.to_numeric(prog_t[col], errors="coerce"),
                marker="o", ms=3, color="tab:red", label="M1''-T (iter 1-10)")
        ax.plot(prog_c["training_iteration"] + offset, pd.to_numeric(prog_c[col], errors="coerce"),
                marker="o", ms=3, color="tab:purple", label="continuation (iter 11-30)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Training iteration")
    axes[0, 0].legend(fontsize=8)
    done = int(prog_c["training_iteration"].max())
    fig.suptitle(f"Continuation of M1''-T to 30 iterations (in progress: {done}/20 done)")
    return _save(fig, "04_continuation_curves.png")


SUMMARY_COLS = (
    "training_iteration", "time_total_s", "env_runners/episode_return_mean",
    "env_runners/episode_len_mean", "dina/per_step_clean", "dina/early_frac",
    "dina/err_ip_anchored_random", "dina/eval_ip_800_900", "dina/eval_err_ip",
    "dina/curriculum_level",
)


def export_progress_summaries(results: Path) -> list[Path]:
    """Columns of every progress.csv used in the figures, for the report appendix."""
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    sources = {
        "m1c": results / "m1c_s0_bc8f898f/checkpoints/tune/trial-0/progress.csv",
        "m1t": results / "m1t_s0_259879e1/checkpoints/tune/trial-0/progress.csv",
        "m1t_fixed_eval": results / "m1t_s0_259879e1/progress_fixed_eval.csv",
        "m1bc": results / "m1bc_s0_cf31eb97/checkpoints/tune/trial-0/progress.csv",
        "m1cont": results / "m1cont_s0_259879e1/checkpoints/tune/trial-0/progress.csv",
    }
    paths = []
    for name, src in sources.items():
        frame = pd.read_csv(src)
        cols = [col for col in SUMMARY_COLS if col in frame.columns]
        path = data / f"progress_summary_{name}.csv"
        frame[cols].to_csv(path, index=False)
        paths.append(path)
    return paths


def fig_gate_point(results: Path, campaign: Path) -> Path:
    import json

    regate = {
        "m1t": json.loads((campaign / "m1t_regate.json").read_text())["ok"],
        "m1bc": json.loads((campaign / "m1bc_regate.json").read_text())["ok"],
    }
    series = {
        "m1c": ("M1''-C (reference)", _progress(results, "m1c_s0_bc8f898f"), None),
        "m1t": ("M1''-T", _progress(results, "m1t_s0_259879e1"), regate["m1t"]),
        "m1bc": ("M1''-BC", _progress(results, "m1bc_s0_cf31eb97"), regate["m1bc"]),
    }
    cont = _progress(results, "m1cont_s0_259879e1")
    panels = (
        ("env_runners/episode_len_mean", "Mean episode length (steps, max 200)", None),
        ("dina/early_frac", "Early-disruption fraction (-)", 0.10),
        ("dina/err_ip_anchored_random", "Ip rel. error on anchored targets (-)", 0.10),
    )
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for ax, (col, title, threshold) in zip(axes, panels):
        for key, (label, prog, ok) in series.items():
            if ok is not None:
                label = f"{label} - gate at iter 10: {'PASS' if ok else 'FAIL'}"
            ax.plot(prog["training_iteration"], pd.to_numeric(prog[col], errors="coerce"),
                    marker="o", ms=3, color=COLORS[key], label=label)
        ax.plot(cont["training_iteration"] + 10, pd.to_numeric(cont[col], errors="coerce"),
                marker="o", ms=3, color="tab:purple", label="M1''-T continuation (iter 11-30)")
        if threshold is not None:
            ax.axhline(threshold, color="gray", ls="--", lw=1, label=f"gate threshold {threshold}")
        ax.axvline(10, color="k", ls=":", lw=1.2)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].text(10.2, 0.04, "M1'' gate (iter 10)", transform=axes[0].get_xaxis_transform(),
                 fontsize=8)
    axes[-1].set_xlabel("Training iteration")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("M1'' C / T / BC training curves with the iteration-10 gate "
                 f"(continuation {int(cont['training_iteration'].max())}/20 done)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, "05_m1_curves_gate_point.png", tight=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    data = HERE / "data"
    paths = [fig_training_curves(results), fig_cont(results),
             fig_gate_point(results, results / "campaign_v3")]
    paths += export_progress_summaries(results)
    if (data / "trace_m1t_table.csv").is_file():
        paths.append(fig_t_validation(data))
    if (data / "trace_teacher_pseudo.csv").is_file():
        paths.append(fig_pseudo(data, results / "campaign_v3"))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
