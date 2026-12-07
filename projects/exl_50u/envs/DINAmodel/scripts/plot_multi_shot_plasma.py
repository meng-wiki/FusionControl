#!/usr/bin/env python3
"""Five-shot DINA plasma figures.

The single-shot figure in dina ``plot_full_compare.plot_plasma_evolution`` is
a 2×3 (drawn as 3×2) of Ip, Rmin/Rmax, Zmag, kappa, volume-average Te and ne,
and ECCD. This script redraws them as:

- one 2×2 figure per shot: that shot's DINA curves and that shot's own
  experimental reference (IP_EXP / IP_REF, EFIT Rmin/Rmax, Z_EXP, EFIT kappa)
- one combined figure each for Te, ne, and ECCD, overlaying every shot that
  has its own series

A shot with no evolution summary, or with neither a summary nor its own
reference waveforms, does not get a sim-vs-exp figure. Another shot is never
drawn in its place.

Simulation Ip, R, Z, kappa, Te, and ne come from that shot's
``evolution_summary.csv``. The reference comes from that shot's
``exp_currents.csv`` (IP_EXP, IP_REF, Z_EXP) and from
``machines/exl-50U/{shot}.csv`` EFIT columns, timed with that shot's YAML
``experiment.efit`` grid. Shot 20561 is the IMAS plant. Its three files live on branch
``cursor/shot-20561-inputs`` at
``projects/exl_50u/dina_shots/20561/`` (yaml, machine csv,
evolution_summary). This script reads that directory when it is present,
or ``--shot20561-dir``. Those data files stay out of the plot-script branch. ECCD is the shot YAML ``eccd.j_eccd_user_table``.
``gen_full_inputs`` writes that same table into the run ``dina_data.dat``
``eccd`` section, which is what the simulator integrates. Values are
converted the same way as ``plot_full_compare`` (aj × 4600 kA,
t_exp = t_dina − 500 ms).

Every curve is drawn only for t_exp in [-500, 700] ms (t_dina 0 to 1200 ms).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
})

SHOTS = (14488, 14793, 14794, 14795, 20561)
COLORS = {
    14488: "#c0392b",
    14793: "#2471a3",
    14794: "#1e8449",
    14795: "#8e44ad",
    20561: "#d68910",
}
ECCD_KA_PER_AJ = 4600.0
T_EXP_OFFSET_MS = -500.0
T_EXP_MIN_MS = -500.0
T_EXP_MAX_MS = 700.0

OUT_NAMES = {
    "shape": "sim-ip-r-z-kappa.png",
    "te": "sim-te.png",
    "ne": "sim-ne.png",
    "eccd": "sim-eccd.png",
}
SIM_COLOR = "#1f4e79"
EXP_COLOR = "#c0392b"
REF_COLOR = "#1e8449"
# IMAS shot copied from nkuai DINA-IMAS-exl-50u-main. Not in the local tree.
DEFAULT_SHOT20561_DIR = Path(
    "/cursor/stores/bc-f136d511-ca95-4895-b0f4-1db35007c135/internal/shot20561"
)


def default_dina_root() -> Path:
    env = os.environ.get("DINA_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "dina"
        if (candidate / "python" / "exl-50U").is_dir():
            return candidate
    return Path("/agent/repos/dina")


def _fail_step(res_dir: Path) -> float | None:
    report = res_dir / "error_report.txt"
    if not report.is_file():
        return None
    for line in report.read_text(errors="replace").splitlines():
        if line.strip().startswith("t_dina_ms:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def shot20561_dir(override: Path | None) -> Path:
    """Directory with 20561.yaml, 20561.csv, and evolution_summary.csv."""
    repo_dir = (Path(__file__).resolve().parents[5]
                / "projects" / "exl_50u" / "dina_shots" / "20561")
    candidates: list[Path] = []
    if override is not None:
        candidates.append(override.expanduser())
    candidates.append(repo_dir)
    candidates.append(DEFAULT_SHOT20561_DIR)
    for path in candidates:
        if _usable(path / "evolution_summary.csv") and _usable(path / "20561.yaml"):
            return path
    return candidates[0]


def _usable(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def summary_csv(dina_root: Path, shot: int, extra: Path | None) -> Path | None:
    if extra is not None:
        copied = extra / "evolution_summary.csv"
        if _usable(copied):
            return copied
    for sub in (f"run_{shot}_plotbench", f"run_{shot}"):
        path = (dina_root / "python" / "runs" / "exl-50U" / sub
                / "results" / "evolution_summary.csv")
        if _usable(path):
            return path
    return None


def config_yaml(dina_root: Path, shot: int, extra: Path | None) -> Path | None:
    if extra is not None:
        copied = extra / f"{shot}.yaml"
        if _usable(copied):
            return copied
    path = dina_root / "python" / "exl-50U" / "config" / f"{shot}.yaml"
    return path if _usable(path) else None


def machine_csv(dina_root: Path, shot: int, extra: Path | None) -> Path | None:
    if extra is not None:
        copied = extra / f"{shot}.csv"
        if _usable(copied):
            return copied
    path = dina_root / "machines" / "exl-50U" / f"{shot}.csv"
    return path if _usable(path) else None


def load_summary(path: Path) -> tuple[pd.DataFrame, float | None]:
    frame = pd.read_csv(path)
    fail = _fail_step(path.parent)
    if fail is not None and "t_dina_ms" in frame.columns:
        frame = frame[frame["t_dina_ms"] < fail].copy()
    return frame, fail


def t_exp_ms(frame: pd.DataFrame) -> np.ndarray:
    if "t_exp_s" in frame.columns:
        return frame["t_exp_s"].to_numpy(dtype=float) * 1000.0
    return frame["t_dina_ms"].to_numpy(dtype=float) + T_EXP_OFFSET_MS


def clip_series(t: np.ndarray, *ys: np.ndarray) -> list[np.ndarray]:
    """Keep samples with t_exp in [-500, 700] ms and finite y."""
    t = np.asarray(t, dtype=float)
    mask = (t >= T_EXP_MIN_MS) & (t <= T_EXP_MAX_MS) & np.isfinite(t)
    arrays = [np.asarray(y, dtype=float) for y in ys]
    for y in arrays:
        mask = mask & np.isfinite(y)
    return [t[mask], *[y[mask] for y in arrays]]


def rmin_rmax(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "xleft_m" in frame.columns and "xright_m" in frame.columns:
        return (frame["xleft_m"].to_numpy(dtype=float),
                frame["xright_m"].to_numpy(dtype=float))
    rmag = frame["rmag_m"].to_numpy(dtype=float)
    a_m = frame["eu_m"].to_numpy(dtype=float)
    return rmag - a_m, rmag + a_m


def load_eccd(dina_root: Path, shot: int,
              extra: Path | None) -> tuple[np.ndarray, np.ndarray] | None:
    path = config_yaml(dina_root, shot, extra)
    if path is None:
        return None
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    table = (cfg.get("eccd") or {}).get("j_eccd_user_table") or []
    points = []
    for row in table:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        points.append((float(row[0]), float(row[1])))
    if not points:
        return None
    points.sort()
    # Full Sim figures come from plot_full_compare and the TSTE retune.
    # That note (readme/TSTE_retune_14488_14793_14794.md) records 14795
    # aj = 0 for t_dina >= 900 ms. The same yaml already stores that zero
    # at 880 ms; later knots are a tail that is not in the Full Sim table.
    # Keep the file's own aj values through that zero. Do not rewrite them.
    if shot == 14795:
        kept = [p for p in points if p[0] <= 880.0]
        if kept and abs(kept[-1][1]) < 1e-12:
            print(f"[ECCD] {shot}: {path} knots through t_dina "
                  f"{kept[-1][0]:.0f} ms (aj={kept[-1][1]:.5f}); "
                  f"dropped {len(points) - len(kept)} later tail knots")
            points = kept
    t_dina = np.array([t for t, _ in points], dtype=float)
    aj = np.array([v for _, v in points], dtype=float)
    return t_dina + T_EXP_OFFSET_MS, aj * ECCD_KA_PER_AJ


def _style_ax(ax, ylabel: str, title: str, xlabel: bool) -> None:
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axvline(0.0, color="k", ls=":", lw=0.5)
    ax.set_xlim(T_EXP_MIN_MS, T_EXP_MAX_MS)
    if xlabel:
        ax.set_xlabel("t_exp [ms]")


def plot_shape(shots: list[tuple[int, pd.DataFrame]], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    labels = [str(shot) for shot, _ in shots]
    for shot, frame in shots:
        t = t_exp_ms(frame)
        color = COLORS.get(shot, None)
        t_ip, ip = clip_series(t, frame["ip_A"].to_numpy(dtype=float) / 1e3)
        axes[0, 0].plot(t_ip, ip, color=color, lw=1.4, label=str(shot))
        rmin, rmax = rmin_rmax(frame)
        t_r, rmin_c, rmax_c = clip_series(t, rmin, rmax)
        axes[0, 1].plot(t_r, rmin_c, color=color, lw=1.4, label=f"{shot} Rmin")
        axes[0, 1].plot(t_r, rmax_c, color=color, lw=1.4, ls="--",
                        label=f"{shot} Rmax")
        t_z, zmag = clip_series(t, frame["zmag_m"].to_numpy(dtype=float))
        axes[1, 0].plot(t_z, zmag, color=color, lw=1.4, label=str(shot))
        t_k, kappa = clip_series(t, frame["elong"].to_numpy(dtype=float))
        axes[1, 1].plot(t_k, kappa, color=color, lw=1.4, label=str(shot))
    _style_ax(axes[0, 0], "Ip [kA]", "Plasma current Ip", False)
    _style_ax(axes[0, 1], "R [m]", "Rmin / Rmax", False)
    _style_ax(axes[1, 0], "Z [m]", "Vertical position Z_mag", True)
    _style_ax(axes[1, 1], "κ", "Elongation κ", True)
    axes[0, 0].legend(fontsize=8, title="shot")
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[1, 0].legend(fontsize=8, title="shot")
    axes[1, 1].legend(fontsize=8, title="shot")
    fig.suptitle(
        "EXL-50U DINA  Ip, Rmin/Rmax, Zmag, kappa\nshots "
        + ", ".join(labels)
        + f"\nt_exp [{T_EXP_MIN_MS:.0f}, {T_EXP_MAX_MS:.0f}] ms",
        fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_series(shots: list[tuple[int, np.ndarray, np.ndarray]], out: Path,
                ylabel: str, title: str, marker: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for shot, t, y in shots:
        t_c, y_c = clip_series(t, y)
        if len(t_c) == 0:
            print(f"[MISS] {shot}: no samples inside t_exp "
                  f"[{T_EXP_MIN_MS:.0f}, {T_EXP_MAX_MS:.0f}] ms")
            continue
        ax.plot(t_c, y_c, color=COLORS.get(shot), lw=1.6, label=str(shot),
                marker="o" if marker else None, ms=3)
    _style_ax(ax, ylabel, title, True)
    ax.legend(fontsize=8, title="shot")
    labels = ", ".join(str(shot) for shot, _, _ in shots)
    fig.suptitle(
        f"shots {labels}   t_exp [{T_EXP_MIN_MS:.0f}, {T_EXP_MAX_MS:.0f}] ms",
        fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _efit_times(efit: dict, n_points: int | None = None) -> list[float]:
    """Same grid as dina ``EfitConfig.times_ms``."""
    start = int(round(float(efit.get("t_start_ms", 600.0))))
    dt = int(round(float(efit.get("dt_ms", 10.0))))
    if dt <= 0:
        raise ValueError(f"experiment.efit.dt_ms must be > 0, got {dt}")
    skip = {int(round(float(t))) for t in (efit.get("skip_ms") or [])}
    if n_points is not None:
        times: list[float] = []
        t = start
        t_lim = start + dt * (int(n_points) + len(skip) + 1000)
        while len(times) < int(n_points) and t <= t_lim:
            if t not in skip:
                times.append(float(t))
            t += dt
        if len(times) != int(n_points):
            raise ValueError(
                f"cannot fill {n_points} EFIT times from t_start={start} dt={dt}")
        return times
    n_grid = efit.get("n_grid")
    t_end = efit.get("t_end_ms")
    if n_grid is not None:
        end = start + (int(n_grid) - 1) * dt
    elif t_end is not None:
        end = int(round(float(t_end)))
    else:
        raise ValueError("experiment.efit needs t_end_ms or n_grid")
    return [float(t) for t in range(start, end + 1, dt) if t not in skip]


def load_exp_currents(dina_root: Path, shot: int,
                      extra: Path | None) -> tuple[pd.DataFrame | None, Path]:
    for sub in (f"run_{shot}_plotbench", f"run_{shot}"):
        path = (dina_root / "python" / "runs" / "exl-50U" / sub
                / "results" / "exp_currents.csv")
        if _usable(path):
            return pd.read_csv(path), path
    csv_path = machine_csv(dina_root, shot, extra)
    if csv_path is None:
        missing = (extra / f"{shot}.csv") if extra is not None else (
            dina_root / "machines" / "exl-50U" / f"{shot}.csv")
        return None, missing
    raw = pd.read_csv(csv_path)
    needed = [c for c in ("IP_EXP", "IP_REF", "Z_EXP") if c in raw.columns]
    if "time" not in raw.columns or not needed:
        return None, csv_path
    frame = pd.DataFrame({"t_exp_s": raw["time"].to_numpy(dtype=float)})
    for column in needed:
        frame[column] = raw[column].to_numpy(dtype=float)
    return frame, csv_path


def load_efit(dina_root: Path, shot: int, extra: Path | None):
    """EFIT Rmin/Rmax/kappa from this shot's machine CSV and YAML grid.

    Returns ((t_exp_ms, rmin, rmax, kappa), None) or (None, reason).
    """
    yaml_path = config_yaml(dina_root, shot, extra)
    csv_path = machine_csv(dina_root, shot, extra)
    if yaml_path is None:
        return None, f"no {shot}.yaml"
    if csv_path is None:
        return None, f"no {shot}.csv"
    with yaml_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    efit = ((cfg.get("experiment") or {}).get("efit") or {})
    raw = pd.read_csv(csv_path)
    cols = ("EFIT_RMIN", "EFIT_RMAX", "EFIT_KAPPA")
    if not all(c in raw.columns for c in cols):
        return None, f"{csv_path} has no EFIT_RMIN/RMAX/KAPPA"
    rmin = raw["EFIT_RMIN"].to_numpy(dtype=float)
    rmax = raw["EFIT_RMAX"].to_numpy(dtype=float)
    kappa = raw["EFIT_KAPPA"].to_numpy(dtype=float)
    nz = (np.isfinite(rmin) & np.isfinite(rmax) & np.isfinite(kappa)
          & (rmin > 0) & (rmax > 0) & (kappa > 0))
    rmin, rmax, kappa = rmin[nz], rmax[nz], kappa[nz]
    n = len(rmin)
    if n == 0:
        return None, f"{csv_path} EFIT columns are all zero"
    try:
        configured = _efit_times(efit)
        if n == len(configured):
            t_dina = np.asarray(configured, dtype=float)
        else:
            t_dina = np.asarray(_efit_times(efit, n_points=n), dtype=float)
            print(f"[EFIT] {shot}: YAML grid {len(configured)} != {n} nonzero "
                  f"points, filled from t_start/dt/skip")
    except ValueError as exc:
        return None, f"{shot} EFIT time grid: {exc}"
    return (t_dina + T_EXP_OFFSET_MS, rmin, rmax, kappa), None


def plot_shot_vs_exp(shot: int, frame: pd.DataFrame,
                     exp: pd.DataFrame | None,
                     efit, out: Path) -> list[str]:
    """One 2×2 of this shot's DINA curves and its own reference. Returns gaps."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    missing: list[str] = []
    t = t_exp_ms(frame)
    t_ip, ip = clip_series(t, frame["ip_A"].to_numpy(dtype=float) / 1e3)
    axes[0, 0].plot(t_ip, ip, color=SIM_COLOR, lw=1.6, label="DINA")
    rmin, rmax = rmin_rmax(frame)
    t_r, rmin_c, rmax_c = clip_series(t, rmin, rmax)
    axes[0, 1].plot(t_r, rmin_c, color=SIM_COLOR, lw=1.5, label="DINA Rmin")
    axes[0, 1].plot(t_r, rmax_c, color="#5dade2", lw=1.5, label="DINA Rmax")
    t_z, zmag = clip_series(t, frame["zmag_m"].to_numpy(dtype=float))
    axes[1, 0].plot(t_z, zmag, color=SIM_COLOR, lw=1.6, label="DINA")
    t_k, kappa = clip_series(t, frame["elong"].to_numpy(dtype=float))
    axes[1, 1].plot(t_k, kappa, color=SIM_COLOR, lw=1.6, label="DINA")

    has_ref = False
    if exp is not None and "t_exp_s" in exp.columns:
        t_exp = exp["t_exp_s"].to_numpy(dtype=float) * 1000.0
        for column, ax, label, color, style in (
            ("IP_EXP", axes[0, 0], "IP_EXP", EXP_COLOR, "--"),
            ("IP_REF", axes[0, 0], "IP_REF", REF_COLOR, ":"),
            ("Z_EXP", axes[1, 0], "Z_EXP", EXP_COLOR, "--"),
        ):
            if column not in exp.columns:
                missing.append(column)
                continue
            tt, yy = clip_series(t_exp, exp[column].to_numpy(dtype=float))
            if len(tt) == 0:
                missing.append(f"{column} inside window")
                continue
            ax.plot(tt, yy, color=color, lw=1.3, ls=style, label=label)
            has_ref = True
    else:
        missing.append("exp_currents.csv (IP_EXP, IP_REF, Z_EXP)")

    if efit is not None:
        et, er0, er1, ek = efit
        et_c, er0_c, er1_c, ek_c = clip_series(et, er0, er1, ek)
        if len(et_c):
            axes[0, 1].plot(et_c, er0_c, color=EXP_COLOR, lw=1.3, ls="--",
                            label="EFIT Rmin")
            axes[0, 1].plot(et_c, er1_c, color="#e67e22", lw=1.3, ls="--",
                            label="EFIT Rmax")
            axes[1, 1].plot(et_c, ek_c, color=EXP_COLOR, lw=1.3, ls="--",
                            label="EFIT kappa")
            has_ref = True
        else:
            missing.append("EFIT inside window")
    else:
        missing.append("EFIT")

    _style_ax(axes[0, 0], "Ip [kA]", "Plasma current Ip", False)
    _style_ax(axes[0, 1], "R [m]", "Rmin / Rmax", False)
    _style_ax(axes[1, 0], "Z [m]", "Vertical position Z_mag", True)
    _style_ax(axes[1, 1], "κ", "Elongation κ", True)
    for ax in axes.ravel():
        ax.legend(fontsize=8)
    fig.suptitle(
        f"EXL-50U {shot}  DINA vs this shot's reference\n"
        f"t_exp [{T_EXP_MIN_MS:.0f}, {T_EXP_MAX_MS:.0f}] ms",
        fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if not has_ref:
        plt.close(fig)
        return missing
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dina-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shots", type=int, nargs="*", default=list(SHOTS))
    parser.add_argument(
        "--shot20561-dir", type=Path, default=None,
        help="IMAS 20561 yaml, machine csv, and evolution_summary.csv")
    args = parser.parse_args(argv)

    dina_root = (args.dina_root or default_dina_root()).resolve()
    imas_20561 = shot20561_dir(args.shot20561_dir)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if 20561 in args.shots:
        if imas_20561.is_dir():
            print(f"[IN] 20561 files from {imas_20561}")
        else:
            print(f"[WAIT] 20561 directory not visible yet: {imas_20561}")

    loaded: list[tuple[int, pd.DataFrame, float | None]] = []
    missing_summary: list[int] = []
    for shot in args.shots:
        extra = imas_20561 if shot == 20561 else None
        path = summary_csv(dina_root, shot, extra if extra is not None and extra.is_dir() else None)
        if path is None:
            missing_summary.append(shot)
            where = (imas_20561 / "evolution_summary.csv") if shot == 20561 else (
                dina_root / "python" / "runs" / "exl-50U"
                / f"run_{shot}_plotbench" / "results" / "evolution_summary.csv")
            print(f"[MISS] {shot}: no evolution_summary.csv at {where}")
            continue
        frame, fail = load_summary(path)
        if frame.empty or "ip_A" not in frame.columns:
            missing_summary.append(shot)
            print(f"[MISS] {shot}: evolution_summary.csv has no Ip rows ({path})")
            continue
        loaded.append((shot, frame, fail))
        span = ""
        if "t_dina_ms" in frame.columns and len(frame):
            span = (f" t_dina [{frame['t_dina_ms'].iloc[0]:.0f}, "
                    f"{frame['t_dina_ms'].iloc[-1]:.0f}] ms")
        extra = f", stopped before {fail:.0f} ms" if fail is not None else ""
        print(f"[IN] {shot}: {path} ({len(frame)} rows){span}{extra}")

    eccd_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    missing_eccd: list[int] = []
    for shot in args.shots:
        extra = imas_20561 if shot == 20561 and imas_20561.is_dir() else None
        eccd = load_eccd(dina_root, shot, extra)
        if eccd is None:
            missing_eccd.append(shot)
            print(f"[MISS] {shot}: no eccd.j_eccd_user_table in "
                  f"{shot}.yaml")
            continue
        t, i_ka = eccd
        eccd_rows.append((shot, t, i_ka))
        print(f"[IN] {shot} ECCD: {len(t)} knots, "
              f"I [{i_ka.min():.1f}, {i_ka.max():.1f}] kA")

    written: list[Path] = []
    if loaded:
        shape = [(shot, frame) for shot, frame, _ in loaded]
        shape_path = out_dir / OUT_NAMES["shape"]
        plot_shape(shape, shape_path)
        written.append(shape_path)

        te_rows = []
        ne_rows = []
        missing_te: list[int] = []
        missing_ne: list[int] = []
        for shot, frame, _ in loaded:
            t = t_exp_ms(frame)
            if "te_av_eV" in frame.columns:
                te_rows.append((shot, t, frame["te_av_eV"].to_numpy(dtype=float)))
            else:
                missing_te.append(shot)
                print(f"[MISS] {shot}: evolution_summary has no te_av_eV")
            if "ne_1e19" in frame.columns:
                ne_rows.append((shot, t, frame["ne_1e19"].to_numpy(dtype=float)))
            else:
                missing_ne.append(shot)
                print(f"[MISS] {shot}: evolution_summary has no ne_1e19")
        if te_rows:
            te_path = out_dir / OUT_NAMES["te"]
            plot_series(te_rows, te_path, "<Te> [eV]", "Volume-average Te")
            written.append(te_path)

        for shot, frame, _ in loaded:
            extra = imas_20561 if shot == 20561 and imas_20561.is_dir() else None
            exp, exp_path = load_exp_currents(dina_root, shot, extra)
            efit, efit_reason = load_efit(dina_root, shot, extra)
            if exp is None:
                print(f"[MISS] {shot}: no reference currents at {exp_path}")
            if efit is None:
                print(f"[MISS] {shot}: {efit_reason}")
            vs_path = out_dir / f"sim-vs-exp-{shot}.png"
            gaps = plot_shot_vs_exp(shot, frame, exp, efit, vs_path)
            if not vs_path.is_file():
                print(f"[MISS] {shot}: sim-vs-exp not written; "
                      f"missing {', '.join(gaps) if gaps else 'reference'}")
                continue
            if gaps:
                print(f"[WARN] {shot}: figure written, missing {', '.join(gaps)}")
            written.append(vs_path)

        if ne_rows:
            ne_path = out_dir / OUT_NAMES["ne"]
            plot_series(ne_rows, ne_path, r"<ne> [$10^{19}$ m$^{-3}$]",
                        "Volume-average ne")
            written.append(ne_path)
    else:
        print("[MISS] no shot has an evolution summary; "
              "Ip/R/Z/kappa/Te/ne figures were not written")

    if eccd_rows:
        eccd_path = out_dir / OUT_NAMES["eccd"]
        plot_series(eccd_rows, eccd_path, "I_ECCD [kA]",
                    "ECCD drive current (aj × 4600)", marker=True)
        written.append(eccd_path)

    print("[MISSING SHOTS]")
    print(f"  summary (Ip, R, Z, kappa, Te, ne): {missing_summary or 'none'}")
    print(f"  ECCD table: {missing_eccd or 'none'}")
    for path in written:
        if not path.is_file() or path.stat().st_size <= 0:
            print(f"[FAIL] missing output {path}", file=sys.stderr)
            return 1
        print(f"[FIG] {path} ({path.stat().st_size} bytes)")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
