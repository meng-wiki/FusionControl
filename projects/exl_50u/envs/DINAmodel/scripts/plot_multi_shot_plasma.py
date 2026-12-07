#!/usr/bin/env python3
"""Five-shot DINA plasma figures.

The single-shot figure in dina ``plot_full_compare.plot_plasma_evolution`` is
a 2×3 (drawn as 3×2) of Ip, Rmin/Rmax, Zmag, kappa, volume-average Te and ne,
and ECCD. This script keeps those quantities and redraws them as:

- one 2×2 figure with Ip, Rmin and Rmax, Zmag, kappa
- one figure each for Te, ne, and ECCD

Every panel overlays the shots that actually have data. A missing shot is
reported and left off the curves. Another shot is never drawn in its place.

Ip, R, Z, kappa, Te, and ne come from that shot's ``evolution_summary.csv``.
ECCD is the shot YAML ``eccd.j_eccd_user_table``, converted the same way as
``plot_full_compare`` (aj × 4600 kA, t_exp = t_dina − 500 ms).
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

OUT_NAMES = {
    "shape": "sim-ip-r-z-kappa.png",
    "te": "sim-te.png",
    "ne": "sim-ne.png",
    "eccd": "sim-eccd.png",
}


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


def summary_csv(dina_root: Path, shot: int) -> Path | None:
    res = (dina_root / "python" / "runs" / "exl-50U"
           / f"run_{shot}_plotbench" / "results")
    path = res / "evolution_summary.csv"
    if path.is_file() and path.stat().st_size > 0:
        return path
    return None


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


def rmin_rmax(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "xleft_m" in frame.columns and "xright_m" in frame.columns:
        return (frame["xleft_m"].to_numpy(dtype=float),
                frame["xright_m"].to_numpy(dtype=float))
    rmag = frame["rmag_m"].to_numpy(dtype=float)
    a_m = frame["eu_m"].to_numpy(dtype=float)
    return rmag - a_m, rmag + a_m


def load_eccd(dina_root: Path, shot: int) -> tuple[np.ndarray, np.ndarray] | None:
    path = dina_root / "python" / "exl-50U" / "config" / f"{shot}.yaml"
    if not path.is_file():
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
    t_dina = np.array([t for t, _ in points], dtype=float)
    aj = np.array([v for _, v in points], dtype=float)
    return t_dina + T_EXP_OFFSET_MS, aj * ECCD_KA_PER_AJ


def _style_ax(ax, ylabel: str, title: str, xlabel: bool) -> None:
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.axvline(0.0, color="k", ls=":", lw=0.5)
    if xlabel:
        ax.set_xlabel("t_exp [ms]")


def plot_shape(shots: list[tuple[int, pd.DataFrame]], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    labels = [str(shot) for shot, _ in shots]
    for shot, frame in shots:
        t = t_exp_ms(frame)
        color = COLORS.get(shot, None)
        axes[0, 0].plot(t, frame["ip_A"].to_numpy(dtype=float) / 1e3,
                        color=color, lw=1.4, label=str(shot))
        rmin, rmax = rmin_rmax(frame)
        axes[0, 1].plot(t, rmin, color=color, lw=1.4, label=f"{shot} Rmin")
        axes[0, 1].plot(t, rmax, color=color, lw=1.4, ls="--", label=f"{shot} Rmax")
        axes[1, 0].plot(t, frame["zmag_m"].to_numpy(dtype=float),
                        color=color, lw=1.4, label=str(shot))
        axes[1, 1].plot(t, frame["elong"].to_numpy(dtype=float),
                        color=color, lw=1.4, label=str(shot))
    _style_ax(axes[0, 0], "Ip [kA]", "Plasma current Ip", False)
    _style_ax(axes[0, 1], "R [m]", "Rmin / Rmax", False)
    _style_ax(axes[1, 0], "Z [m]", "Vertical position Z_mag", True)
    _style_ax(axes[1, 1], "κ", "Elongation κ", True)
    axes[0, 0].legend(fontsize=8, title="shot")
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[1, 0].legend(fontsize=8, title="shot")
    axes[1, 1].legend(fontsize=8, title="shot")
    fig.suptitle(
        "EXL-50U DINA  Ip, Rmin/Rmax, Zmag, kappa\nshots " + ", ".join(labels),
        fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_series(shots: list[tuple[int, np.ndarray, np.ndarray]], out: Path,
                ylabel: str, title: str, marker: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for shot, t, y in shots:
        ax.plot(t, y, color=COLORS.get(shot), lw=1.6, label=str(shot),
                marker="o" if marker else None, ms=3)
    _style_ax(ax, ylabel, title, True)
    ax.legend(fontsize=8, title="shot")
    labels = ", ".join(str(shot) for shot, _, _ in shots)
    fig.suptitle(f"shots {labels}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dina-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shots", type=int, nargs="*", default=list(SHOTS))
    args = parser.parse_args(argv)

    dina_root = (args.dina_root or default_dina_root()).resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: list[tuple[int, pd.DataFrame, float | None]] = []
    missing_summary: list[int] = []
    for shot in args.shots:
        path = summary_csv(dina_root, shot)
        if path is None:
            missing_summary.append(shot)
            print(f"[MISS] {shot}: no evolution_summary.csv "
                  f"under {dina_root}/python/runs/exl-50U/run_{shot}_plotbench/results")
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
        eccd = load_eccd(dina_root, shot)
        if eccd is None:
            missing_eccd.append(shot)
            print(f"[MISS] {shot}: no eccd.j_eccd_user_table in "
                  f"{dina_root}/python/exl-50U/config/{shot}.yaml")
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
