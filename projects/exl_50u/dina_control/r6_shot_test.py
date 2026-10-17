"""Closed-loop tests of one checkpoint on shots 14795 and 14079.

4 ms observation delay. Shot 14795 follows the 500 kA table: one noise-free
episode (seed 0) and noisy seeds 1 and 2. Shot 14079 follows the 400 kA
table: seed 0 plus ten noise seeds. Figures are in English and include the
four channel errors, the six voltages, and the coil currents.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate_suite import (
    CUTOFF_MS,
    _action_fn,
    _endpoint,
    _roll_episode,
    _sim_config,
    suite_episodes,
    summarize_episode,
    write_episodes,
)
from .references import T_FLAT_MS

_ERROR_CHANNELS = (
    ("Ip", "Ip_ref", "Ip error (kA)"),
    ("Rmin", "Rmin_ref", "Rmin error (m)"),
    ("Rmax", "Rmax_ref", "Rmax error (m)"),
    ("kappa", "kappa_ref", "kappa error"),
)
_TRACK_CHANNELS = (
    ("Ip", "Ip_ref", "Ip (kA)"),
    ("Rmin", "Rmin_ref", "Rmin (m)"),
    ("Rmax", "Rmax_ref", "Rmax (m)"),
    ("kappa", "kappa_ref", "kappa"),
)
_VOLTAGE_CHANNELS = (
    ("V_CS", "CS voltage (V)"),
    ("V_PF12", "PF1/PF2 voltage (V)"),
    ("V_PF34", "PF3/PF4 voltage (V)"),
    ("V_PF56", "PF5/PF6 voltage (V)"),
    ("V_PF78", "PF7/PF8 voltage (V)"),
    ("V_PF910", "PF9/PF10 voltage (V)"),
)
_COIL_CHANNELS = tuple(
    (f"I_PF{index}", label) for index, label in enumerate((
        "CS current (kA)", "PF1 current (kA)", "PF2 current (kA)",
        "PF3 current (kA)", "PF4 current (kA)", "PF5 current (kA)",
        "PF6 current (kA)", "PF7 current (kA)", "PF8 current (kA)",
        "PF9 current (kA)", "PF10 current (kA)",
    ))
)
NOISE_SEEDS_14795 = (1, 2)
NOISE_SEEDS_14079 = tuple(range(1, 11))


def _column(rows, key: str) -> np.ndarray:
    values = []
    for row in rows:
        try:
            values.append(float(row.get(key)))
        except (TypeError, ValueError):
            values.append(np.nan)
    return np.asarray(values, dtype=float)


def episode_stats(rows) -> dict:
    """Physical summaries used in the shot-test report."""
    time_ms = _column(rows, "time_ms")
    ip = _column(rows, "Ip")
    kappa = _column(rows, "kappa")
    ramp = np.isfinite(time_ms) & (time_ms < T_FLAT_MS)
    window = np.isfinite(time_ms) & (time_ms >= T_FLAT_MS) & (time_ms <= 1100.0)
    flat = np.isfinite(time_ms) & (time_ms >= T_FLAT_MS) & (time_ms <= CUTOFF_MS)

    def _mean(mask, values):
        chosen = values[mask & np.isfinite(values)]
        return float(chosen.mean()) if chosen.size else float("nan")

    def _max(mask, values):
        chosen = values[mask & np.isfinite(values)]
        return float(chosen.max()) if chosen.size else float("nan")

    return {
        "kappa_max_ramp": _max(ramp, kappa),
        "kappa_mean_800_1100": _mean(window, kappa),
        "kappa_mean_flat": _mean(flat, kappa),
        "ip_mean_flat_kA": _mean(flat, ip),
    }


def plot_series(path: Path, rows, channels, title: str, scale: float = 1.0) -> Path:
    """Stacked time series. scale converts the stored unit (coil current is A)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    time_s = _column(rows, "time_ms") / 1000.0
    fig, axes = plt.subplots(len(channels), 1, figsize=(8, 1.6 * len(channels) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (key, ylabel) in zip(axes, channels):
        ax.plot(time_s, _column(rows, key) * scale, color="C0")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_channels(path: Path, rows, channels, title: str, error: bool) -> Path:
    """Four stacked panels. error=True plots measurement minus target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    time_s = _column(rows, "time_ms") / 1000.0
    fig, axes = plt.subplots(len(channels), 1, figsize=(8, 8.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (meas_key, ref_key, ylabel) in zip(axes, channels):
        meas = _column(rows, meas_key)
        ref = _column(rows, ref_key)
        if error:
            ax.plot(time_s, meas - ref, label="measurement - target", color="C0")
            ax.axhline(0.0, color="0.4", linewidth=0.8, linestyle="--", label="zero")
        else:
            ax.plot(time_s, meas, label="measurement", color="C0")
            ax.plot(time_s, ref, label="target", color="C1", linestyle="--")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def roll_one(cfg, spec: dict, seed: int, endpoint, action_fn, split: str) -> tuple[dict, list]:
    """One suite episode. Returns the summary row and the step trace."""
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    use_host, use_port = _endpoint(endpoint)
    steps = int(spec.get("max_steps", 200))
    sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
    sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]), host=use_host)
    simulator = DinaSimulator(name=f"DINA_{split}_{spec['shot']}", config=sim_cfg)
    try:
        trace = _roll_episode(simulator, action_fn, steps)
    finally:
        engine = sim_cfg.get("engine")
        if hasattr(engine, "close"):
            try:
                engine.close()
            except Exception:
                pass
    summary = summarize_episode(trace, max_steps=steps,
                                cutoff_ms=float(sim_cfg.get("cutoff_ms") or CUTOFF_MS))
    shape = spec.get("shape_flat")
    summary.update({
        "split": split,
        "shot": int(spec["shot"]),
        "target_mode": spec.get("target_mode", ""),
        "ip_flat_kA": spec.get("ip_flat_kA"),
        "shape_flat": "" if shape is None else "/".join(f"{v:g}" for v in shape),
        "apply_noise": bool(spec.get("apply_noise", False)),
        "start_ms": int(spec.get("start_ms", 700)),
        "eval_seed": int(seed),
        "max_steps": steps,
    })
    summary.update(episode_stats(trace))
    return summary, trace


def _shot_jobs(cfg) -> list[tuple]:
    """14795 keeps two noise seeds. 14079 runs ten noise seeds plus the clean one."""
    jobs = []
    for spec, seed in suite_episodes(cfg, "table14795", eval_seeds=None):
        if (not spec.get("apply_noise")) or int(seed) in NOISE_SEEDS_14795:
            jobs.append(("table14795", spec, int(seed)))
    clean = None
    for spec, _seed in suite_episodes(cfg, "test", eval_seeds=None):
        if not spec.get("apply_noise"):
            clean = spec
            break
    if clean is None:
        raise RuntimeError("14079 clean spec missing")
    jobs.append(("test", clean, 0))
    noisy = dict(clean)
    noisy["apply_noise"] = True
    noisy["eval_seeds"] = NOISE_SEEDS_14079
    for seed in NOISE_SEEDS_14079:
        jobs.append(("test", noisy, int(seed)))
    return jobs


def run_shot_tests(cfg, checkpoint, endpoints, out_dir: Path) -> list[dict]:
    """Run 14795 and 14079 and write English figures."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_dim = int(getattr(cfg, "observation_dim", 24))
    action_fn = _action_fn(checkpoint, obs_dim)
    jobs = _shot_jobs(cfg)
    port_list = list(endpoints)
    rows = []
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        split, spec, seed, endpoint = item
        summary, trace = roll_one(cfg, spec, seed, endpoint, action_fn, split)
        noise = "noise" if summary.get("apply_noise") else "clean"
        stem = f"shot{summary['shot']}_{noise}_seed{seed}"
        title = (
            f"Shot {summary['shot']} {noise} seed {seed} "
            f"({'survived' if summary.get('survive_full') else 'ended early'})"
        )
        plot_channels(out_dir / f"{stem}_tracking.png", trace, _TRACK_CHANNELS, title, error=False)
        plot_channels(out_dir / f"{stem}_error.png", trace, _ERROR_CHANNELS,
                      title + " error", error=True)
        plot_series(out_dir / f"{stem}_voltage.png", trace, _VOLTAGE_CHANNELS,
                    title + " voltage")
        plot_series(out_dir / f"{stem}_coil.png", trace, _COIL_CHANNELS,
                    title + " coil current", scale=1.0 / 1000.0)
        return summary

    items = [
        (split, spec, seed, port_list[index % len(port_list)])
        for index, (split, spec, seed) in enumerate(jobs)
    ]
    if len(port_list) <= 1:
        rows = [one(item) for item in items]
    else:
        for start in range(0, len(items), len(port_list)):
            with ThreadPoolExecutor(max_workers=len(port_list)) as pool:
                rows.extend(pool.map(one, items[start:start + len(port_list)]))
    write_episodes(out_dir / "episodes.csv", rows)
    (out_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="r6 炮号测试：14795 与 14079")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--endpoints", default="127.0.0.1:5620-5651,127.0.0.1:5660-5663")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    from .multinode import parse_endpoints
    from .r6_select import _cfg

    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else run_dir / "shot_tests"
    rows = run_shot_tests(_cfg(run_dir), args.checkpoint, parse_endpoints(args.endpoints), out)
    print(json.dumps([{
        "shot": row.get("shot"),
        "noise": bool(row.get("apply_noise")),
        "seed": row.get("eval_seed"),
        "survive_full": row.get("survive_full"),
        "time_end_ms": row.get("time_end_ms"),
        "ip_mean_flat_kA": row.get("ip_mean_flat_kA"),
        "kappa_mean_flat": row.get("kappa_mean_flat"),
        "kappa_max_ramp": row.get("kappa_max_ramp"),
        "current_overlimit": row.get("current_overlimit"),
    } for row in rows], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
