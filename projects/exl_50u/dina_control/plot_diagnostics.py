# -*- coding: utf-8 -*-
"""Diagnostic figures written at the end of a DINA PPO run.

Training curves come from Ray's progress.csv. Closed-loop figures come from
a noise-free rollout on the validation shot. Shot 14079 stays sealed unless
DINA_UNSEAL_TEST=1.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .monitor import _as_percent_series
from .references import EVAL_SHOT, TEST_SHOT

_MEAS_NAMES = ("Ip (kA)", "Rmin (m)", "Rmax (m)", "kappa")
_ACTION_NAMES = ("CS", "PF1=PF2", "PF3=PF4", "PF5=PF6", "PF7=PF8", "PF9=PF10")
_VOLTAGE_NAMES = (
    "CS", "PF1", "PF2", "PF3", "PF4", "PF5", "PF6", "PF7", "PF8", "PF9", "PF10",
)
_ROLLOUTS = ((EVAL_SHOT, 200),)
if os.environ.get("DINA_UNSEAL_TEST") == "1":
    _ROLLOUTS = _ROLLOUTS + ((TEST_SHOT, 500),)


def write_diagnostics(artifact: dict, host: str, port: int) -> list[str]:
    """Write training curves, then closed-loop figures for the saved policy."""
    save_dir = artifact.get("save_dir")
    if not save_dir:
        return []
    written = plot_training_curves(save_dir)
    model_path = resolve_policy_path(save_dir, artifact)
    if model_path:
        meta = _run_meta(save_dir)
        written.extend(plot_policy_rollouts(
            model_path, host, int(port), Path(save_dir) / "figures",
            observation_dim=int(meta.get("observation_dim", 8)),
            obs_version=str(meta.get("obs_version", "v1")),
            obs_blocks=meta.get("obs_blocks"),
            diag_steps=int(meta.get("diag_steps", 0) or 0),
        ))
    return written


def _run_meta(save_dir) -> dict:
    path = Path(save_dir) / "run_meta.json"
    if not path.is_file():
        return {}
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def plot_training_curves(save_dir: str | Path) -> list[str]:
    """Plot return, length, per-step score and learner stats from progress.csv."""
    csv_path = _find_progress_csv(Path(save_dir))
    if csv_path is None:
        print(f"未找到 progress.csv: {save_dir}")
        return []
    rows = _read_csv(csv_path)
    if not rows:
        return []
    out_dir = Path(save_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    iteration = _column(rows, "training_iteration")
    ret = _as_percent_series(_column(rows, "env_runners/episode_return_mean"))
    ret_max = _as_percent_series(_column(rows, "env_runners/episode_return_max"))
    ret_min = _as_percent_series(_column(rows, "env_runners/episode_return_min"))
    length = _column(rows, "env_runners/episode_len_mean")
    per_step = ret / np.maximum(length, 1e-6)
    paths = [
        _series(out_dir / "episode_return.png", iteration,
                {"mean": ret, "max": ret_max, "min": ret_min},
                "Training iteration", "Episode return",
                "Episode return (sum of per-step scores)"),
        _series(out_dir / "episode_length.png", iteration,
                {"mean": length},
                "Training iteration", "Episode length (steps)",
                "Episode length"),
        _series(out_dir / "per_step_score.png", iteration,
                {"mean": per_step},
                "Training iteration", "Score per step",
                "Per-step score (return / length, full score 100)"),
        _series(out_dir / "value_function.png", iteration, {
            "explained variance": _column(
                rows, "info/learner/default_policy/learner_stats/vf_explained_var"),
        }, "Training iteration", "Explained variance", "Value function"),
        _series(out_dir / "policy_stats.png", iteration, {
            "entropy": _column(rows, "info/learner/default_policy/learner_stats/entropy"),
            "kl": _column(rows, "info/learner/default_policy/learner_stats/kl"),
        }, "Training iteration", "Value", "Policy entropy and KL"),
        _series(out_dir / "sample_throughput.png", iteration, {
            "steps/s": _column(rows, "num_env_steps_sampled_throughput_per_sec"),
        }, "Training iteration", "Environment steps / s", "Sampling throughput"),
    ]
    for path in paths:
        print(f"saved {path}")
    return [str(path) for path in paths]


def plot_policy_rollouts(model_path: str, host: str, port: int,
                         out_dir: str | Path, observation_dim: int = 8,
                         obs_version: str = "v1", obs_blocks=None,
                         diag_steps: int = 0) -> list[str]:
    """Roll the saved policy out on the validation shot and write waveform figures."""
    from fusion_control.controller.rl.ray_controller import RayController

    from .default_ray import ACTION_MAX, ACTION_MIN
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .obs_v2 import DEFAULT_BLOCKS

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = list(obs_blocks or DEFAULT_BLOCKS)
    controller = RayController(name="DINA_Diagnostics", config={
        "model_path": model_path,
        "observation_dim": int(observation_dim),
        "action_dim": 6,
        "action_low": -1.0,
        "action_high": 1.0,
        "algorithm": "PPO",
        "device": "cpu",
        "deterministic": True,
    })
    if not controller.is_initialized:
        raise RuntimeError(f"无法加载策略: {model_path}")

    written: list[str] = []
    rollouts = []
    for shot, default_steps in _ROLLOUTS:
        steps = int(diag_steps) if diag_steps else int(default_steps)
        if shot == TEST_SHOT and not diag_steps:
            steps = 500
        rollouts.append((shot, steps))
    for shot, max_steps in rollouts:
        predictor = make_engine(
            {"predictor": {
                "host": host, "port": int(port), "shot": int(shot),
                "action_dim": 11, "timeout": 600.0, "auto_connect": False,
            }, "trainer": {"debugging": {"seed": 0}}},
            port=int(port), shot=int(shot),
        )
        simulator = DinaSimulator(name=f"DINA_diag_{shot}", config={
            "engine": predictor,
            "shot": shot,
            "fixed_shot": shot,
            "train_shots": [shot],
            "apply_obs_noise": False,
            "apply_obs_delay": True,
            "obs_version": obs_version,
            "obs_blocks": blocks,
            "max_steps": max_steps,
            "base_max_steps": max_steps,
            "full_max_steps": max_steps,
            "target_mode": "fixed" if shot == TEST_SHOT else "table",
            "physics_dr": {"enabled": False},
            "ignore_curriculum_file": True,
            "action_dim": 6,
            "observation_dim": int(observation_dim),
            "action_operators": [{
                "name": "rescale",
                "params": {
                    "min_value": list(ACTION_MIN),
                    "max_value": list(ACTION_MAX),
                    "forward_mode": False,
                },
            }],
        })
        trace = _rollout(simulator, controller, max_steps)
        try:
            predictor.close()
        except Exception:
            pass
        written.extend(_plot_trace(out_dir, shot, trace))
    return written


def _rollout(simulator, controller, max_steps: int) -> dict:
    obs, info = simulator.reset()
    raw = simulator.history["info"][-1] if simulator.history["info"] else info
    times = [float(raw.get("time_ms", info.get("time_ms", 700.0)) or 700.0) / 1000.0]
    meas = [_meas_from_info(raw, simulator)]
    targets = [np.asarray(simulator.target, dtype=float).copy()]
    rewards = []
    actions = []
    voltages = []
    vs = []
    currents = []
    failed = False
    for _ in range(max_steps):
        action = np.asarray(controller.policy(obs), dtype=float).ravel()
        obs, reward, terminated, truncated, info = simulator.step(action)
        if info.get("failure") or info.get("error"):
            failed = True
            break
        actions.append(action[:6])
        rewards.append(float(reward))
        times.append(float(info.get("time_ms", times[-1] * 1000.0)) / 1000.0)
        meas.append(_meas_from_info(info, simulator))
        targets.append(np.asarray(simulator.target, dtype=float).copy())
        if simulator.history["action"]:
            voltages.append(np.asarray(simulator.history["action"][-1], dtype=float).ravel())
        vs.append(float(info.get("VS_V", 0.0) or 0.0))
        currents.append(np.asarray(info.get("I_PF", []), dtype=float).ravel())
        if terminated or truncated:
            failed = bool(info.get("failure"))
            break
    return {
        "time_s": np.asarray(times, dtype=float),
        "meas": np.vstack(meas),
        "target": np.vstack(targets),
        "reward": np.asarray(rewards, dtype=float),
        "action": np.vstack(actions) if actions else np.zeros((0, 6)),
        "voltage": np.vstack(voltages) if voltages else np.zeros((0, 11)),
        "vs": np.asarray(vs, dtype=float),
        "current": np.vstack(currents) if currents and currents[0].size else np.zeros((0, 1)),
        "failed": failed,
    }


def _meas_from_info(info: dict, simulator) -> np.ndarray:
    ip_a = float(info.get("Ip", 0.0) or 0.0)
    if abs(ip_a) > 5000.0:
        ip_ka = ip_a / 1000.0
    else:
        ip_ka = ip_a
    if "Rmin" in info:
        return np.array([
            ip_ka,
            float(info.get("Rmin", 0.0) or 0.0),
            float(info.get("Rmax", 0.0) or 0.0),
            float(info.get("kappa", 0.0) or 0.0),
        ], dtype=float)
    target = np.asarray(simulator.target, dtype=float)
    return target.copy()


def _plot_trace(out_dir: Path, shot: int, trace: dict) -> list[str]:
    prefix = out_dir / f"shot{shot}"
    note = "disrupted" if trace["failed"] else "finished"
    t_meas = trace["time_s"]
    step_t = t_meas[1:] if t_meas.size > 1 else t_meas
    paths = [
        _compare(prefix.with_name(f"shot{shot}_tracking.png"), t_meas,
                 trace["meas"], trace["target"], _MEAS_NAMES,
                 f"Shot {shot} tracking ({note})"),
        _compare(prefix.with_name(f"shot{shot}_error.png"), t_meas,
                 trace["meas"] - trace["target"], None, _MEAS_NAMES,
                 f"Shot {shot} error ({note})"),
        _stack(prefix.with_name(f"shot{shot}_actions.png"), step_t,
               trace["action"], _ACTION_NAMES,
               f"Shot {shot} policy action", "Normalized action"),
        _stack(prefix.with_name(f"shot{shot}_voltages.png"), step_t[:len(trace["vs"])],
               _with_vs(trace["voltage"], trace["vs"]),
               _VOLTAGE_NAMES + ("VS",),
               f"Shot {shot} coil voltage", "Voltage (V)"),
        _stack(prefix.with_name(f"shot{shot}_reward.png"), step_t[:len(trace["reward"])],
               trace["reward"].reshape(-1, 1), ("score",),
               f"Shot {shot} per-step score", "Score"),
    ]
    if trace["current"].size:
        names = tuple(f"I{i}" for i in range(trace["current"].shape[1]))
        paths.append(_stack(
            prefix.with_name(f"shot{shot}_pf_current.png"),
            step_t[:trace["current"].shape[0]],
            trace["current"], names,
            f"Shot {shot} PF current", "Current (A)"))
    for path in paths:
        print(f"saved {path}")
    return [str(path) for path in paths]


def _with_vs(voltage: np.ndarray, vs: np.ndarray) -> np.ndarray:
    if voltage.size == 0:
        return np.zeros((0, 12))
    n = min(len(voltage), len(vs))
    return np.column_stack([voltage[:n], vs[:n]])


def resolve_policy_path(save_dir, artifact: dict | None = None) -> str:
    """Prefer the monitor checkpoint, then a legacy best_eval, then best and latest."""
    artifact = artifact or {}
    for name in ("best_monitor", "best_eval"):
        candidate = Path(save_dir) / name
        if _is_checkpoint(candidate):
            return str(candidate)
    for key in ("best", "latest"):
        raw = str(artifact.get(key) or "").strip()
        if raw and Path(raw).exists():
            return raw
    return ""


def _is_checkpoint(path: Path) -> bool:
    return path.is_dir() and (
        (path / "policies").is_dir() or (path / "rllib_checkpoint.json").is_file()
    )


def _find_progress_csv(save_dir: Path) -> Path | None:
    found = sorted(save_dir.rglob("progress.csv"))
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_size)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _column(rows: list[dict], key: str) -> np.ndarray:
    values = []
    for row in rows:
        raw = row.get(key, "")
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            values.append(np.nan)
    return np.asarray(values, dtype=float)


def _series(path: Path, x, series: dict, xlabel: str, ylabel: str, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, y in series.items():
        ax.plot(x, y, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(series) > 1:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _compare(path: Path, time_s, meas, target, names, title: str) -> Path:
    meas = np.atleast_2d(meas)
    cols = meas.shape[1]
    fig, axes = plt.subplots(cols, 1, figsize=(8, 2.2 * cols), sharex=True)
    axes = np.atleast_1d(axes)
    for index, ax in enumerate(axes):
        ax.plot(time_s, meas[:, index], label="measurement")
        if target is not None:
            ax.plot(time_s, np.asarray(target)[:, index], label="target", linestyle="--")
        ax.set_ylabel(names[index] if index < len(names) else f"ch{index}")
        ax.grid(True, alpha=0.3)
        if index == 0:
            ax.set_title(title)
            ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _stack(path: Path, time_s, values, names, title: str, ylabel: str) -> Path:
    values = np.atleast_2d(values)
    if values.size == 0 or time_s.size == 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.set_title(title + " (empty)")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
    n = min(len(time_s), values.shape[0])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for index in range(values.shape[1]):
        label = names[index] if index < len(names) else f"ch{index}"
        ax.plot(time_s[:n], values[:n, index], label=label)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
