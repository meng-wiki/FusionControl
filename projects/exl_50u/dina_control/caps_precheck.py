"""Pre-train check for round 19: are the v7 integral gates open on the flat top?

Reads an existing run and writes only under ``--out``. The fast-eval spec is
shot 14795, starts 660/700/720/740, seeds 101–104, zero start offset, table
targets, 4 ms delay and the same observation noise as a fast eval. Checkpoints
are taken from ``checkpoint_catalog.json`` by iteration.

The train/no-train call uses only iteration 480. It is no-train when the mean
flat-top gate-open fraction of Ip, Rmin and Rmax are all strictly below 0.2.
caps_z_sq, caps_err_sq and the integral share of the single-column differences
are recorded and do not enter the call.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .asymmetric_critic import SMOOTH_EXEMPT_COLS, SMOOTH_SIGMA, column_diff_sq, integral_caps_share
from .evaluate_suite import EVAL_SHOT, fast_eval_specs
from .obs_v7 import ErrorIntegrator, _pad, _pick

GATE_LIMIT = 0.2
DECISION_ITERATION = 480
FLAT_MS = 801.0
RMIN_FLAT_MS = 751.0
CHANNELS = ("ip", "rmin", "rmax")
DIAG_LO = 400
DIAG_HI = 600
CSV_FIELDS = (
    "iteration", "checkpoint", "start_ms", "eval_seed",
    "gate_open_frac_ip", "gate_open_frac_rmin", "gate_open_frac_rmax",
    "caps_z_sq", "caps_err_sq", "integral_caps_share",
    "z_ip_end", "z_rmin_end", "z_rmax_end",
    "bias_ip_flat_kA", "bias_rmin_flat_mm", "bias_rmax_flat_mm",
)


def _finite(value) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number


def _mean(values) -> float:
    data = [float(value) for value in values if _finite(value)]
    if not data:
        return float("nan")
    return float(sum(data) / len(data))


def gate_from_obs(obs) -> np.ndarray:
    """Recompute the three integral gates from one recorded 28-d observation."""
    data = np.asarray(obs, dtype=float).ravel()
    if data.size < 28:
        raise ValueError(f"观测至少要 28 维，得到 {data.size}")
    integrator = ErrorIntegrator()
    return np.asarray(integrator._gate(
        _pick(data[0:4]), _pick(data[4:8]), _pad(data[8:14], 6), _pad(data[14:25], 11),
    ), dtype=float)


def _flat_limit(channel: str) -> float:
    return RMIN_FLAT_MS if channel == "rmin" else FLAT_MS


def gate_fractions(frames) -> dict:
    """Open fraction of each channel on its flat-top window. Empty window is NaN."""
    frames = list(frames or [])
    if not frames:
        return {name: float("nan") for name in CHANNELS}
    times = np.asarray([float(frame["time_ms"]) for frame in frames], dtype=float)
    gates = np.stack([gate_from_obs(frame["obs"]) for frame in frames], axis=0)
    out = {}
    for index, name in enumerate(CHANNELS):
        mask = times >= _flat_limit(name)
        out[name] = float(gates[mask, index].mean()) if bool(mask.any()) else float("nan")
    return out


def flat_end_z(frames) -> dict:
    """Integrator state on the last observation inside each channel's flat window."""
    frames = list(frames or [])
    out = {"z_ip_end": float("nan"), "z_rmin_end": float("nan"), "z_rmax_end": float("nan")}
    keys = ("z_ip_end", "z_rmin_end", "z_rmax_end")
    columns = (25, 26, 27)
    for name, key, column in zip(CHANNELS, keys, columns):
        chosen = [frame for frame in frames if float(frame["time_ms"]) >= _flat_limit(name)]
        if not chosen:
            continue
        obs = np.asarray(chosen[-1]["obs"], dtype=float).ravel()
        if obs.size > column:
            out[key] = float(obs[column])
    return out


def _trace_bias(trace, t_min: float, meas: str, ref: str, scale: float) -> float:
    values = []
    failed = False
    for row in trace or []:
        if failed or bool(row.get("failure")):
            failed = True
            continue
        try:
            time_ms = float(row.get("time_ms"))
            measured = float(row.get(meas))
            target = float(row.get(ref))
        except (TypeError, ValueError):
            continue
        if time_ms >= float(t_min) and measured == measured and target == target:
            values.append((target - measured) * float(scale))
    return _mean(values)


def flat_biases(trace) -> dict:
    """Target minus measurement. Ip is kA. Rmin and Rmax are mm."""
    return {
        "bias_ip_flat_kA": _trace_bias(trace, FLAT_MS, "Ip", "Ip_ref", 1.0),
        "bias_rmin_flat_mm": _trace_bias(trace, RMIN_FLAT_MS, "Rmin", "Rmin_ref", 1000.0),
        "bias_rmax_flat_mm": _trace_bias(trace, FLAT_MS, "Rmax", "Rmax_ref", 1000.0),
    }


def caps_from_frames(policy_mean, frames) -> dict:
    """Single-column CAPS differences on the recorded policy observations."""
    import torch

    frames = list(frames or [])
    empty = {"caps_z_sq": float("nan"), "caps_err_sq": float("nan"),
             "integral_caps_share": float("nan")}
    if policy_mean is None or not frames:
        return empty
    obs = torch.as_tensor(np.stack([
        np.asarray(frame["obs"], dtype=np.float32).ravel()[:28] for frame in frames
    ]), dtype=torch.float32)
    if int(obs.shape[-1]) < 28:
        return empty
    return {
        "caps_z_sq": float(column_diff_sq(policy_mean, obs, SMOOTH_EXEMPT_COLS, SMOOTH_SIGMA)),
        "caps_err_sq": float(column_diff_sq(policy_mean, obs, (0, 1, 2, 3), SMOOTH_SIGMA)),
        "integral_caps_share": float(integral_caps_share(policy_mean, obs, SMOOTH_SIGMA)),
    }


def row_from_capture(item: dict) -> dict:
    frames = list(item.get("frames") or [])
    fracs = gate_fractions(frames)
    caps = item.get("caps")
    if not isinstance(caps, dict):
        caps = caps_from_frames(item.get("policy_mean"), frames)
    row = {
        "iteration": int(item["iteration"]),
        "checkpoint": str(item.get("checkpoint") or ""),
        "start_ms": int(item.get("start_ms") or 0),
        "eval_seed": int(item.get("eval_seed") or 0),
        "gate_open_frac_ip": fracs["ip"],
        "gate_open_frac_rmin": fracs["rmin"],
        "gate_open_frac_rmax": fracs["rmax"],
        "caps_z_sq": caps.get("caps_z_sq", float("nan")),
        "caps_err_sq": caps.get("caps_err_sq", float("nan")),
        "integral_caps_share": caps.get("integral_caps_share", float("nan")),
    }
    row.update(flat_end_z(frames))
    row.update(flat_biases(item.get("trace") or []))
    return row


def mean_gate_fracs(rows, iteration: int) -> dict:
    chosen = [row for row in rows if int(row["iteration"]) == int(iteration)]
    out = {"n_starts": len(chosen)}
    for name in CHANNELS:
        key = f"gate_open_frac_{name}"
        out[name] = _mean(row.get(key) for row in chosen)
    return out


def gates_empty(fracs: dict, limit: float = GATE_LIMIT) -> bool:
    """True only when all three fractions are finite and strictly below ``limit``."""
    values = [fracs.get(name, float("nan")) for name in CHANNELS]
    return all(_finite(value) and float(value) < float(limit) for value in values)


def diag_medians(path: Path, lo: int = DIAG_LO, hi: int = DIAG_HI) -> dict:
    """Medians of the r17 diag columns. Read only. Missing file leaves NaNs."""
    rows = []
    path = Path(path)
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    iteration = int(float(row.get("iteration") or "nan"))
                except (TypeError, ValueError):
                    continue
                if lo <= iteration <= hi:
                    rows.append(row)

    def median(key: str) -> float:
        values = []
        for row in rows:
            try:
                value = float(row.get(key, "nan"))
            except (TypeError, ValueError):
                continue
            if value == value:
                values.append(value)
        if not values:
            return float("nan")
        return float(np.median(np.asarray(values, dtype=float)))

    return {
        "iteration_min": int(lo),
        "iteration_max": int(hi),
        "n": len(rows),
        "smooth_penalty_median": median("smooth_penalty"),
        "smooth_temporal_penalty_median": median("smooth_temporal_penalty"),
        "policy_loss_median": median("policy_loss"),
    }


def checkpoint_for_iteration(run_dir: Path, iteration: int) -> Path:
    """Resolve a checkpoint from the catalog iteration. Do not guess the index."""
    from .eval_watcher import find_checkpoints, load_catalog

    catalog = load_catalog(run_dir)
    names = []
    for name, meta in catalog.items():
        if not isinstance(meta, dict) or "iteration" not in meta:
            continue
        try:
            got = int(meta["iteration"])
        except (TypeError, ValueError):
            continue
        if got == int(iteration):
            names.append(str(name))
    if len(names) != 1:
        raise RuntimeError(
            f"iteration {iteration} 在 checkpoint_catalog.json 中匹配到 {names or '空'}")
    found = [path for path in find_checkpoints(run_dir) if path.name == names[0]]
    if len(found) != 1:
        raise RuntimeError(f"{names[0]} 在 {run_dir} 下找到 {len(found)} 个目录")
    return found[0]


def _refuse_nested(run_dir: Path, out_dir: Path) -> None:
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir == run_dir or run_dir in out_dir.parents:
        raise RuntimeError(f"预检输出 {out_dir} 落在运行目录 {run_dir} 里，拒绝写入")


def _policy_mean(checkpoint: Path):
    from ray.rllib.policy.policy import Policy

    from .asymmetric_critic import ensure_registered

    ensure_registered()
    path = Path(checkpoint)
    policy_dir = path / "policies" / "default_policy"
    loaded = Policy.from_checkpoint(str(policy_dir if policy_dir.is_dir() else path))
    if isinstance(loaded, dict):
        loaded = loaded.get("default_policy") or next(iter(loaded.values()))
    model = loaded.model

    def mean(obs):
        return model.policy_mean(obs)

    return mean


def _live_captures(run_dir: Path, iterations, endpoints) -> list[dict]:
    """Roll the fast-eval spec. The action wrapper only records observations."""
    import os

    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .evaluate_suite import _action_fn, _endpoint, _roll_episode, _sim_config, ensure_rllib_loaded
    from .eval_watcher import _build_cfg

    os.environ.pop("DINA_PLANT_ENDPOINTS", None)
    cfg = _build_cfg("full", Path(run_dir))
    cfg.eval_shot = int(EVAL_SHOT)
    ensure_rllib_loaded()
    specs = fast_eval_specs(int(EVAL_SHOT))
    port_list = list(endpoints or [])
    if not port_list:
        raise RuntimeError("预检没有 plant endpoint")
    captures = []
    for iteration in iterations:
        checkpoint = checkpoint_for_iteration(run_dir, int(iteration))
        action_fn = _action_fn(str(checkpoint), int(getattr(cfg, "observation_dim", 8)))
        policy_mean = _policy_mean(checkpoint)

        def one(item, _action=action_fn, _ckpt=checkpoint, _iter=int(iteration), _mean=policy_mean):
            spec, endpoint = item
            frames = []
            use_host, use_port = _endpoint(endpoint)
            seed = int(spec["eval_seeds"][0])
            steps = int(spec["max_steps"])
            sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
            sim_cfg["obs_delay_steps"] = 4
            sim_cfg["apply_obs_delay"] = True
            sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]), host=use_host)
            simulator = DinaSimulator(name=f"CAPS_{spec['shot']}_{spec['start_ms']}", config=sim_cfg)

            def wrapped(obs, _simulator=simulator, _frames=frames):
                arr = np.asarray(obs, dtype=np.float32).ravel()
                _frames.append({
                    "obs": np.array(arr[:28], dtype=np.float32, copy=True),
                    "time_ms": float(_simulator.start_ms) + float(_simulator.current_step),
                })
                return _action(obs)

            try:
                trace = _roll_episode(simulator, wrapped, steps)
            finally:
                engine = sim_cfg.get("engine")
                if hasattr(engine, "close"):
                    try:
                        engine.close()
                    except Exception:
                        pass
            return {
                "iteration": _iter,
                "checkpoint": str(_ckpt),
                "start_ms": int(spec["start_ms"]),
                "eval_seed": seed,
                "frames": frames,
                "trace": trace,
                "policy_mean": _mean,
            }

        items = [(spec, port_list[index % len(port_list)]) for index, spec in enumerate(specs)]
        if len(port_list) <= 1 or len(items) <= 1:
            captures.extend(one(item) for item in items)
            continue
        from concurrent.futures import ThreadPoolExecutor
        for start in range(0, len(items), len(port_list)):
            chunk = items[start:start + len(port_list)]
            with ThreadPoolExecutor(max_workers=len(chunk)) as pool:
                captures.extend(pool.map(one, chunk))
    return captures


def execute(run_dir, iterations, out_dir, endpoints=None, runner=None,
            decision_iteration: int = DECISION_ITERATION) -> dict:
    """Write caps_precheck.csv and caps_precheck.json. Returns the payload."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    _refuse_nested(run_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    iterations = [int(value) for value in iterations]
    if runner is None:
        captures = _live_captures(run_dir, iterations, endpoints)
    else:
        captures = list(runner(run_dir, iterations, endpoints))
    rows = [row_from_capture(item) for item in captures]
    fracs = mean_gate_fracs(rows, int(decision_iteration))
    empty = gates_empty(fracs)
    shown = ", ".join(
        f"{name}={fracs[name]:.4f}" if _finite(fracs[name]) else f"{name}=nan"
        for name in CHANNELS
    )
    if empty:
        reason = f"第 {int(decision_iteration)} 轮三路平顶积分门打开比例都 < {GATE_LIMIT:g}（{shown}），不开训"
        verdict = "no_train"
    else:
        reason = f"第 {int(decision_iteration)} 轮三路平顶积分门打开比例不是都 < {GATE_LIMIT:g}（{shown}），开训"
        verdict = "train"
    payload = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "iterations": iterations,
        "decision_iteration": int(decision_iteration),
        "gate_limit": GATE_LIMIT,
        "flat_ms": {"ip": FLAT_MS, "rmax": FLAT_MS, "rmin": RMIN_FLAT_MS},
        "gate_open_frac": {name: fracs[name] for name in CHANNELS},
        "n_starts": fracs["n_starts"],
        "verdict": verdict,
        "train": verdict == "train",
        "reason": reason,
        "recorded_only": ["caps_z_sq", "caps_err_sq", "integral_caps_share"],
        "r17_diag_400_600": diag_medians(run_dir / "diag.csv"),
        "rows": rows,
    }
    csv_path = out_dir / "caps_precheck.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
    json_path = out_dir / "caps_precheck.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8")
    payload["csv"] = str(csv_path)
    payload["json"] = str(json_path)
    return payload


def _json_default(value):
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if number != number else number
    if isinstance(value, np.integer):
        return int(value)
    raise TypeError(f"不能写入 json: {type(value).__name__}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="20561 第 19 轮开训前 CAPS 积分门预检")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iters", default="480,520")
    parser.add_argument("--out", required=True)
    parser.add_argument("--endpoints", default="")
    parser.add_argument("--decision-iteration", type=int, default=DECISION_ITERATION)
    args = parser.parse_args(argv)
    from .multinode import parse_endpoints

    iterations = [int(part) for part in str(args.iters).split(",") if part.strip()]
    endpoints = parse_endpoints(args.endpoints) if args.endpoints else []
    payload = execute(
        args.run_dir, iterations, args.out, endpoints,
        decision_iteration=int(args.decision_iteration),
    )
    print(payload["reason"], flush=True)
    print(payload["json"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
