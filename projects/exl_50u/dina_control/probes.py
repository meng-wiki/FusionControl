"""M0 probes: CS ramp rate, shape Jacobian, and open-loop PID gains."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .default_ray import native_start
from .dina_simulator import expand_symmetric_pf

CAMPAIGN = Path(__file__).resolve().parent / "results" / "DINA_RAY" / "campaign"
CS_VOLTS = (-400.0, -700.0, -1000.0, -1499.0)
PF_SCALE = np.array([200.0, 40.0, 30.0, 30.0, 60.0, 60.0])


def _plant(port: int, shot: int):
    from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

    return DinaWarmStartPredictor(config={
        "host": "127.0.0.1", "port": int(port), "shot": int(shot),
        "action_dim": 11, "timeout": 600.0, "auto_connect": False,
    })


def _rate_kA_per_ms(rows: list[tuple[float, float]], failed: bool = False) -> float:
    """Average dIp/dt over the 50 ms before disruption, excluding the crash samples."""
    data = list(rows)
    if failed and len(data) > 6:
        data = data[:-5]
    if len(data) < 2:
        return 0.0
    end = data[-1][0]
    window = [row for row in data if row[0] >= end - 50.0]
    if len(window) < 2:
        window = data
    dt = window[-1][0] - window[0][0]
    if dt <= 1e-6:
        return 0.0
    return (window[-1][1] - window[0][1]) / 1000.0 / dt


def _constant_cs(port: int, shot: int, cs_v: float, steps: int = 100) -> dict:
    plant = _plant(port, shot)
    try:
        obs = plant.reset(shot=int(shot), checkpoint_ms=700)
        volts = np.zeros(6)
        volts[0] = float(cs_v)
        action = expand_symmetric_pf(volts)
        rows = [(float(obs.get("time_ms", 700.0)), float(obs.get("Ip", 0.0)))]
        failed = False
        for _ in range(int(steps)):
            obs = plant.step(action)
            rows.append((float(obs.get("time_ms", 0.0)), float(obs.get("Ip", 0.0))))
            if obs.get("failure"):
                failed = True
                break
        return {
            "shot": int(shot), "cs_v": float(cs_v), "failed": bool(failed),
            "steps": len(rows) - 1, "rate_kA_per_ms": _rate_kA_per_ms(rows, failed=failed),
        }
    finally:
        plant.close()


def freeze_r_max(records: list[dict], prior: float = 1.2) -> float:
    """80% of the fastest rise that lasted at least 20 ms. Shorter spikes are the crash."""
    rates = [
        float(row["rate_kA_per_ms"])
        for row in records
        if float(row["rate_kA_per_ms"]) > 0.0 and int(row.get("steps", 0)) >= 20
    ]
    if not rates:
        return float(prior)
    return 0.8 * max(rates)


def _shape_at(obs: dict) -> np.ndarray:
    return np.array([
        float(obs.get("Rmax", 0.0) or 0.0),
        float(obs.get("Rmin", 0.0) or 0.0),
        float(obs.get("kappa", 0.0) or 0.0),
    ], dtype=float)


def _pulse(port: int, shot: int, pair: int, sign: float, pulse_steps: int = 30) -> np.ndarray:
    """PID prior plus a 30 ms pulse on one PF pair. Returns the shape change."""
    from .baseline_pid import DecoupledPID

    plant = _plant(port, shot)
    pid = DecoupledPID()
    try:
        obs = plant.reset(shot=int(shot), checkpoint_ms=700)
        start = _shape_at(obs)
        for _ in range(int(pulse_steps)):
            meas = np.array([
                float(obs.get("Ip", 0.0) or 0.0) / 1000.0,
                float(obs.get("Rmin", 0.0) or 0.0),
                float(obs.get("Rmax", 0.0) or 0.0),
                float(obs.get("kappa", 0.0) or 0.0),
            ])
            target = meas.copy()
            volts = pid.compute(meas, target, dt_ms=1.0)
            volts[int(pair)] += float(sign) * 50.0
            obs = plant.step(expand_symmetric_pf(volts))
            if obs.get("failure"):
                break
        return _shape_at(obs) - start
    finally:
        plant.close()


def shape_gain(deltas: dict[int, tuple[np.ndarray, np.ndarray]], g: float = 1.0) -> np.ndarray:
    """J is 3x5. Stored shape_k is (g J^+)^T so volts[1:] = shape_k.T @ error."""
    jac = np.zeros((3, 5), dtype=float)
    for pair, (plus, minus) in deltas.items():
        jac[:, int(pair) - 1] = (np.asarray(plus) - np.asarray(minus)) / 100.0
    gain = float(g) * np.linalg.pinv(jac)
    return gain.T


def _pid_episode(port: int, shot: int, mode: str, gains_path: str, rate: float,
                 steps: int = 200) -> dict:
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    host = {
        "predictor": {
            "host": "127.0.0.1", "port": int(port), "timeout": 600.0,
            "action_dim": 11, "auto_connect": False,
        },
        "trainer": {"debugging": {"seed": 0}},
    }
    engine = make_engine(host, port=int(port), shot=int(shot))
    override = {"mode": mode}
    if mode == "anchored_random":
        override.update({
            "ip_flat_kA": 400.0,
            "shape_flat": (0.31, 1.25, 1.9),
            "ip_ramp_ms": 100.0,
            "shape_ramp_ms": 50.0,
        })
    simulator = DinaSimulator(name="m0_pid", config={
        "engine": engine,
        "obs_version": "v2",
        "observation_dim": 28,
        "shot": int(shot),
        "fixed_shot": int(shot),
        "train_shots": [int(shot)],
        "is_evaluation": True,
        "apply_obs_noise": False,
        "target_mode": mode,
        "target_override": override,
        "target_rand": {"ip_rate_max_kA_per_ms": float(rate), "shape_ramp_frac": 0.6},
        "max_steps": int(steps),
        "base_max_steps": int(steps),
        "full_max_steps": int(steps),
        "start_ms_choices": [700],
        "residual": {"enabled": True, "scale_v": PF_SCALE.tolist(), "pid_gains": gains_path},
        "reward_scale": 0.01,
        "seed": 0,
    })
    rel = []
    failed = False
    try:
        simulator.reset(seed=0)
        for _ in range(int(steps)):
            _obs, _reward, terminated, truncated, info = simulator.step(np.zeros(6))
            err = info.get("rel_err") or []
            if err:
                rel.append(abs(float(err[0])))
            if info.get("failure") or info.get("error"):
                failed = True
                break
            if truncated:
                break
            if terminated:
                failed = True
                break
        mae = float(np.mean(rel)) if rel else 1.0
        return {"shot": int(shot), "mode": mode, "mae": mae, "ok": (not failed) and mae < 0.15}
    finally:
        if hasattr(engine, "close"):
            engine.close()


def _run_jobs(jobs: list[tuple], fn) -> list:
    out = []
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as pool:
        futures = [pool.submit(fn, *job) for job in jobs]
        for future in as_completed(futures):
            out.append(future.result())
    return out


def main() -> None:
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    native_start(5560, 32)
    cs_jobs = []
    port = 5560
    for shot in (14488, 14795):
        for volt in CS_VOLTS:
            cs_jobs.append((port, shot, volt))
            port += 1
    cs_rows = _run_jobs(cs_jobs, _constant_cs)
    rate = freeze_r_max(cs_rows)

    grouped = {pair: {} for pair in range(1, 6)}
    port = 5560
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {}
        for pair in range(1, 6):
            for sign, name in ((1.0, "plus"), (-1.0, "minus")):
                futures[pool.submit(_pulse, port, 14488, pair, sign)] = (pair, name)
                port += 1
        for future in as_completed(futures):
            pair, name = futures[future]
            grouped[pair][name] = future.result()
    deltas = {pair: (grouped[pair]["plus"], grouped[pair]["minus"]) for pair in range(1, 6)}
    shape = shape_gain(deltas, g=1.0)

    grid = []
    for kp in (2.0, 4.0, 8.0):
        for ki in (20.0, 80.0):
            for g in (0.5, 1.0):
                grid.append((kp, ki, g))
    pid_dir = CAMPAIGN / "pid_grid"
    pid_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    port = 5560
    for kp, ki, g in grid:
        payload = {
            "kp_ip": kp, "ki_ip": ki, "cs_ff_v": -300.0,
            "shape_k": (shape * g).tolist(), "g": g,
        }
        path = pid_dir / f"kp{kp:g}_ki{ki:g}_g{g:g}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        tasks.append((port, 14488, "table", str(path), rate, kp, ki, g))
        tasks.append((port + 1, 14793, "anchored_random", str(path), rate, kp, ki, g))
        port += 2
    results = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = {
            pool.submit(_pid_episode, item[0], item[1], item[2], item[3], item[4]): item
            for item in tasks
        }
        for future in as_completed(futures):
            item = futures[future]
            row = future.result()
            row.update({"kp": item[5], "ki": item[6], "g": item[7]})
            results.append(row)
    winners = []
    for kp, ki, g in grid:
        pair = [row for row in results if row["kp"] == kp and row["ki"] == ki and row["g"] == g]
        if len(pair) == 2 and all(row["ok"] for row in pair):
            winners.append({"kp_ip": kp, "ki_ip": ki, "g": g, "rows": pair})
    method_a = bool(winners)
    chosen = winners[0] if winners else {"kp_ip": 4.0, "ki_ip": 40.0, "g": 1.0, "rows": []}
    gains = {
        "kp_ip": chosen["kp_ip"],
        "ki_ip": chosen["ki_ip"],
        "cs_ff_v": -300.0,
        "g": chosen["g"],
        "shape_k": (shape * float(chosen["g"])).tolist(),
        "method_a": method_a,
        "ip_rate_max_kA_per_ms": rate,
    }
    (CAMPAIGN / "pid_gains.json").write_text(json.dumps(gains, indent=2), encoding="utf-8")
    summary = {"r_max": rate, "cs": cs_rows, "method_a": method_a, "pid": results, "chosen": gains}
    (CAMPAIGN / "m0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"r_max": rate, "method_a": method_a, "kp": gains["kp_ip"], "ki": gains["ki_ip"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
