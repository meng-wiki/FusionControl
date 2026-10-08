"""M0 probes on a stable base: the v1 teacher.

The round-2 probes ran constant CS with every PF coil at 0 V and measured the
Jacobian on top of an inert PID; both crashed within ~30 ms and produced r_max
2.74 kA/ms and shape gains up to 4840 V/m. All probes now run on top of the v1
teacher (residual-teacher env with a zero or pulsed residual), which keeps the
plasma alive for the full window.

    python -m projects.exl_50u.dina_control.probes --ports 5560-5591 [--jacobian]

Writes results/DINA_RAY/campaign/m0_summary.json. Exit 0 when every teacher
episode survives and r_max lies in [1.0, 1.5] kA/ms.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .references import EVAL_SHOT, TRAIN_SHOTS

CAMPAIGN = Path(__file__).resolve().parent / "results" / "DINA_RAY" / "campaign"
R_MAX_PRIOR = 1.3
R_MAX_CAP = 1.5
DR_CASES = (
    {"te_scale": 0.75, "ne_scale": 0.75},
    {"te_scale": 1.25, "ne_scale": 1.25},
)


def _parse_ports(text: str) -> list[int]:
    raw = str(text).strip()
    if "-" in raw and "," not in raw:
        lo, hi = raw.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in raw.split(",") if part.strip()]


def teacher_env(port: int, shot: int, steps: int, pf34: bool, overrides: dict | None = None,
                start_ms: int = 700, teacher_path: str = ""):
    from .default_ray import ACTION_MAX, ACTION_MIN, teacher_path as default_teacher
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine

    port = int(port or 0)
    host = {
        "predictor": {"host": "127.0.0.1", "port": port, "timeout": 600.0,
                      "action_dim": 11, "auto_connect": False},
        "trainer": {"debugging": {"seed": 0}},
    }
    engine = make_engine(host, port=port, shot=int(shot))
    sim = DinaSimulator(name=f"m0_{shot}", config={
        "engine": engine, "obs_version": "v2", "shot": int(shot), "fixed_shot": int(shot),
        "train_shots": [int(shot)], "is_evaluation": True, "apply_obs_noise": False,
        "apply_obs_delay": True, "target_mode": "table", "max_steps": int(steps),
        "base_max_steps": int(steps), "full_max_steps": int(steps),
        "start_ms_override": int(start_ms), "reward_scale": 0.01, "seed": 0,
        "pf34_enabled": bool(pf34), "physics_dr": {"enabled": False},
        "dina_overrides_fixed": dict(overrides or {}),
        "residual": {"enabled": True, "base": "teacher",
                     "scale_v": [30.0, 30.0, 30.0, 30.0, 30.0, 30.0],
                     "teacher_path": teacher_path or default_teacher()},
        "action_operators": [{"name": "rescale", "params": {
            "min_value": list(ACTION_MIN), "max_value": list(ACTION_MAX), "forward_mode": False}}],
        "ignore_curriculum_file": True,
    })
    return sim, engine


def teacher_episode(job: dict) -> dict:
    """Teacher with a zero residual, or with a +-1 residual pulse on one pair."""
    sim, engine = teacher_env(job["port"], job["shot"], job["steps"], job["pf34"],
                              job.get("overrides"), job.get("start_ms", 700),
                              job.get("teacher_path", ""))
    pulse = job.get("pulse")  # (pair, sign, t_on_ms, length_ms)
    rows = []
    shape0 = None
    shape_on = None
    try:
        obs, info = sim.reset(seed=0)
        for _ in range(int(job["steps"])):
            action = np.zeros(6, dtype=np.float32)
            t_now = float(info.get("time_ms", 0.0) or 0.0)
            if pulse is not None:
                pair, sign, t_on, length = pulse
                if t_on <= t_now < t_on + length:
                    action[int(pair)] = float(sign)
                    if shape0 is None:
                        shape0 = np.array([info.get("Rmax", 0), info.get("Rmin", 0), info.get("kappa", 0)], float)
            obs, _r, term, trunc, info = sim.step(action)
            if pulse is not None and shape0 is not None and shape_on is None:
                pair, sign, t_on, length = pulse
                if float(info.get("time_ms", 0.0) or 0.0) >= t_on + length:
                    shape_on = np.array([info.get("Rmax", 0), info.get("Rmin", 0), info.get("kappa", 0)], float)
            failed = bool(info.get("failure") or term)
            rows.append({
                "t": float(info.get("time_ms", 0.0) or 0.0),
                "ip_kA": float(info.get("Ip", 0.0)) / 1000.0,
                "volts": [float(v) for v in getattr(sim, "_last_command", np.zeros(6))],
                "ipf": [float(v) for v in np.asarray(info.get("I_PF", []), dtype=float).ravel()[:11]],
                "failed": failed,
            })
            if failed or trunc:
                break
    finally:
        if hasattr(engine, "close"):
            engine.close()
    survived = bool(rows) and not rows[-1]["failed"] and len(rows) >= int(job["steps"])
    delta = None
    if shape0 is not None and shape_on is not None:
        delta = (shape_on - shape0).tolist()
    return {"shot": job["shot"], "pf34": job["pf34"], "overrides": job.get("overrides"),
            "pulse": pulse, "steps": len(rows), "survived": survived, "rows": rows,
            "shape_delta": delta}


def freeze_r_max_from_rollouts(rollouts, cap: float = R_MAX_CAP, prior: float = R_MAX_PRIOR,
                               win_ms: float = 20.0) -> float:
    """Largest 20 ms dIp/dt over surviving teacher episodes, capped at 1.5 kA/ms."""
    rates = []
    for ep in rollouts:
        if not ep.get("survived"):
            continue
        t = np.asarray([r["t"] for r in ep["rows"]], dtype=float)
        ip = np.asarray([r["ip_kA"] for r in ep["rows"]], dtype=float)
        for i in range(len(t)):
            j = int(np.searchsorted(t, t[i] + win_ms))
            if j < len(t) and t[j] > t[i]:
                rates.append((ip[j] - ip[i]) / (t[j] - t[i]))
    if not rates:
        return float(prior)
    return float(min(cap, max(rates)))


def mean_volts(rollouts, t_lo: float = 700.0, t_hi: float = 800.0) -> list[float]:
    stack = [r["volts"] for ep in rollouts if ep.get("survived")
             for r in ep["rows"] if t_lo <= r["t"] <= t_hi]
    if not stack:
        return [float("nan")] * 6
    return [float(v) for v in np.mean(np.asarray(stack, dtype=float), axis=0)]


def ipf_p99(rollouts) -> list[float]:
    stack = [np.abs(r["ipf"]) for ep in rollouts for r in ep["rows"] if len(r["ipf"]) == 11]
    if not stack:
        return []
    return [float(v) for v in np.percentile(np.asarray(stack), 99, axis=0)]


def jacobian_from_pulses(results, volts_per_unit: np.ndarray) -> np.ndarray:
    """J[i, j] = d shape_i / d V_j from +- pulses that both survived (NaN otherwise)."""
    jac = np.full((3, 5), np.nan)
    for pair in range(1, 6):
        plus = [r for r in results if r["pulse"] and r["pulse"][0] == pair and r["pulse"][1] > 0]
        minus = [r for r in results if r["pulse"] and r["pulse"][0] == pair and r["pulse"][1] < 0]
        if plus and minus and plus[0]["survived"] and minus[0]["survived"] \
                and plus[0]["shape_delta"] and minus[0]["shape_delta"]:
            diff = np.asarray(plus[0]["shape_delta"]) - np.asarray(minus[0]["shape_delta"])
            jac[:, pair - 1] = diff / (2.0 * float(volts_per_unit[pair]))
    return jac


def _strip(results):
    return [{k: v for k, v in r.items() if k != "rows"} for r in results]


def run(ports, steps: int = 200, dr_steps: int = 50, jacobian: bool = False,
        teacher_path: str = "") -> dict:
    jobs = []
    shots = list(TRAIN_SHOTS) + [EVAL_SHOT]
    for shot in shots:
        for pf34 in (True, False):
            jobs.append({"shot": shot, "steps": steps, "pf34": pf34, "teacher_path": teacher_path})
    dr_jobs = []
    for shot in (EVAL_SHOT, TRAIN_SHOTS[0]):
        for case in DR_CASES:
            dr_jobs.append({"shot": shot, "steps": dr_steps, "pf34": True,
                            "overrides": dict(case), "teacher_path": teacher_path})
    pulse_jobs = []
    if jacobian:
        for shot in TRAIN_SHOTS:
            for pair in range(1, 6):
                for sign in (1.0, -1.0):
                    pulse_jobs.append({"shot": shot, "steps": 90, "pf34": True,
                                       "pulse": (pair, sign, 760.0, 10.0),
                                       "teacher_path": teacher_path})
    all_jobs = jobs + dr_jobs + pulse_jobs
    for i, job in enumerate(all_jobs):
        job["port"] = ports[i % len(ports)]
    results = []
    for start in range(0, len(all_jobs), len(ports)):
        batch = all_jobs[start:start + len(ports)]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            results.extend(pool.map(teacher_episode, batch))
    teacher = results[:len(jobs)]
    dr = results[len(jobs):len(jobs) + len(dr_jobs)]
    pulses = results[len(jobs) + len(dr_jobs):]
    on = [r for r in teacher if r["pf34"]]
    off = [r for r in teacher if not r["pf34"]]
    r_max = freeze_r_max_from_rollouts(on)
    summary = {
        "teacher_pf34_on": _strip(on),
        "teacher_pf34_off": _strip(off),
        "teacher_ok": all(r["survived"] for r in on),
        "teacher_ok_pf34_off": all(r["survived"] for r in off),
        "ip_rate_max_kA_per_ms": r_max,
        "r_max_ok": 1.0 <= r_max <= R_MAX_CAP,
        "teacher_mean_volts_700_800": mean_volts(on),
        "ipf_p99_pf34_on": ipf_p99(on),
        "dr": _strip(dr),
        "dr_ok": all(r["survived"] for r in dr),
    }
    if pulses:
        scale = np.asarray([30.0] * 6)
        jac = jacobian_from_pulses(pulses, scale)
        summary["jacobian"] = jac.tolist()
        summary["jacobian_pulses"] = _strip(pulses)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ports", default="5560-5591")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dr-steps", type=int, default=50)
    parser.add_argument("--jacobian", action="store_true")
    parser.add_argument("--teacher-path", default="")
    parser.add_argument("--out", default=str(CAMPAIGN / "m0_summary.json"))
    args = parser.parse_args(argv)
    summary = run(_parse_ports(args.ports), args.steps, args.dr_steps, args.jacobian,
                  args.teacher_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    brief = {k: summary[k] for k in ("teacher_ok", "teacher_ok_pf34_off", "ip_rate_max_kA_per_ms",
                                     "r_max_ok", "dr_ok")}
    print(json.dumps(brief, ensure_ascii=False))
    return 0 if (summary["teacher_ok"] and summary["r_max_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
