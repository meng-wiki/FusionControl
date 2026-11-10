# -*- coding: utf-8 -*-
"""Read-only 14795 offset scan. The offset is the training actuator offset.

``fixed_start_offset`` is stored on the episode and added in
``DinaSimulator._apply_actuator`` after the fixed-slope map:

    clip(clip(bias + action * (hi - lo) / 2, box) + offset, box)

Evaluation uses the same ``action_bias`` / ``fixed_slope`` map as training.
This script does not call ``--volt-offset``.
"""
from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DINA_ROOT = "/home/nkuai/data/workarea/DINA"
os.environ["DINA_ROOT"] = DINA_ROOT
os.environ.pop("DINA_PLANT_ROOT", None)
os.environ.pop("DINA_PLANT_ENDPOINTS", None)
os.environ.pop("DINA_EVAL_ENDPOINTS", None)
os.environ.pop("DINA_RUN_DIR", None)

from .default_ray import ACTION_MAX, ACTION_MIN  # noqa: E402
from .dina_simulator import DinaSimulator  # noqa: E402
from .start_bias import START_OFFSET_V  # noqa: E402

RUN_DIR = Path(
    "/home/nkuai/data/workarea/dina-20561-r15-results/DINA_RAY/p20561r15_s0_1b052802")
OUT_DIR = Path("/home/nkuai/data/workarea/dina-20561-r16-offset-scan")
CHECKPOINTS = (
    (140, "checkpoint_000027"),
    (320, "checkpoint_000063"),
)
OFFSET_AMP = np.asarray(START_OFFSET_V, dtype=float)
# Scale 0 once. 0.6 and 1.0 each get both signs.
OFFSET_CASES = (
    (0.0, 0),
    (0.6, 1),
    (0.6, -1),
    (1.0, 1),
    (1.0, -1),
)
FORBIDDEN = (
    (5900, 5931), (5940, 5943), (5950, 5981), (5990, 5993),
    (6030, 6065), (6141, 6176), (6250, 6285), (6286, 6321),
    (6400, 6435), (6436, 6471), (6472, 6507), (6508, 6543),
    (6544, 6579),
)
EXPECTED_BIAS = np.array(
    [-35.83, 16.68, 0.0, 4.74, -178.12, -221.99], dtype=float)
N_PLANTS = 8


def training_plant_voltage(action, offset, bias) -> np.ndarray:
    """Independent copy of the training addition, gain 1 and actuator bias 0."""
    lo = np.asarray(ACTION_MIN, dtype=float)
    hi = np.asarray(ACTION_MAX, dtype=float)
    slope = 0.5 * (hi - lo)
    mapped = np.clip(
        np.asarray(bias, dtype=float) + np.asarray(action, dtype=float) * slope, lo, hi)
    return np.clip(mapped + np.asarray(offset, dtype=float), lo, hi)


def command_with_offset(action, offset) -> tuple[np.ndarray, np.ndarray, DinaSimulator]:
    """Plant pair voltage through the real actuator path. No plant process."""
    simulator = DinaSimulator("offset_check", config={
        "engine": None,
        "is_evaluation": True,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "physics_dr": {"enabled": False},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "fixed_start_offset": [float(v) for v in np.asarray(offset, dtype=float).ravel()],
        "obs_version": "v1",
        "action_dim": 6,
        "observation_dim": 8,
        "max_steps": 1,
    })
    if not simulator.bias_enabled or simulator.bias_map != "fixed_slope":
        raise AssertionError(
            f"评估动作映射不是 fixed_slope: enabled={simulator.bias_enabled} "
            f"map={simulator.bias_map}")
    simulator._physics = simulator._sample_physics()
    simulator._physics["start_offset"] = simulator._sample_start_offset()
    gain = np.asarray(simulator._physics["gain"], dtype=float)
    actuator_bias = np.asarray(simulator._physics["bias"], dtype=float)
    if not np.allclose(gain, 1.0) or not np.allclose(actuator_bias, 0.0):
        raise AssertionError(f"评估执行器不是单位增益零偏置: gain={gain} bias={actuator_bias}")
    simulator._install_start_bias()
    simulator._process_action(np.asarray(action, dtype=float))
    command = np.asarray(simulator._last_command, dtype=float).ravel()[:6]
    bias = np.asarray(simulator.bias_volts, dtype=float).ravel()[:6]
    return command, bias, simulator


def verify_offset_voltage() -> dict:
    """Three numerical checks. Raises AssertionError instead of starting a scan."""
    zero = np.zeros(6)
    command, bias, _sim = command_with_offset(zero, zero)
    if not np.allclose(command, bias, atol=1e-6):
        raise AssertionError(f"动作 0、偏移 0 的植物电压 {command} 不等于起点偏置 {bias}")
    if abs(float(command[0]) - (-699.5)) < 50.0:
        raise AssertionError(f"CS 植物电压 {command[0]} 落在电压盒中点附近")
    if not np.allclose(bias, EXPECTED_BIAS, atol=0.02):
        raise AssertionError(f"起点偏置 {bias} 不是 14488 / 700 ms 那一行 {EXPECTED_BIAS}")
    if abs(float(command[0]) - (-35.83)) > 0.05:
        raise AssertionError(f"CS 植物电压 {command[0]} 不是约 −35.8 V")

    saturated = np.zeros(6)
    saturated[0] = 1.0
    held, _bias, _sim = command_with_offset(saturated, zero)
    if abs(float(held[0]) - 100.0) > 1e-6:
        raise AssertionError(f"CS 动作 1 未打到电压盒上沿，得到 {held[0]}")
    pulled_offset = np.zeros(6)
    pulled_offset[0] = -150.0
    pulled, _bias, _sim = command_with_offset(saturated, pulled_offset)
    if abs(float(pulled[0]) - (-50.0)) > 1e-4:
        raise AssertionError(f"CS 上沿再加 −150 V 得到 {pulled[0]}，不是 −50 V")

    action = np.full(6, -0.6)
    pf_offset = np.zeros(6)
    pf_offset[5] = 100.0
    plant, bias, _sim = command_with_offset(action, pf_offset)
    expected = training_plant_voltage(action, pf_offset, bias)
    if not np.allclose(plant, expected, atol=1e-6):
        raise AssertionError(
            f"动作 −0.6、PF9–10 +100 V 与训练路径不一致: plant={plant} expected={expected}")

    quiet = DinaSimulator("offset_quiet", config={
        "engine": None,
        "is_evaluation": True,
        "physics_dr": {"enabled": False},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "obs_version": "v1",
        "action_dim": 6,
        "observation_dim": 8,
    })
    if not np.allclose(quiet._sample_start_offset(), 0.0):
        raise AssertionError("未设置 fixed_start_offset 时评估偏移不再是 0")
    return {
        "bias_v": [float(v) for v in bias],
        "action0_offset0_v": [float(v) for v in command],
        "cs_saturated_v": float(held[0]),
        "cs_saturated_minus_150_v": float(pulled[0]),
        "action_m0p6_pf910_p100_v": [float(v) for v in plant],
    }


def offset_vector(scale: float, sign: int) -> np.ndarray:
    return OFFSET_AMP * float(scale) * int(sign)


def _listening_ports() -> set[int]:
    found: set[int] = set()
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        try:
            lines = path.read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "0A":
                continue
            found.add(int(parts[1].rsplit(":", 1)[1], 16))
    return found


def _forbidden(port: int) -> bool:
    return any(lo <= int(port) <= hi for lo, hi in FORBIDDEN)


def _bind_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", int(port)))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def pick_ports(count: int) -> list[int]:
    listening = _listening_ports()
    chosen = []
    for port in range(6600, 20000):
        if _forbidden(port) or port in listening or not _bind_free(port):
            continue
        chosen.append(port)
        if len(chosen) == int(count):
            return chosen
    raise RuntimeError(f"空闲端口不足 {count} 个，只找到 {chosen}")


def start_plants(ports: list[int], out: Path) -> list[tuple[int, int]]:
    """Start plant_server on these ports. Does not signal any other DINA process."""
    from .default_ray import _PLANT_SERVER, _wait_port, plant_env

    if not Path(_PLANT_SERVER).is_file():
        raise FileNotFoundError(f"找不到植物: {_PLANT_SERVER}")
    plant = Path(_PLANT_SERVER).resolve()
    root = Path(DINA_ROOT).resolve()
    if root != plant and root not in plant.parents:
        raise RuntimeError(f"植物不在 {DINA_ROOT}: {_PLANT_SERVER}")
    log_dir = out / "plant_logs"
    work_dir = out / "plant_work"
    log_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    env = plant_env(os.environ)
    env["DINA_ROOT"] = DINA_ROOT
    env["DINA_PLANT_WORK_DIR"] = str(work_dir)
    env["DINA_PLANT_LOG_DIR"] = str(log_dir)
    env.pop("DINA_PLANT_ROOT", None)
    env.pop("DINA_RUN_DIR", None)
    env.pop("DINA_PLANT_ENDPOINTS", None)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    python = os.environ.get("DINA_PLANT_PYTHON", sys.executable)
    handles = []
    procs = []
    try:
        for port in ports:
            handle = open(log_dir / f"plant_{port}.log", "w", encoding="utf-8")
            handles.append(handle)
            proc = subprocess.Popen(
                [python, str(_PLANT_SERVER), "--host", "127.0.0.1",
                 "--port", str(port), "--checkpoint-ms", "700"],
                env=env, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            procs.append((int(port), int(proc.pid)))
        missing = [port for port, _pid in procs if not _wait_port(port, timeout=30.0)]
        if missing:
            raise RuntimeError(f"植物未监听: {missing}，日志在 {log_dir}")
    except Exception:
        stop_plants(procs)
        raise
    finally:
        for handle in handles:
            handle.close()
    return procs


def stop_plants(procs: list[tuple[int, int]]) -> None:
    """Stop only the plants this scan started."""
    import signal

    for _port, pid in procs:
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + 5.0
    while time.time() < deadline:
        alive = False
        for _port, pid in procs:
            try:
                os.kill(int(pid), 0)
                alive = True
            except OSError:
                pass
        if not alive:
            return
        time.sleep(0.2)
    for _port, pid in procs:
        try:
            os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass


def _flat_geometry(summary: dict) -> tuple[float, float]:
    rmin = summary.get("bias_rmin_flat_mm")
    rmax = summary.get("bias_rmax_flat_mm")
    try:
        rmin_f = float(rmin)
        rmax_f = float(rmax)
    except (TypeError, ValueError):
        return float("nan"), float("nan")
    if rmin_f != rmin_f or rmax_f != rmax_f:
        return float("nan"), float("nan")
    return 0.5 * (rmin_f + rmax_f), 0.5 * (rmax_f - rmin_f)


def _pf3_peak_ka(summary: dict) -> tuple[float, float]:
    text = str(summary.get("ipf_peak") or "")
    parts = [item for item in text.split(",") if item != ""]
    if len(parts) <= 3:
        return float("nan"), float("nan")
    try:
        ratio = float(parts[3])
    except ValueError:
        return float("nan"), float("nan")
    return ratio * 12.0, ratio


def _reference_fast(name: str) -> dict[int, dict]:
    path = RUN_DIR / "eval_node" / name / "val.csv"
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("group") not in ("", "table") and row.get("target_mode") not in ("", "table"):
                continue
            if str(row.get("target_mode") or "table") != "table":
                continue
            rows[int(row["start_ms"])] = row
    return rows


def _decorate(row: dict, job: dict) -> dict:
    row["offset_scale"] = float(job["scale"])
    row["offset_sign"] = int(job["sign"])
    row["offset_v"] = ",".join(f"{float(v):.6g}" for v in job["offset"])
    row["iteration"] = int(job["iteration"])
    row["checkpoint"] = str(job["checkpoint"])
    r0, minor = _flat_geometry(row)
    peak_ka, peak_ratio = _pf3_peak_ka(row)
    row["bias_r0_flat_mm"] = r0
    row["bias_a_flat_mm"] = minor
    row["pf3_peak_kA"] = peak_ka
    row["pf3_peak_ratio"] = peak_ratio
    return row


def run_offset_jobs(cfg, jobs: list[dict], ports: list[str]) -> list[dict]:
    """Fast-eval roll with the offset injected per episode. Several plants at once."""
    from concurrent.futures import ThreadPoolExecutor

    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .evaluate_suite import (
        _action_fn, _endpoint, _roll_episode, _sim_config, summarize_episode,
    )
    from .references import CUTOFF_MS

    obs_dim = int(getattr(cfg, "observation_dim", 8))
    action_fns = {}

    def action_for(checkpoint: str):
        if checkpoint not in action_fns:
            action_fns[checkpoint] = _action_fn(checkpoint, obs_dim)
        return action_fns[checkpoint]

    for job in jobs:
        action_for(str(job["checkpoint"]))

    def one(item):
        job, endpoint = item
        spec = dict(job["spec"])
        seed = int(job["seed"])
        use_host, use_port = _endpoint(endpoint)
        steps = int(spec.get("max_steps") or 200)
        sim_cfg = _sim_config(cfg, spec, seed, steps, use_port)
        sim_cfg["fixed_start_offset"] = [float(v) for v in job["offset"]]
        sim_cfg["engine"] = make_engine(cfg, use_port, int(spec["shot"]), host=use_host)
        simulator = DinaSimulator(name=f"DINA_offset_{spec['shot']}_{seed}", config=sim_cfg)
        try:
            if not simulator.bias_enabled or simulator.bias_map != "fixed_slope":
                raise RuntimeError(
                    f"评估动作映射不是 fixed_slope: {simulator.bias_map}")
            trace = _roll_episode(simulator, action_for(str(job["checkpoint"])), steps)
            got = np.asarray(simulator._physics.get("start_offset"), dtype=float).ravel()
            if not np.allclose(got, job["offset"], atol=1e-6):
                raise RuntimeError(f"植物偏移 {got} 不是请求的 {job['offset']}")
            bias = np.asarray(simulator.bias_volts, dtype=float).ravel()
            if not np.allclose(bias[:6], EXPECTED_BIAS, atol=0.02):
                raise RuntimeError(f"起点偏置 {bias} 不是 14488 / 700 ms")
        finally:
            engine = sim_cfg.get("engine")
            if hasattr(engine, "close"):
                try:
                    engine.close()
                except Exception:
                    pass
        summary = summarize_episode(
            trace, max_steps=steps,
            cutoff_ms=float(sim_cfg.get("cutoff_ms") or CUTOFF_MS))
        summary.update({
            "shot": int(spec["shot"]),
            "target_mode": spec.get("target_mode", ""),
            "apply_noise": bool(spec.get("apply_noise", False)),
            "start_ms": int(spec.get("start_ms", 700)),
            "eval_seed": seed,
            "max_steps": steps,
        })
        return _decorate(summary, job)

    items = [(job, ports[index % len(ports)]) for index, job in enumerate(jobs)]
    if len(ports) <= 1:
        return [one(item) for item in items]
    rows = []
    width = len(ports)
    for start in range(0, len(items), width):
        with ThreadPoolExecutor(max_workers=width) as pool:
            rows.extend(pool.map(one, items[start:start + width]))
    return rows


def _matches_fast_eval(rows: list[dict], reference: dict[int, dict]) -> list[str]:
    problems = []
    for row in rows:
        start = int(row["start_ms"])
        ref = reference.get(start)
        if ref is None:
            problems.append(f"起点 {start} 没有第 15 轮快验对照")
            continue
        if int(row.get("plant_error") or 0):
            problems.append(f"起点 {start} 植物错误")
        if int(row.get("survived") or 0) != int(float(ref.get("survived") or 0)):
            problems.append(
                f"起点 {start} 存活 {row.get('survived')}，快验是 {ref.get('survived')}")
        try:
            got = float(row.get("e_bar"))
            expect = float(ref.get("e_bar"))
        except (TypeError, ValueError):
            problems.append(f"起点 {start} ē 无法比较")
            continue
        if not np.isfinite(got) or abs(got - expect) > 1e-4:
            problems.append(f"起点 {start} ē {got}，快验 {expect}")
        if int(row.get("obs_delay_steps") or 0) != 4:
            problems.append(f"起点 {start} 延迟步 {row.get('obs_delay_steps')}，不是 4")
    return problems


def _write_rows(path: Path, rows: list[dict]) -> None:
    fields = [
        "iteration", "checkpoint", "offset_scale", "offset_sign", "offset_v",
        "start_ms", "eval_seed", "survived", "steps", "fail_kind", "plant_error",
        "e_bar", "bias_r0_flat_mm", "bias_a_flat_mm", "pf3_peak_kA", "pf3_peak_ratio",
        "bias_rmin_flat_mm", "bias_rmax_flat_mm", "obs_delay_steps", "apply_noise",
        "time_end_ms", "shot", "target_mode",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _finite(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number


def _json_number(value):
    number = _finite(value)
    if number != number:
        return None
    return number


def summarize_groups(rows: list[dict]) -> list[dict]:
    groups = []
    for iteration, _name in CHECKPOINTS:
        for scale, sign in OFFSET_CASES:
            mine = [
                row for row in rows
                if int(row.get("iteration") or 0) == iteration
                and float(row.get("offset_scale")) == scale
                and int(row.get("offset_sign") or 0) == sign
            ]
            alive = [row for row in mine if int(row.get("survived") or 0) == 1]
            errors = [_finite(row.get("e_bar")) for row in alive]
            errors = [value for value in errors if value == value]
            groups.append({
                "iteration": iteration,
                "offset_scale": scale,
                "offset_sign": sign,
                "n_alive": len(alive),
                "n_total": len(mine),
                "e4": float(np.mean(errors)) if errors else None,
                "starts": [
                    {
                        "start_ms": int(row["start_ms"]),
                        "seed": int(row["eval_seed"]),
                        "survived": int(row.get("survived") or 0),
                        "steps": int(row.get("steps") or 0),
                        "fail_kind": row.get("fail_kind") or "",
                        "e_bar": None if int(row.get("survived") or 0) != 1
                        else _json_number(row.get("e_bar")),
                        "bias_r0_flat_mm": _json_number(row.get("bias_r0_flat_mm")),
                        "bias_a_flat_mm": _json_number(row.get("bias_a_flat_mm")),
                        "pf3_peak_kA": _json_number(row.get("pf3_peak_kA")),
                    }
                    for row in sorted(mine, key=lambda item: int(item["start_ms"]))
                ],
            })
    return groups


def _alive_at(groups: list[dict], iteration: int, scale: float, sign: int) -> tuple[int, int]:
    picked = [
        group for group in groups
        if group["iteration"] == iteration
        and group["offset_scale"] == scale
        and group["offset_sign"] == sign
    ]
    return (
        sum(int(group["n_alive"]) for group in picked),
        sum(int(group["n_total"]) for group in picked),
    )


def judge(groups: list[dict]) -> str:
    """Read each sign separately. Deaths on only one sign are not both signs."""
    plus_early, plus_early_n = _alive_at(groups, 140, 1.0, 1)
    plus_late, plus_late_n = _alive_at(groups, 320, 1.0, 1)
    minus_early, minus_early_n = _alive_at(groups, 140, 1.0, -1)
    minus_late, minus_late_n = _alive_at(groups, 320, 1.0, -1)
    plus06_early, plus06_early_n = _alive_at(groups, 140, 0.6, 1)
    plus06_late, plus06_late_n = _alive_at(groups, 320, 0.6, 1)
    counts = (
        f"+1.0 第 140 轮 {plus_early}/{plus_early_n}、第 320 轮 {plus_late}/{plus_late_n}；"
        f"−1.0 第 140 轮 {minus_early}/{minus_early_n}、第 320 轮 {minus_late}/{minus_late_n}。"
    )
    if min(plus_early_n, plus_late_n, minus_early_n, minus_late_n) != 4:
        return counts + "条数不完整，不能判读。"
    parts = [counts]
    if plus_early <= 1 and plus_late >= 3:
        parts.append("正偏移 1.0 下第 140 轮大量死亡、第 320 轮存活，外移是为扛这个方向的大偏移付的代价。")
    elif plus_early >= 3 and minus_early >= 3:
        parts.append("第 140 轮在 ±1.0 下也能存活，外移不是存活需要，把上限收到约 0.6 的代价小。")
    else:
        parts.append("±1.0 没有同时落到方案的两种典型情形。")
    if minus_early >= 3:
        parts.append("负偏移 1.0 下第 140 轮本来就能活，外移不是这个方向的存活需要。")
    if plus06_early_n == 4 and plus06_late_n == 4 and plus06_early <= 1 and plus06_late >= 3:
        parts.append(
            f"正 0.6 同样是第 140 轮 {plus06_early}/{plus06_early_n}、"
            f"第 320 轮 {plus06_late}/{plus06_late_n}，把上限收到约 0.6 仍挡不住正偏移下的死亡。"
        )
    return "".join(parts)


def main() -> int:
    out = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    check = verify_offset_voltage()
    (out / "voltage_check.json").write_text(
        json.dumps(check, indent=2, ensure_ascii=False), encoding="utf-8")
    print("voltage_check_ok", json.dumps(check, ensure_ascii=False), flush=True)

    from .evaluate_suite import ensure_rllib_loaded
    from .profiles import apply_run_meta, build_config

    ensure_rllib_loaded()
    cfg = build_config(profile="full", start_plants=False, record=False)
    os.environ["DINA_PLANT_MODE"] = "native"
    apply_run_meta(cfg, RUN_DIR)
    bias = dict(cfg.simulator.action_bias or {})
    if not bias.get("enabled") or str(bias.get("map")) != "fixed_slope":
        raise RuntimeError(f"run_meta 动作映射不是 fixed_slope: {bias}")
    if int(cfg.simulator.obs_delay_steps) != 4:
        raise RuntimeError(f"观测延迟不是 4 步: {cfg.simulator.obs_delay_steps}")
    if str(cfg.simulator.obs_version) != "v7":
        raise RuntimeError(f"观测不是 v7: {cfg.simulator.obs_version}")

    from .evaluate_suite import fast_eval_specs

    specs = fast_eval_specs()
    if [int(spec["start_ms"]) for spec in specs] != [660, 700, 720, 740]:
        raise RuntimeError(f"快验起点不是 660/700/720/740: {specs}")
    if [int(spec["eval_seeds"][0]) for spec in specs] != [101, 102, 103, 104]:
        raise RuntimeError(f"快验种子不是 101–104: {specs}")
    if any(int(spec["max_steps"]) != 200 or not spec.get("apply_noise") for spec in specs):
        raise RuntimeError(f"快验不是 200 步带噪声: {specs}")

    def make_jobs(cases):
        jobs = []
        for iteration, name in CHECKPOINTS:
            checkpoint = RUN_DIR / "checkpoints" / "tune" / "trial-0" / name
            if not checkpoint.is_dir():
                raise FileNotFoundError(checkpoint)
            for scale, sign in cases:
                offset = offset_vector(scale, sign)
                for spec in specs:
                    jobs.append({
                        "iteration": iteration,
                        "checkpoint": str(checkpoint),
                        "name": name,
                        "scale": float(scale),
                        "sign": int(sign),
                        "offset": offset,
                        "spec": spec,
                        "seed": int(spec["eval_seeds"][0]),
                    })
        return jobs

    ports = pick_ports(N_PLANTS)
    (out / "ports.txt").write_text("\n".join(str(port) for port in ports) + "\n", encoding="utf-8")
    print("ports", ports, flush=True)
    procs = start_plants(ports, out)
    (out / "plant_pids.txt").write_text(
        "\n".join(f"{port} {pid}" for port, pid in procs) + "\n", encoding="utf-8")
    endpoints = [f"127.0.0.1:{port}" for port in ports]
    rows: list[dict] = []
    try:
        zero_rows = run_offset_jobs(cfg, make_jobs(((0.0, 0),)), endpoints)
        rows.extend(zero_rows)
        _write_rows(out / "episodes.csv", rows)
        problems = []
        for iteration, name in CHECKPOINTS:
            mine = [row for row in zero_rows if int(row["iteration"]) == iteration]
            problems.extend(
                f"第 {iteration} 轮 {item}" for item in _matches_fast_eval(mine, _reference_fast(name)))
        if problems:
            (out / "scale0_mismatch.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
            print("scale0_mismatch", problems, flush=True)
            raise RuntimeError("尺度 0 与第 15 轮快验不一致，停止其余扫描")
        print("scale0_ok", flush=True)
        rest = run_offset_jobs(cfg, make_jobs(OFFSET_CASES[1:]), endpoints)
        rows.extend(rest)
        _write_rows(out / "episodes.csv", rows)
        print(f"scan_rows {len(rows)}", flush=True)
    finally:
        stop_plants(procs)
    groups = summarize_groups(rows)
    verdict = judge(groups)
    payload = {"groups": groups, "verdict": verdict, "n_rows": len(rows)}
    (out / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(verdict, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
