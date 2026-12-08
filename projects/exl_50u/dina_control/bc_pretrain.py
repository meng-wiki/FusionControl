"""Distil the v1 teacher (8-d observation) into a v2 student (DAgger).

Round 0 executes the teacher plus Gaussian action noise (DART); later rounds
execute the current student. Every visited state is labelled with the teacher
action computed from the same step's v1 observation. The student has exactly
the layout of the PPO policy network (RLlib FullyConnectedNetwork with
free_log_std), so its state_dict loads straight into the PPO policy.

The teacher was trained with PF3/PF4 open; its PF3=PF4 output never reached the
plant. Its label on that channel is replaced by 0 V. With PF3/PF4 connected
(default) the student learns to hold 0 V there and PPO may move away from it.

    python -m projects.exl_50u.dina_control.bc_pretrain --out <dir> \
        --ports 5560-5589 --rounds 3 --episodes-per-round 30
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .references import EVAL_SHOT, TRAIN_SHOTS

LOG_STD_BC = math.log(0.10)


def _parse_ports(text: str) -> list[int]:
    raw = str(text).strip()
    if "-" in raw and "," not in raw:
        lo, hi = raw.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in raw.split(",") if part.strip()]


def student_model(obs_dim: int, action_dim: int = 6, hiddens=(64, 64)):
    """Same class and config as the PPO policy model in default_ray."""
    import gymnasium as gym
    from ray.rllib.models.catalog import MODEL_DEFAULTS
    from ray.rllib.models.torch.fcnet import FullyConnectedNetwork

    config = dict(MODEL_DEFAULTS)
    config.update({
        "fcnet_hiddens": list(hiddens), "fcnet_activation": "tanh",
        "vf_share_layers": False, "free_log_std": True,
    })
    obs_space = gym.spaces.Box(-np.inf, np.inf, (int(obs_dim),), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (int(action_dim),), np.float32)
    return FullyConnectedNetwork(obs_space, act_space, 2 * int(action_dim), config, "bc_student")


def student_mean(model, obs: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        logits, _ = model({"obs": torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)})
    return logits[:, : logits.shape[1] // 2].numpy()


def load_teacher(path: str):
    from ray.rllib.policy.policy import Policy

    teacher = Policy.from_checkpoint(str(Path(path).expanduser().resolve()))
    shape = getattr(teacher.observation_space, "shape", None)
    if not shape or int(shape[0]) != 8:
        raise RuntimeError(f"教师观测维度应为 8，得到 {shape}")
    return teacher


def teacher_label(teacher, obs_v1) -> np.ndarray:
    from .default_ray import PF34_PAIR, volt_to_normalized

    out = teacher.compute_single_action(np.asarray(obs_v1, dtype=np.float32), explore=False)
    action = np.clip(np.asarray(out[0] if isinstance(out, tuple) else out, dtype=float).ravel(), -1, 1)
    action[PF34_PAIR] = volt_to_normalized(0.0, PF34_PAIR)
    return action


def make_env(port: int, shot: int, steps: int, seed: int, pf34: bool):
    from .dina_simulator import DinaSimulator
    from .engine_factory import make_engine
    from .default_ray import ACTION_MAX, ACTION_MIN

    port = int(port or 0)
    host = {
        "predictor": {"host": "127.0.0.1", "port": port, "timeout": 600.0,
                      "action_dim": 11, "auto_connect": False},
        "trainer": {"debugging": {"seed": int(seed)}},
    }
    engine = make_engine(host, port=port, shot=int(shot))
    sim = DinaSimulator(name=f"bc_{shot}", config={
        "engine": engine, "obs_version": "v2", "shot": int(shot), "fixed_shot": int(shot),
        "train_shots": [int(shot)], "is_evaluation": True, "apply_obs_noise": False,
        "apply_obs_delay": True, "target_mode": "table", "max_steps": int(steps),
        "base_max_steps": int(steps), "full_max_steps": int(steps),
        "start_ms_choices": [700], "reward_scale": 0.01, "seed": int(seed),
        "pf34_enabled": bool(pf34), "physics_dr": {"enabled": False},
        "action_operators": [{"name": "rescale", "params": {
            "min_value": list(ACTION_MIN), "max_value": list(ACTION_MAX), "forward_mode": False}}],
        "ignore_curriculum_file": True,
    })
    return sim, engine


def rollout(job: dict) -> dict:
    """One episode. mode = teacher (with noise) or student."""
    teacher = load_teacher(job["teacher_path"])
    sim, engine = make_env(job["port"], job["shot"], job["steps"], job["seed"], job["pf34"])
    rng = np.random.default_rng(int(job["seed"]))
    student = job.get("student")
    xs, ys = [], []
    alive = 0
    ip_tail = []
    try:
        obs, _ = sim.reset(seed=int(job["seed"]))
        for _ in range(int(job["steps"])):
            label = teacher_label(teacher, sim._last_obs_v1)
            xs.append(np.asarray(obs, dtype=np.float32))
            ys.append(label.astype(np.float32))
            if student is None:
                act = np.clip(label + rng.normal(0.0, float(job["noise"]), size=label.size), -1, 1)
            else:
                act = np.clip(student_mean(student, obs)[0], -1, 1)
            obs, _r, term, trunc, info = sim.step(act)
            if info.get("failure") or term:
                break
            alive += 1
            t = float(info.get("time_ms", 0.0) or 0.0)
            if 800.0 <= t <= 900.0:
                ip_tail.append(float(info.get("Ip", 0.0)) / 1000.0)
            if trunc:
                break
    finally:
        if hasattr(engine, "close"):
            engine.close()
    return {"x": xs, "y": ys, "steps": alive, "shot": job["shot"],
            "survived": alive >= int(job["steps"]),
            "ip_800_900": float(np.mean(ip_tail)) if ip_tail else float("nan")}


def train_student(model, x: np.ndarray, y: np.ndarray, weight: np.ndarray,
                  epochs: int = 200, lr: float = 1e-3, batch: int = 256, seed: int = 0) -> dict:
    import torch

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(x))
    n_val = max(int(0.15 * len(x)), 1)
    val, tr = order[:n_val], order[n_val:]
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    wt = torch.as_tensor(weight, dtype=torch.float32)
    params = [p for name, p in model.named_parameters()
              if not name.startswith("_value") and "log_std" not in name]
    opt = torch.optim.Adam(params, lr=float(lr))
    for _ in range(int(epochs)):
        rng.shuffle(tr)
        for start in range(0, len(tr), int(batch)):
            idx = torch.as_tensor(tr[start:start + int(batch)])
            logits, _ = model({"obs": xt[idx]})
            mean = logits[:, : y.shape[1]]
            loss = (((mean - yt[idx]) * wt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits, _ = model({"obs": xt[val]})
        pred = logits[:, : y.shape[1]].numpy()
    target = y[val]
    ss_res = float((((pred - target) * weight) ** 2).sum())
    ss_tot = float((((target - target.mean(0)) * weight) ** 2).sum()) + 1e-12
    return {"r2": 1.0 - ss_res / ss_tot, "n_train": int(len(tr)), "n_val": int(n_val)}


def set_log_std(model, value: float = LOG_STD_BC) -> None:
    import torch

    for name, param in model.named_parameters():
        if name.endswith("log_std"):
            with torch.no_grad():
                param.fill_(float(value))


def load_student_into_algorithm(algorithm, path: str) -> None:
    """Called from DinaTrainCallback.on_algorithm_init when init_from_bc is set."""
    import torch

    policy = algorithm.get_policy()
    state = torch.load(str(path), map_location="cpu")
    try:
        missing, unexpected = policy.model.load_state_dict(state, strict=False)
    except RuntimeError as exc:
        raise RuntimeError(
            f"BC 学生网络与 PPO 策略结构不一致（检查 --hidden 与 DINA_PF34 是否和 bc_pretrain 时相同）: {exc}"
        ) from exc
    bad = [k for k in missing if not k.startswith("_value")]
    if bad or unexpected:
        raise RuntimeError(f"BC 学生网络与 PPO 策略结构不一致: missing={bad} unexpected={unexpected}")
    set_log_std(policy.model, LOG_STD_BC)
    group = getattr(algorithm, "env_runner_group", None)
    if group is not None and hasattr(group, "sync_weights"):
        group.sync_weights(timeout_seconds=120.0)
    print(f"bc student loaded from {path} (log_std={LOG_STD_BC:.3f})", flush=True)


def run(args) -> dict:
    import torch

    from .default_ray import pf34_enabled, teacher_path
    from .obs_v2 import obs_dim, DEFAULT_BLOCKS

    pf34 = pf34_enabled(args.pf34) if args.pf34 else pf34_enabled()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dim = obs_dim(DEFAULT_BLOCKS, pf34=pf34)
    hiddens = tuple(int(v) for v in str(args.hidden).split(",") if v.strip())
    model = student_model(dim, hiddens=hiddens)
    ports = _parse_ports(args.ports)
    shots = [int(s) for s in str(args.shots).split(",") if s.strip()]
    tpath = args.teacher_path or teacher_path()
    weight = np.ones(6, dtype=np.float32)
    xs, ys = [], []
    history = []
    for rnd in range(int(args.rounds)):
        jobs = []
        for i in range(int(args.episodes_per_round)):
            jobs.append({
                "port": ports[i % len(ports)], "shot": shots[i % len(shots)],
                "steps": int(args.steps), "seed": 1000 * rnd + i, "pf34": pf34,
                "teacher_path": tpath, "noise": float(args.noise),
                "student": None if rnd == 0 else model,
            })
        with ThreadPoolExecutor(max_workers=min(len(jobs), len(ports))) as pool:
            results = list(pool.map(rollout, jobs))
        for res in results:
            xs.extend(res["x"])
            ys.extend(res["y"])
        x = np.asarray(xs, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float32)
        model = student_model(dim, hiddens=hiddens)
        fit = train_student(model, x, y, weight, epochs=int(args.epochs), seed=rnd)
        history.append({
            "round": rnd, "samples": int(len(x)), "r2": fit["r2"],
            "survived": float(np.mean([r["survived"] for r in results])),
            "mean_steps": float(np.mean([r["steps"] for r in results])),
        })
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
    set_log_std(model, LOG_STD_BC)
    torch.save(model.state_dict(), out / "student.pt")
    check = rollout({
        "port": ports[0], "shot": int(args.check_shot), "steps": int(args.steps), "seed": 7,
        "pf34": pf34, "teacher_path": tpath, "noise": 0.0, "student": model,
    })
    report = {
        "obs_dim": dim, "pf34_enabled": pf34, "hidden": list(hiddens), "teacher_path": tpath, "rounds": history,
        "closed_loop": {"shot": int(args.check_shot), "steps": check["steps"],
                        "survived": bool(check["survived"]), "ip_800_900": check["ip_800_900"]},
        "student": str(out / "student.pt"),
    }
    ok = (history[-1]["r2"] >= 0.8 and check["survived"]
          and math.isfinite(check["ip_800_900"]) and check["ip_800_900"] >= 450.0)
    report["ok"] = bool(ok)
    (out / "bc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ports", default="5560-5589")
    parser.add_argument("--shots", default=",".join(str(s) for s in TRAIN_SHOTS))
    parser.add_argument("--check-shot", type=int, default=EVAL_SHOT)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--episodes-per-round", type=int, default=30)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--teacher-path", default="")
    parser.add_argument("--pf34", default=None, choices=["on", "off"])
    parser.add_argument("--hidden", default="64,64", help="必须与训练时的 fcnet_hiddens 一致")
    args = parser.parse_args(argv)
    if args.pf34:
        os.environ["DINA_PF34"] = "1" if args.pf34 == "on" else "0"
    report = run(args)
    print(json.dumps({"ok": report["ok"], "closed_loop": report["closed_loop"],
                      "r2": report["rounds"][-1]["r2"]}, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
