"""Profile overlays and the canonical training entry point."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from .obs_v2 import DEFAULT_BLOCKS, obs_dim
from .references import ALL_500KA_SHOTS, EVAL_SHOT, TRAIN_SHOTS

# None keeps the value default_ray derived from the environment: the fixed batch
# (DINA_TRAIN_BATCH, 6000), fragment = batch / runners, DINA_MINIBATCH, DINA_NUM_EPOCHS.
PROFILES = {
    "smoke-surrogate": {
        "plant_mode": "surrogate",
        "num_plants": None,
        "base_max_steps": 30,
        "full_max_steps": 60,
        "rollout_fragment_length": 30,
        "train_batch_size": 120,
        "minibatch_size": 60,
        "num_epochs": 2,
        "fcnet_hiddens": [16, 16],
        "num_iters": 3,
        "curriculum_mode": "linear",
        "curriculum_ramp_iters": 2,
        "checkpoint_frequency": 1,
        "diag_steps": 60,
        "stop_rules": False,
    },
    "smoke-dina": {
        "plant_mode": "native",
        "num_plants": 4,
        "base_max_steps": 25,
        "full_max_steps": 25,
        "rollout_fragment_length": 25,
        "train_batch_size": 50,
        "minibatch_size": 25,
        "num_epochs": 2,
        "fcnet_hiddens": [16, 16],
        "num_iters": 2,
        "curriculum_mode": "fixed",
        "curriculum_level": 0.5,
        "checkpoint_frequency": 1,
        "diag_steps": 30,
        "stop_rules": False,
    },
    "medium": {
        "plant_mode": "native",
        "num_plants": 32,
        "base_max_steps": 200,
        "full_max_steps": 400,
        "rollout_fragment_length": None,
        "train_batch_size": None,
        "minibatch_size": None,
        "num_epochs": None,
        "fcnet_hiddens": [64, 64],
        "num_iters": 30,
        "curriculum_mode": "gated",
        "checkpoint_frequency": 10,
        "diag_steps": 200,
        "stop_rules": True,
    },
    "full": {
        "plant_mode": "native",
        "num_plants": 32,
        "base_max_steps": 200,
        "full_max_steps": 540,
        "rollout_fragment_length": None,
        "train_batch_size": None,
        "minibatch_size": None,
        "num_epochs": None,
        "fcnet_hiddens": [64, 64],
        "num_iters": 625,
        "curriculum_mode": "linear_steps",
        "checkpoint_frequency": 5,
        "diag_steps": 200,
        "stop_rules": True,
    },
}


def fold_split(fold: int, shots=ALL_500KA_SHOTS):
    shots = list(shots)
    index = int(fold)
    if index < 0 or index >= len(shots):
        raise ValueError(f"fold 必须在 0..{len(shots) - 1}，得到 {fold}")
    val = shots[index]
    train = [shot for shot in shots if shot != val]
    return train, val


def _plant_count(spec: dict, num_plants: int | None) -> int | None:
    if num_plants is not None:
        return int(num_plants)
    env = os.environ.get("DINA_NUM_PLANTS", "").strip()
    if env:
        return max(int(env), 2)
    value = spec.get("num_plants")
    return None if value is None else int(value)


def runners_fixed() -> bool:
    """Multi-node runs size the runners from the endpoint list, not the plant count."""
    return bool(os.environ.get("DINA_PLANT_ENDPOINTS", "").strip()
                or os.environ.get("DINA_NUM_ENV_RUNNERS", "").strip())


def apply_profile(cfg, profile: str, *, num_plants: int | None = None):
    spec = PROFILES[profile]
    plants = _plant_count(spec, num_plants)
    sim = cfg.simulator
    sim.base_max_steps = int(spec["base_max_steps"])
    sim.full_max_steps = int(spec["full_max_steps"])
    sim.max_steps = int(spec["base_max_steps"])
    sim.diag_steps = int(spec["diag_steps"])
    sim.curriculum_mode = spec["curriculum_mode"]
    sim.curriculum_ramp_iters = int(spec.get("curriculum_ramp_iters", 60))
    sim.curriculum_step = float(spec.get("curriculum_step", 0.25))
    sim.curriculum_score_gate = float(spec.get("curriculum_score_gate", 65.0))
    sim.curriculum_early_gate = float(spec.get("curriculum_early_gate", 0.10))
    if "curriculum_level" in spec:
        sim.curriculum_level = float(spec["curriculum_level"])
    sim.stop_rules = bool(spec["stop_rules"])
    runners = cfg.trainer.env_runners
    training = cfg.trainer.training
    from .default_ray import fixed_train_batch, ray_cpu_slots
    from .multinode import fragment_for
    if plants is not None and spec["plant_mode"] != "surrogate" and not runners_fixed():
        runners.num_env_runners = ray_cpu_slots(plants)
        runners.num_cpus_per_env_runner = 1
    if spec["rollout_fragment_length"] is not None:
        runners.rollout_fragment_length = int(spec["rollout_fragment_length"])
    elif os.environ.get("DINA_FRAGMENT", "").strip():
        runners.rollout_fragment_length = max(int(os.environ["DINA_FRAGMENT"]), 1)
    else:
        runners.rollout_fragment_length = fragment_for(
            fixed_train_batch(), runners.num_env_runners)
    if spec["train_batch_size"] is not None:
        training.train_batch_size = int(spec["train_batch_size"])
    else:
        training.train_batch_size = fixed_train_batch()
    if spec["minibatch_size"] is not None:
        training.minibatch_size = int(spec["minibatch_size"])
    if spec["num_epochs"] is not None:
        training.num_epochs = int(spec["num_epochs"])
    training.model.fcnet_hiddens = list(spec["fcnet_hiddens"])
    custom = getattr(training.model, "custom_model_config", None)
    smooth = custom.get("smooth") if custom is not None and hasattr(custom, "get") else None
    if smooth is not None:
        from .asymmetric_critic import TEMPORAL_COEFF, TEMPORAL_DEADBAND
        if "temporal_coeff" not in smooth:
            smooth["temporal_coeff"] = float(TEMPORAL_COEFF)
        if "temporal_deadband" not in smooth:
            smooth["temporal_deadband"] = float(TEMPORAL_DEADBAND)
    cfg.trainer.checkpoint.checkpoint_frequency = int(spec["checkpoint_frequency"])
    cfg.trainer.checkpoint.num_to_keep = None
    if str(profile) == "full":
        from .default_ray import iters_for_budget
        n_iters = iters_for_budget()
    else:
        n_iters = int(spec["num_iters"]) if spec.get("num_iters") else 0
    if n_iters:
        cfg.trainer.num_iters = int(n_iters)
        cfg.trainer.run.stop_iters = int(n_iters)
    cfg.profile_name = profile
    return cfg


def _parse_blocks(text: str | None):
    if not text:
        return list(DEFAULT_BLOCKS)
    return [part.strip() for part in str(text).split(",") if part.strip()]


def _parse_floats(text: str):
    return tuple(float(part) for part in str(text).split(",") if part.strip())


def _parse_ints(text: str):
    return [int(part) for part in str(text).split(",") if part.strip()]


def apply_cli(cfg, **kwargs):
    """Command-line values win over the profile and the environment."""
    sim = cfg.simulator
    if kwargs.get("obs_version"):
        sim.obs_version = str(kwargs["obs_version"])
    if kwargs.get("obs_blocks"):
        sim.obs_blocks = _parse_blocks(kwargs["obs_blocks"])
    if kwargs.get("pf34") is not None:
        from .default_ray import default_residual_scale, pf34_enabled
        on = pf34_enabled(kwargs["pf34"])
        sim.pf34_enabled = on
        cfg.pf34_enabled = on
        os.environ["DINA_PF34"] = "1" if on else "0"
        residual = dict(getattr(sim, "residual", {}) or {})
        if not kwargs.get("residual_scale"):
            residual["scale_v"] = default_residual_scale(on)
        sim.residual = residual
    pf34 = bool(getattr(sim, "pf34_enabled", True))
    from .default_ray import action_bias_config, action_bias_enabled, observation_dim_for, sync_obs_model
    cfg.observation_dim = observation_dim_for(
        str(getattr(sim, "obs_version", "v2")),
        list(getattr(sim, "obs_blocks", DEFAULT_BLOCKS)), pf34)
    if kwargs.get("action_bias") is not None:
        sim.action_bias = action_bias_config(
            str(kwargs["action_bias"]).lower() in ("1", "on", "true"))
    elif kwargs.get("obs_version"):
        sim.action_bias = action_bias_config(action_bias_enabled(str(sim.obs_version)))
    if kwargs.get("cutoff_ms") is not None:
        sim.cutoff_ms = float(kwargs["cutoff_ms"])
    sim.observation_dim = cfg.observation_dim
    cfg.controller.observation_dim = cfg.observation_dim
    eval_cfg = getattr(cfg.trainer, "evaluation", None)
    if eval_cfg is not None:
        env_config = eval_cfg.evaluation_config.get("env_config")
        if isinstance(env_config, dict):
            env_config["obs_version"] = str(sim.obs_version)
            env_config["observation_dim"] = int(cfg.observation_dim)
            env_config["obs_blocks"] = list(getattr(sim, "obs_blocks", []))
            env_config["pf34_enabled"] = pf34
            env_config["action_bias"] = dict(getattr(sim, "action_bias", {}) or {})
            env_config["cutoff_ms"] = float(getattr(sim, "cutoff_ms", 1200.0))
    sync_obs_model(cfg)
    if kwargs.get("target_mode"):
        sim.target_mode = str(kwargs["target_mode"])
        if sim.target_mode in ("two_phase", "two_phase_only"):
            from .default_ray import two_phase_target_rand
            if "p_start_offset" not in dict(sim.target_rand):
                sim.target_rand = two_phase_target_rand()
    if kwargs.get("ip_scale_l1"):
        lo, hi = _parse_floats(kwargs["ip_scale_l1"])
        rand = dict(sim.target_rand)
        rand["ip_scale_l1"] = (lo, hi)
        sim.target_rand = rand
    if kwargs.get("physics_dr"):
        from .default_ray import parse_physics_dr
        sim.physics_dr = parse_physics_dr(kwargs["physics_dr"])
    if kwargs.get("start_ms"):
        sim.start_ms_choices = _parse_ints(kwargs["start_ms"])
    if kwargs.get("curriculum"):
        sim.curriculum_mode = str(kwargs["curriculum"])
    if kwargs.get("horizon"):
        base, full = _parse_ints(kwargs["horizon"])
        sim.base_max_steps = int(base)
        sim.full_max_steps = int(full)
        sim.max_steps = int(base)
    if kwargs.get("residual"):
        from .default_ray import default_residual_scale, teacher_path
        mode = str(kwargs["residual"]).lower()
        enabled = mode in ("pid", "teacher")
        previous = dict(getattr(sim, "residual", {}) or {})
        sim.residual = {
            "enabled": enabled,
            "base": mode if enabled else "none",
            "scale_v": list(previous.get("scale_v") or default_residual_scale(pf34)),
            "pid_gains": str(previous.get("pid_gains") or ""),
            "teacher_path": str(previous.get("teacher_path") or teacher_path()),
        }
    if kwargs.get("teacher_path"):
        residual = dict(getattr(sim, "residual", {}) or {})
        residual["teacher_path"] = str(kwargs["teacher_path"])
        sim.residual = residual
    if kwargs.get("init_from_bc"):
        sim.init_from_bc = str(kwargs["init_from_bc"])
    if kwargs.get("pid_gains"):
        residual = dict(getattr(sim, "residual", {}) or {})
        residual["pid_gains"] = str(kwargs["pid_gains"])
        sim.residual = residual
    if kwargs.get("residual_scale"):
        residual = dict(getattr(sim, "residual", {}) or {})
        residual["scale_v"] = [float(part) for part in str(kwargs["residual_scale"]).split(",") if part.strip()]
        sim.residual = residual
    if kwargs.get("init_cs_v") is not None:
        sim.init_cs_volt = float(kwargs["init_cs_v"])
    if kwargs.get("ip_rate_max") is not None:
        rand = dict(sim.target_rand)
        rand["ip_rate_max_kA_per_ms"] = float(kwargs["ip_rate_max"])
        sim.target_rand = rand
    if kwargs.get("train_shots"):
        shots = _parse_ints(kwargs["train_shots"])
        cfg.train_shots = shots
        sim.train_shots = shots
    if kwargs.get("val_shot") is not None:
        cfg.eval_shot = int(kwargs["val_shot"])
    if kwargs.get("fold") is not None:
        train, val = fold_split(int(kwargs["fold"]))
        cfg.train_shots = train
        sim.train_shots = train
        cfg.eval_shot = int(val)
    if kwargs.get("num_iters") is not None:
        cfg.trainer.num_iters = int(kwargs["num_iters"])
        cfg.trainer.run.stop_iters = int(kwargs["num_iters"])
    if kwargs.get("hidden"):
        cfg.trainer.training.model.fcnet_hiddens = _parse_ints(kwargs["hidden"])
    if kwargs.get("lr") is not None:
        cfg.trainer.training.lr = float(kwargs["lr"])
    if kwargs.get("seed") is not None:
        cfg.trainer.debugging.seed = int(kwargs["seed"])
        sim.seed = int(kwargs["seed"])
    return cfg


def _curriculum_levels() -> list:
    from .curriculum import LEVELS
    return [dict(spec) for spec in LEVELS]


def config_fingerprint(cfg) -> str:
    sim = cfg.simulator.to_dict() if hasattr(cfg.simulator, "to_dict") else dict(cfg.simulator)
    trainer = cfg.trainer.to_dict() if hasattr(cfg.trainer, "to_dict") else dict(cfg.trainer)
    payload = {
        "observation_dim": int(getattr(cfg, "observation_dim", 0)),
        "obs_version": sim.get("obs_version"),
        "integral": sim.get("integral"),
        "obs_blocks": sim.get("obs_blocks"),
        "target_mode": sim.get("target_mode"),
        "target_rand": sim.get("target_rand"),
        "physics_dr": sim.get("physics_dr"),
        "start_ms_choices": sim.get("start_ms_choices"),
        "base_max_steps": sim.get("base_max_steps"),
        "full_max_steps": sim.get("full_max_steps"),
        "residual": sim.get("residual"),
        "pf34_enabled": sim.get("pf34_enabled"),
        "pf34_res_ohm": sim.get("pf34_res_ohm"),
        "init_from_bc": sim.get("init_from_bc"),
        "init_cs_volt": sim.get("init_cs_volt"),
        "dref_tau_ms": sim.get("dref_tau_ms"),
        "terminal_schedule": sim.get("terminal_schedule"),
        "early_replay": sim.get("early_replay"),
        "critic_obs": sim.get("critic_obs"),
        "curriculum_mode": sim.get("curriculum_mode"),
        "curriculum_levels": _curriculum_levels(),
        "action_bias": sim.get("action_bias"),
        "cutoff_ms": sim.get("cutoff_ms"),
        "train_shots": list(getattr(cfg, "train_shots", [])),
        "eval_shot": int(getattr(cfg, "eval_shot", EVAL_SHOT)),
        "hidden": ((trainer.get("training") or {}).get("model") or {}).get("fcnet_hiddens"),
        "policy_smooth": (((trainer.get("training") or {}).get("model") or {})
                          .get("custom_model_config") or {}).get("smooth"),
        "lr": (trainer.get("training") or {}).get("lr"),
        "lr_schedule": (trainer.get("training") or {}).get("lr_schedule"),
        "seed": (trainer.get("debugging") or {}).get("seed"),
        "profile": getattr(cfg, "profile_name", ""),
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def git_revision(root: Path | None = None) -> dict:
    """Head commit plus whether tracked files differ from that commit."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return {"head": "", "dirty": False, "diff_sha256": "", "diff": "", "path": str(root),
                "error": "not a git checkout"}

    def _run(*args):
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()

    try:
        head = _run("rev-parse", "HEAD")
        dirty = bool(_run("status", "--porcelain", "--untracked-files=no"))
        diff = _run("diff", "HEAD") if dirty else ""
        digest = hashlib.sha256(diff.encode()).hexdigest() if dirty else ""
        return {"head": head, "dirty": dirty, "diff_sha256": digest, "diff": diff,
                "path": str(root)}
    except (OSError, subprocess.CalledProcessError):
        return {"head": "", "dirty": False, "diff_sha256": "", "diff": ""}


def assign_run_dir(cfg, seed: int, run_tag: str) -> Path:
    digest = config_fingerprint(cfg)
    name = f"{run_tag}_s{int(seed)}_{digest[:8]}"
    base = Path(cfg.system.save_path)
    if base.name.startswith(run_tag) or base.name.endswith(digest[:8]):
        run_dir = base
    else:
        run_dir = base / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.system.save_path = str(run_dir)
    cfg.trainer.save_dir = str(run_dir)
    cfg.trainer.save_dir_exact = str(run_dir)
    cfg.trainer.run.storage_path = str(run_dir)
    cfg.run_dir = str(run_dir)
    cfg.cfghash = digest
    return run_dir


def write_run_meta(cfg, run_dir: Path, seed: int, run_tag: str) -> None:
    sim = cfg.simulator.to_dict() if hasattr(cfg.simulator, "to_dict") else dict(cfg.simulator)
    trainer = cfg.trainer.to_dict() if hasattr(cfg.trainer, "to_dict") else {}
    trainer.pop("callbacks", None)
    from .default_ray import dina_root
    revision = git_revision()
    diff = revision.pop("diff", "")
    if revision.get("dirty") and diff:
        (Path(run_dir) / "code.diff").write_text(diff, encoding="utf-8")
    dina_revision = git_revision(dina_root())
    dina_diff = dina_revision.pop("diff", "")
    if dina_revision.get("dirty") and dina_diff:
        (Path(run_dir) / "dina_code.diff").write_text(dina_diff, encoding="utf-8")
    payload = {
        "git": revision,
        "dina_git": dina_revision,
        "cfghash": config_fingerprint(cfg),
        "seed": int(seed),
        "run_tag": run_tag,
        "profile": getattr(cfg, "profile_name", ""),
        "observation_dim": int(getattr(cfg, "observation_dim", sim.get("observation_dim", 8))),
        "obs_version": sim.get("obs_version", "v1"),
        "obs_blocks": sim.get("obs_blocks"),
        "diag_steps": int(sim.get("diag_steps", sim.get("max_steps", 200))),
        "plant_mode": os.environ.get("DINA_PLANT_MODE", ""),
        "train_shots": list(getattr(cfg, "train_shots", TRAIN_SHOTS)),
        "eval_shot": int(getattr(cfg, "eval_shot", EVAL_SHOT)),
        "simulator": sim,
        "trainer": trainer,
    }
    if sim.get("integral"):
        payload["integral"] = sim.get("integral")
        payload["obs_version"] = sim.get("obs_version", "v7")
    from .curriculum import (
        ALL_STARTS, LEVELS, OFFSET_AMP, SCHEDULE_END_STEPS, START_WEIGHTS, TERMINAL,
        TRAIN_HORIZON_STEPS,
    )
    from .asymmetric_critic import SMOOTH_EXEMPT_COLS
    from .default_ray import LR_RULE, SMOOTH_EXEMPT_FROM_STEP, lr_budget_record
    from .evaluate_suite import FAST_HORIZON_STEPS
    from .rewards import BIAS_COEFF, BIAS_TAU_MS, SOFTPLUS
    payload["starts"] = [int(value) for value in ALL_STARTS]
    payload["start_weights"] = {
        str(int(key)): float(value) for key, value in START_WEIGHTS.items()
    }
    payload["train_horizon_steps"] = int(TRAIN_HORIZON_STEPS)
    payload["fast_horizon_steps"] = int(FAST_HORIZON_STEPS)
    payload["bias_tau_ms"] = float(BIAS_TAU_MS)
    payload["schedule"] = {
        "end_steps": int(SCHEDULE_END_STEPS),
        "offset_amp": [float(value) for value in OFFSET_AMP],
        "terminal_penalty": [float(value) for value in TERMINAL],
    }
    payload["bias_coeff"] = [float(value) for value in BIAS_COEFF]
    payload["softplus_bad"] = float(SOFTPLUS[0]["bad"])
    payload["lr_rule"] = dict(LR_RULE)
    payload["lr_budget"] = lr_budget_record()
    payload["smooth_exempt"] = {
        "cols": [int(col) for col in SMOOTH_EXEMPT_COLS],
        "from_step": int(SMOOTH_EXEMPT_FROM_STEP),
    }
    payload["kappa_bypass"] = {
        "from_step": int(SMOOTH_EXEMPT_FROM_STEP),
        "tail": True,
        "critic": False,
        "caps": "unperturbed",
    }
    payload["curriculum"] = {
        str(spec["name"]): {
            "level": float(spec["level"]),
            **(
                {"horizon_end_ms": int(spec["horizon_end_ms"])}
                if spec.get("horizon_end_ms") is not None else {}
            ),
        }
        for spec in LEVELS
    }
    schedule = ((trainer.get("training") or {}).get("lr_schedule"))
    if schedule:
        payload["lr_schedule"] = schedule
    from .start_bias import ORIGIN_MS, ORIGIN_SHOT, START_OFFSET_V, start_bias_volts
    try:
        volts = [float(v) for v in start_bias_volts(ORIGIN_SHOT, ORIGIN_MS)]
    except (FileNotFoundError, KeyError, OSError):
        volts = []
    payload["action_origin"] = {"shot": int(ORIGIN_SHOT), "ms": int(ORIGIN_MS), "volts": volts}
    box = current_voltage_box()
    payload["action_min"] = box["action_min"]
    payload["action_max"] = box["action_max"]
    payload["voltage_step_scale"] = box["voltage_step_scale"]
    payload["start_offset"] = {
        "amp_v": [float(v) for v in START_OFFSET_V],
        "level_scale": {
            str(spec["name"]): float(spec["start_offset_amp"])
            for spec in LEVELS if "start_offset_amp" in spec
        },
    }
    (Path(run_dir) / "run_meta.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    level = float(sim.get("curriculum_level", 0.0))
    curriculum = Path(run_dir) / "curriculum.json"
    curriculum.write_text(json.dumps({"level": level}), encoding="utf-8")
    cfg.simulator.curriculum_file = str(curriculum)
    from .curriculum import offset_amp, progress, terminal_penalty
    p0 = progress(0)
    schedule = {
        "p": p0,
        "level": p0 if str(sim.get("curriculum_mode")) == "linear_steps" else level,
        "offset_amp": float(offset_amp(p0)),
        "terminal_penalty": float(terminal_penalty(p0)),
        "lr_decay_start": None,
        "lr_decay_fail_ok_step": None,
        "env_steps": 0,
    }
    schedule_path = Path(run_dir) / "schedule.json"
    schedule_path.write_text(json.dumps(schedule, ensure_ascii=False), encoding="utf-8")
    cfg.simulator.schedule_file = str(schedule_path)


def build_config(profile: str = "full", *, seed: int = 0, run_tag: str = "main",
                 start_plants: bool = False, num_plants: int | None = None,
                 record: bool = True, **cli):
    """Build a config. Plants start only when start_plants is true and the mode is native/docker."""
    spec = PROFILES[str(profile)]
    mode = spec["plant_mode"]
    if not start_plants and mode in ("native", "docker"):
        mode = "off"
    os.environ["DINA_PLANT_MODE"] = mode
    explicit = num_plants if num_plants is not None else cli.get("num_plants")
    if str(profile) == "full":
        from .default_ray import budget_steps, formal_plant_count
        from .selection import E1_FACTOR, E1_PATIENCE, e1_count_from_iteration
        if budget_steps() == 1_200_000:
            e1_from = e1_count_from_iteration()
            if e1_from != 980 or E1_FACTOR != 0.98 or E1_PATIENCE != 6:
                raise ValueError(
                    "120 万步正式训练要求 DINA_E1_FROM_ITERATION=980，"
                    "系数为 0.98，耐心为 6。"
                    f"当前起算轮次 {e1_from}，系数 {E1_FACTOR}，耐心 {E1_PATIENCE}。")
        plants = formal_plant_count(explicit)
    else:
        plants = _plant_count(spec, explicit)
    previous_plants = os.environ.get("DINA_NUM_PLANTS")
    if plants is not None and mode == "native":
        os.environ["DINA_NUM_PLANTS"] = str(plants)
    os.environ["DINA_SEED"] = str(int(seed))
    from .default_ray import get_config

    cfg = get_config()
    apply_profile(cfg, profile, num_plants=plants)
    cli = dict(cli)
    cli["seed"] = int(seed)
    apply_cli(cfg, **{key: value for key, value in cli.items() if value is not None})
    if str(profile) == "full":
        from .default_ray import require_budget_iters, require_paper_batch
        require_paper_batch(int(cfg.trainer.training.train_batch_size))
        require_budget_iters(int(cfg.trainer.num_iters), source="训练轮数")
        raw_iters = os.environ.get("DINA_NUM_ITERS", "").strip()
        if raw_iters:
            require_budget_iters(int(raw_iters), source="DINA_NUM_ITERS")
    if record:
        run_dir = assign_run_dir(cfg, int(seed), run_tag)
        write_run_meta(cfg, run_dir, int(seed), run_tag)
    if previous_plants is None and "DINA_NUM_PLANTS" in os.environ and not start_plants:
        os.environ.pop("DINA_NUM_PLANTS", None)
    return cfg


RUN_META_SIM_KEYS = (
    "obs_version", "obs_blocks", "pf34_enabled", "pf34_res_ohm", "residual",
    "dref_tau_ms", "target_rand", "init_cs_volt", "obs_delay_steps",
    "action_bias", "cutoff_ms",
)


def current_voltage_box() -> dict:
    """The voltage box and the P_ΔV scale this code will actually apply."""
    from .default_ray import ACTION_MAX, ACTION_MIN
    from .voltage_step import voltage_step_scale
    return {
        "action_min": [float(value) for value in ACTION_MIN],
        "action_max": [float(value) for value in ACTION_MAX],
        "voltage_step_scale": [float(value) for value in voltage_step_scale(ACTION_MIN, ACTION_MAX)],
    }


def _require_voltage_box(meta: dict) -> None:
    """Refuse a run recorded without this box, or with a different one.

    Old weights were trained inside the CS box that stopped at +100 V.
    Evaluating them with the current box would silently change every voltage.
    """
    expected = current_voltage_box()
    for key, want in expected.items():
        if key not in meta:
            raise ValueError(
                f"run_meta.json 缺少 {key}。没有电压盒记录的旧权重不能用当前代码评估。")
        got = [float(value) for value in meta[key]]
        if len(got) != len(want) or any(abs(left - right) > 1e-6 for left, right in zip(got, want)):
            raise ValueError(
                f"run_meta.json 的 {key} 与当前代码不一致：记录 {got}，当前 {want}。"
                "作废的旧权重不能按新电压盒静默评估。")


def apply_run_meta(cfg, run_dir) -> None:
    """Copy the policy-facing simulator settings of a finished run onto cfg.

    Evaluation must see the same observation layout, PF3/PF4 wiring and
    residual base as training did, otherwise a checkpoint is misread.
    A run without ``action_min``, ``action_max`` and ``voltage_step_scale``,
    or with values that differ from this code, is refused.
    """
    meta = json.loads((Path(run_dir) / "run_meta.json").read_text(encoding="utf-8"))
    _require_voltage_box(meta)
    sim_meta = dict(meta.get("simulator") or {})
    for key in RUN_META_SIM_KEYS:
        if key in sim_meta:
            setattr(cfg.simulator, key, sim_meta[key])
    pf34 = bool(sim_meta.get("pf34_enabled", True))
    cfg.pf34_enabled = pf34
    os.environ["DINA_PF34"] = "1" if pf34 else "0"
    from .default_ray import observation_dim_for
    from .obs_v5 import resolved_obs_version
    version = resolved_obs_version(meta)
    cfg.simulator.obs_version = version
    if version in ("v5", "v6", "v7"):
        cfg.simulator.integral = dict(meta.get("integral") or sim_meta.get("integral") or {})
    else:
        try:
            del cfg.simulator["integral"]
        except (KeyError, TypeError):
            pass
    cfg.observation_dim = observation_dim_for(
        version, list(sim_meta.get("obs_blocks") or DEFAULT_BLOCKS), pf34)
    if "action_bias" not in sim_meta:
        # Runs recorded before the start bias existed trained without it.
        cfg.simulator.action_bias = {"enabled": False}
    cfg.simulator.observation_dim = cfg.observation_dim
