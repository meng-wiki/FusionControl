# -*- coding: utf-8 -*-
"""Ray RLlib defaults for EXL-50U DINA plant control."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import ml_collections

from .obs_v2 import DEFAULT_BLOCKS, obs_dim
from .references import (
    CUTOFF_MS, EVAL_SHOT, IP_RATE_MAX_KA_PER_MS, TARGET_KEYS, TRAIN_SHOTS, ka500_target,
)
from .rewards import TERMINAL_PENALTY, TERMINAL_SCHEDULE, reward_function_config

_TRUE = ("1", "true", "yes", "on")


def pf34_enabled(value=None) -> bool:
    """Whether PF3/PF4 are connected in the RL plant.

    Experiment and DINA calibration keep PF3/PF4 open. RL training, validation
    and test reconnect them by default (DINA_PF34=1). Set DINA_PF34=0 to
    reproduce the calibration wiring.
    """
    if value is None:
        value = os.environ.get("DINA_PF34", "1")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE


# PF3/PF4 voltage limit [V]. No supply rating is recorded in either repository.
# Evidence: PS3/PS4_UOUT reach -159 V in shot 14079 (machines/exl-50U/14079.csv),
# PF3-PF6 share 23 turns and the same cross-section (tokamak_config.dat), and the
# PF5/PF6 pair already uses +-172 V. Override with DINA_PF34_VLIM after checking
# the power-supply rating.
PF34_VLIM_DEFAULT = 172.0
PF34_RES_OHM_DEFAULT = 0.00277


def pf34_vlim() -> float:
    raw = os.environ.get("DINA_PF34_VLIM", "").strip()
    return float(raw) if raw else PF34_VLIM_DEFAULT


def pf34_res_ohm() -> float:
    raw = os.environ.get("DINA_PF34_RES_OHM", "").strip()
    return float(raw) if raw else PF34_RES_OHM_DEFAULT


# CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10. Each PF pair shares one action.
ACTION_MIN = [-1499, -230, -pf34_vlim(), -172, -348, -348]
ACTION_MAX = [100, 230, pf34_vlim(), 172, 348, 348]
PF34_PAIR = 2
PF34_COILS = (3, 4)
PLANT_ACTION_DIM = 11
REWARD_SCALE = 0.005


def volt_to_normalized(volt: float, index: int = 0,
                       action_min=None, action_max=None) -> float:
    """Map one coil voltage in volts onto the normalized action box."""
    lo = ACTION_MIN if action_min is None else action_min
    hi = ACTION_MAX if action_max is None else action_max
    low = float(lo[index])
    high = float(hi[index])
    return (float(volt) - low) / (high - low) * 2.0 - 1.0


def zero_volt_action(action_min=None, action_max=None) -> list[float]:
    """Normalized action whose voltages are all 0 V.

    Action 0 is the voltage-box midpoint. CS is asymmetric, so 0 V is
    about 0.875, not 0. Symmetric PF coils stay at 0.
    """
    lo = ACTION_MIN if action_min is None else action_min
    hi = ACTION_MAX if action_max is None else action_max
    return [
        (0.0 - float(low)) / (float(high) - float(low)) * 2.0 - 1.0
        for low, high in zip(lo, hi)
    ]
# Default when DINA_NUM_PLANTS is unset: 30 rollout + 1 spare + 1 evaluation.
NATIVE_PLANT_COUNT = 32
# Native runs keep this batch so 48 plants do not change the PPO update.
FIXED_TRAIN_BATCH = 6000
TARGET_ENV_STEPS = 1_002_000
def dina_root() -> Path:
    """DINA checkout. Default: a DINA/ folder next to this FusionControl/ checkout."""
    raw = os.environ.get("DINA_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "DINA"


def fusioncontrol_root() -> Path:
    return Path(__file__).resolve().parents[3]


_PLANT_SERVER = dina_root() / "python" / "exl-50U" / "plant_server.py"
DEFAULT_TEACHER = (
    Path(__file__).resolve().parent / "results" / "DINA_RAY"
    / "EXL_50U_DINA_RL_ray_trainer_20260927_0714" / "best_eval"
    / "policies" / "default_policy"
)


def results_root() -> Path:
    """Training output root. DINA_RESULTS_DIR keeps runs out of the repository.

    The default (dina_control/results) is not git-ignored, so long runs there
    dirty the working tree; on Tianhe point it at /fs2/.../runs.
    """
    raw = os.environ.get("DINA_RESULTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parent / "results"


def teacher_path() -> str:
    raw = os.environ.get("DINA_TEACHER", "").strip()
    return str(Path(raw).expanduser()) if raw else str(DEFAULT_TEACHER)


def default_residual_scale(pf34: bool | None = None) -> list[float]:
    """Residual amplitude per coil pair [V]. PF3-4 is 0 when the pair is open."""
    on = pf34_enabled() if pf34 is None else bool(pf34)
    return [150.0, 40.0, 30.0 if on else 0.0, 30.0, 60.0, 60.0]


def _resolve_plant_mode(start_docker: bool | None) -> str:
    """native starts host plant_server processes. docker uses containers."""
    mode = os.environ.get("DINA_PLANT_MODE", "").strip().lower()
    if start_docker is False and mode not in ("surrogate",):
        return "off"
    if mode in ("docker", "native", "off", "surrogate"):
        return mode
    if start_docker is True:
        return "docker"
    if os.environ.get("DINA_SKIP_DOCKER", "").lower() in ("1", "true", "yes"):
        return "off"
    return "native"


def parse_physics_dr(text: str | None = None) -> dict:
    raw = text if text is not None else os.environ.get("DINA_PHYSICS_DR", "client,vs_pid")
    parts = {item.strip() for item in str(raw).split(",") if item.strip()}
    if not parts or parts & {"off", "none", "0"}:
        return {"enabled": False, "client": False, "vs_pid": False, "variants": False,
                "dina": False, "scale": 1.0}
    return {
        "enabled": True,
        "client": "client" in parts,
        "vs_pid": "vs_pid" in parts,
        "variants": "variants" in parts,
        "dina": "dina" in parts,
        "scale": 1.0,
        "variant_names": [],
    }


def _obs_blocks_from_env():
    raw = os.environ.get("DINA_OBS_BLOCKS", "").strip()
    if not raw:
        return list(DEFAULT_BLOCKS)
    return [part.strip() for part in raw.split(",") if part.strip()]


def _start_ms_from_env():
    raw = os.environ.get("DINA_START_MS", "660,680,700,720,740").strip()
    return [int(part) for part in raw.split(",") if part.strip()]


# Learning rate stays at 3e-4 until D, then falls to 1e-4 over ramp1 steps
# and toward 3e-5 at the budget. Once decay has started, the drop and every
# later step return the terminal 3e-5. D, ramp1, the drop and the end are
# fractions of budget B. At the default B they are the r19 breakpoints, so
# lr_for_step matches that schedule at every step. Cap and earliest are both
# the decay fraction, so lr_decay_start clamps every known step onto D. The
# unfinished rate does not move D. RLlib's fixed lr_schedule cannot follow a
# step chosen during training, so the callback writes the optimizer. A manual
# DINA_LR stays constant and does not use this rule.
# Default B is 60 万 environment steps. DINA_BUDGET_STEPS overrides it.
# Fractions: ramp1 1/5 = 0.20B, decay 13/30 ≈ 0.4333B, drop 96/125 = 0.768B,
# end = B. The CAPS exemption is the drop.
_FRAC_RAMP1 = (1, 5)
_FRAC_DECAY = (13, 30)
_FRAC_DROP = (96, 125)
LR_BASE = 3.0e-4
LR_MID = 1.0e-4
LR_END = 3.0e-5
LR_FAIL_GATE = 0.30


def budget_steps() -> int:
    """Budget B. The default is 60 万. ``DINA_BUDGET_STEPS`` overrides it."""
    raw = os.environ.get("DINA_BUDGET_STEPS", "").strip()
    if not raw:
        return 60 * 10**4
    value = int(raw)
    if value <= 0:
        raise ValueError(f"DINA_BUDGET_STEPS 必须是正整数，收到 {raw}")
    return value


def _frac_steps(numer: int, denom: int, budget: int | None = None) -> int:
    b = int(budget_steps() if budget is None else budget)
    return (b * int(numer) + int(denom) // 2) // int(denom)


def decay_start_step(budget: int | None = None) -> int:
    return _frac_steps(*_FRAC_DECAY, budget)


def ramp1_steps_for(budget: int | None = None) -> int:
    return _frac_steps(*_FRAC_RAMP1, budget)


def drop_step(budget: int | None = None) -> int:
    return _frac_steps(*_FRAC_DROP, budget)


def schedule_horizon(budget: int | None = None) -> int:
    """Last learning-rate step. It is B itself, not the 280_000 offset schedule."""
    return int(budget_steps() if budget is None else budget)


# One training iteration collects this many environment steps. The paper
# budget is an integer number of these iterations: 60 万 → 625, 120 万 → 1250.
# The full profile must be given this batch explicitly. The 6000 default is
# not a silent fallback for that profile.
STEPS_PER_ITER = 960
PAPER_TRAIN_BATCH = 960


def iters_for_budget(budget: int | None = None) -> int:
    """Training iterations implied by B. B must divide evenly by 960."""
    b = schedule_horizon(budget)
    if b % STEPS_PER_ITER != 0:
        raise ValueError(
            f"预算 B={b} 不能被 {STEPS_PER_ITER} 整除，得不到整数训练轮数")
    return b // STEPS_PER_ITER


def require_paper_batch(batch: int) -> int:
    """Full-profile training must sample 960 steps per iteration.

    A missing ``DINA_TRAIN_BATCH`` used to fall through to 6000. That is an
    error, not a default, because 1250 such iterations would not be budget B.
    """
    got = int(batch)
    if got == PAPER_TRAIN_BATCH:
        return got
    raw = os.environ.get("DINA_TRAIN_BATCH", "").strip()
    if not raw:
        raise ValueError(
            "正式训练漏设 DINA_TRAIN_BATCH，不能静默使用默认 "
            f"{FIXED_TRAIN_BATCH}。请设置 DINA_TRAIN_BATCH={PAPER_TRAIN_BATCH} "
            "或 --train-batch 960。")
    raise ValueError(
        f"正式训练的 train batch 必须是 {PAPER_TRAIN_BATCH}，当前是 {got}。")


def require_budget_iters(num_iters: int, budget: int | None = None,
                         source: str = "训练轮数") -> int:
    """Raise if ``num_iters`` is not B/960. A mismatch must not be ignored."""
    expected = iters_for_budget(budget)
    got = int(num_iters)
    if got != expected:
        b = schedule_horizon(budget)
        raise ValueError(
            f"{source} {got} 和预算 B={b} 对不上：B/{STEPS_PER_ITER} = {expected}。"
            "轮数必须由预算推出，不能静默各写各的。")
    return expected


def budget_of_run(run_dir) -> int:
    """Budget written into a run directory. Never reads ``DINA_BUDGET_STEPS``.

    A run without ``lr_budget`` keeps the default 60 万, which is the r19 budget.
    """
    path = None if run_dir is None else Path(run_dir) / "run_meta.json"
    if path is not None and path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw = (payload.get("lr_budget") or {}).get("B")
            if raw not in (None, ""):
                return int(raw)
        except (OSError, ValueError, TypeError):
            pass
    return 60 * 10**4


def lr_budget_record(budget: int | None = None) -> dict:
    """B and the proportions, plus the steps those proportions resolve to."""
    b = schedule_horizon(budget)
    return {
        "B": b,
        "frac_ramp1": _FRAC_RAMP1[0] / _FRAC_RAMP1[1],
        "frac_decay": _FRAC_DECAY[0] / _FRAC_DECAY[1],
        "frac_drop": _FRAC_DROP[0] / _FRAC_DROP[1],
        "frac_end": 1.0,
        "frac_ramp1_exact": f"{_FRAC_RAMP1[0]}/{_FRAC_RAMP1[1]}",
        "frac_decay_exact": f"{_FRAC_DECAY[0]}/{_FRAC_DECAY[1]}",
        "frac_drop_exact": f"{_FRAC_DROP[0]}/{_FRAC_DROP[1]}",
        "ramp1_steps": ramp1_steps_for(b),
        "decay_start": decay_start_step(b),
        "drop_step": drop_step(b),
        "end_step": b,
        "caps_exempt": drop_step(b),
    }


_DEFAULT_BUDGET = budget_steps()
LR_DECAY_CAP = decay_start_step(_DEFAULT_BUDGET)
LR_DECAY_EARLIEST = LR_DECAY_CAP
LR_RAMP1_STEPS = ramp1_steps_for(_DEFAULT_BUDGET)
LR_END_STEP = schedule_horizon(_DEFAULT_BUDGET)
LR_DROP_STEP = drop_step(_DEFAULT_BUDGET)
# Same step as the learning-rate drop. From here the CAPS spatial term stops
# perturbing policy columns 25–27. The schedule itself is unchanged.
SMOOTH_EXEMPT_FROM_STEP = LR_DROP_STEP
LR_RULE = {
    "base": LR_BASE,
    "origin": f"fixed {LR_DECAY_CAP}",
    "cap": LR_DECAY_CAP,
    "earliest": LR_DECAY_EARLIEST,
    "ramp1_steps": LR_RAMP1_STEPS,
    "mid": LR_MID,
    "end_step": LR_END_STEP,
    "end": LR_END,
    "drop_step": LR_DROP_STEP,
    "fail_gate": LR_FAIL_GATE,
}


def _finite_mark(raw):
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value != value:
        return None
    return value


def lr_decay_start(fail_ok_step, cap=None, earliest=None):
    """D = min(cap, max(fail_ok_step, earliest)). None until a step is known.

    ``fail_ok_step`` is the env step at the end of the iteration that locks
    D. Cap and earliest both default to the decay fraction of B, so every
    finite step becomes that step. The caller keeps the raw step for the
    record; this function does not look at the unfinished rate.
    """
    if cap is None:
        cap = decay_start_step()
    if earliest is None:
        earliest = decay_start_step()
    ok = _finite_mark(fail_ok_step)
    if ok is None:
        return None
    floor = _finite_mark(earliest)
    if floor is not None:
        ok = max(ok, floor)
    ceiling = _finite_mark(cap)
    if ceiling is not None:
        ok = min(ok, ceiling)
    if ok == int(ok):
        return int(ok)
    return ok


def lr_for_step(step, d=None, *, base=LR_BASE, mid=LR_MID, end=LR_END,
                ramp1_steps=None, end_step=None, drop_at=None, budget=None) -> float:
    """Learning rate at ``step``. ``d is None`` means decay has not started.

    After decay has started, the drop (0.768B) and later steps return the
    terminal rate. ``budget`` selects B; the default is ``budget_steps``.
    """
    chosen = None if budget is None else int(budget)
    ramp = float(ramp1_steps_for(chosen) if ramp1_steps is None else ramp1_steps)
    horizon = float(schedule_horizon(chosen) if end_step is None else end_step)
    drop = float(drop_step(chosen) if drop_at is None else drop_at)
    if d is None:
        return float(base)
    step = float(step)
    if step >= drop:
        return float(end)
    origin = float(d)
    if not (origin == origin) or step <= origin:
        return float(base)
    ramp1_end = origin + ramp
    if ramp1_end >= horizon:
        capped = min(step, horizon)
        alpha = (capped - origin) / ramp
        return float(base + alpha * (float(mid) - float(base)))
    if step < ramp1_end:
        alpha = (step - origin) / ramp
        return float(base + alpha * (float(mid) - float(base)))
    if step >= horizon:
        return float(end)
    alpha = (step - ramp1_end) / (horizon - ramp1_end)
    return float(float(mid) + alpha * (float(end) - float(mid)))


def observation_dim_for(obs_version: str, obs_blocks, pf34: bool) -> int:
    if obs_version == "v2":
        return obs_dim(obs_blocks, pf34=pf34)
    if obs_version == "v3":
        from .critic_obs import OBS_WITH_CRITIC_DIM
        return OBS_WITH_CRITIC_DIM
    if obs_version == "v4":
        from .obs_v4 import OBS_V4_TOTAL
        return OBS_V4_TOTAL
    if obs_version == "v5":
        from .obs_v5 import OBS_V5_TOTAL
        return OBS_V5_TOTAL
    if obs_version == "v6":
        from .obs_v6 import OBS_V6_TOTAL
        return OBS_V6_TOTAL
    if obs_version == "v7":
        from .obs_v7 import OBS_V7_TOTAL
        return OBS_V7_TOTAL
    return 8


def action_bias_enabled(obs_version: str) -> bool:
    """Start-time inverted-voltage bias. On by default for v3, v4 and v5."""
    raw = os.environ.get("DINA_ACTION_BIAS", "").strip().lower()
    if raw:
        return raw in _TRUE
    return obs_version in ("v3", "v4", "v5", "v6", "v7")


def sync_obs_model(cfg) -> None:
    """Make the observation width and the policy trunk follow ``simulator.obs_version``.

    ``--obs-version`` is applied after ``get_config``, so the model has to be
    rebuilt from the version that won. v5 records the integral constants and
    zeros policy columns 25–27.
    """
    version = str(getattr(cfg.simulator, "obs_version", "v1")).lower()
    pf34 = bool(getattr(cfg, "pf34_enabled", getattr(cfg.simulator, "pf34_enabled", True)))
    blocks = list(getattr(cfg.simulator, "obs_blocks", []) or [])
    dim = observation_dim_for(version, blocks, pf34)
    if version == "v7":
        from .obs_v7 import active_v7_dims
        dim = active_v7_dims()["total"]
    cfg.observation_dim = dim
    cfg.simulator.observation_dim = dim
    if getattr(cfg, "predictor", None) is not None:
        cfg.predictor.observation_dim = dim
    if getattr(cfg, "controller", None) is not None:
        cfg.controller.observation_dim = dim
    if version == "v7":
        from .obs_v7 import integral_meta
        cfg.simulator.integral = integral_meta()
    elif version == "v6":
        from .obs_v6 import integral_meta
        cfg.simulator.integral = integral_meta()
    elif version == "v5":
        from .obs_v5 import integral_meta
        cfg.simulator.integral = integral_meta()
    else:
        try:
            del cfg.simulator["integral"]
        except (KeyError, TypeError):
            pass
    training = getattr(getattr(cfg, "trainer", None), "training", None)
    model = getattr(training, "model", None) if training is not None else None
    if version in ("v3", "v4", "v5", "v6", "v7"):
        from .asymmetric_critic import (
            CUSTOM_MODEL_NAME, TEMPORAL_COEFF, TEMPORAL_DEADBAND, smooth_config,
        )
        from .critic_obs import POLICY_DIM, VF_HIDDENS, critic_obs_spec
        spec = critic_obs_spec()
        if version == "v7":
            from .obs_v7 import OBS_V7_DIM, active_v7_dims
            policy_dim = OBS_V7_DIM
            total_dim = active_v7_dims()["total"]
        elif version == "v6":
            from .obs_v6 import OBS_V6_DIM, OBS_V6_TOTAL
            policy_dim = OBS_V6_DIM
            total_dim = OBS_V6_TOTAL
        elif version == "v5":
            from .obs_v5 import OBS_V5_DIM, OBS_V5_TOTAL
            policy_dim = OBS_V5_DIM
            total_dim = OBS_V5_TOTAL
        elif version == "v4":
            from .obs_v4 import OBS_V4_DIM, OBS_V4_TOTAL
            policy_dim = OBS_V4_DIM
            total_dim = OBS_V4_TOTAL
        else:
            policy_dim = POLICY_DIM
            total_dim = None
        if version in ("v4", "v5", "v6", "v7"):
            spec = dict(spec)
            spec["policy_dim"] = int(policy_dim)
            spec["total_dim"] = int(total_dim)
            if version == "v7":
                extra = ["bias_ema", "bias_gate", "target_abs"]
            elif version == "v6":
                extra = ["bias_ema", "target_abs"]
            else:
                extra = ["target_abs"]
            spec["blocks"] = list(spec["blocks"]) + extra
            spec["dims"] = dict(spec["dims"])
            if version in ("v6", "v7"):
                from .obs_v7 import active_v7_dims
                spec["dims"]["bias_ema"] = active_v7_dims()["bias"] if version == "v7" else 3
            if version == "v7":
                spec["dims"]["bias_gate"] = 2
            spec["dims"]["target_abs"] = 4
            spec["scales"] = dict(spec["scales"])
            spec["scales"]["target_abs"] = [500.0, 0.31, 1.25, 1.9]
            if version in ("v6", "v7"):
                spec["scales"]["bias_ema"] = 1.0
            if version == "v7":
                spec["scales"]["bias_gate"] = 1.0
        cfg.simulator.critic_obs = spec
        if model is not None:
            custom_model = {
                "policy_dim": int(policy_dim),
                "vf_hiddens": list(VF_HIDDENS),
                "smooth": smooth_config(
                    temporal_coeff=TEMPORAL_COEFF, temporal_deadband=TEMPORAL_DEADBAND),
            }
            if version in ("v5", "v6", "v7"):
                custom_model["zero_policy_input_cols"] = [25, 26, 27]
            if version == "v7":
                from .obs_v7 import (
                    bias_rmin_enabled, derivative_enabled, derivative_meta,
                    integral_enabled, integral_meta,
                )
                custom_model["kappa_bypass"] = True
                if derivative_enabled():
                    custom_model["smooth_exempt_cols"] = []
                    custom_model["kappa_bypass_from_start"] = True
                cfg.simulator.integral = integral_meta()
                cfg.simulator.derivative = derivative_meta()
                cfg.simulator.integral_enabled = bool(integral_enabled())
                cfg.simulator.derivative_enabled = bool(derivative_enabled())
                from .rewards import bias_profile
                cfg.simulator.bias_rmin = bool(bias_rmin_enabled())
                cfg.simulator.bias_profile = bias_profile()
            model.custom_model = CUSTOM_MODEL_NAME
            model.custom_model_config = custom_model
    evaluation = getattr(getattr(cfg, "trainer", None), "evaluation", None)
    env_config = None
    if evaluation is not None:
        env_config = evaluation.evaluation_config.get("env_config")
    if isinstance(env_config, dict):
        env_config["obs_version"] = version
        env_config["observation_dim"] = int(dim)
        if version == "v7":
            env_config["integral_enabled"] = bool(getattr(cfg.simulator, "integral_enabled", True))
            env_config["derivative_enabled"] = bool(getattr(cfg.simulator, "derivative_enabled", False))
            env_config["bias_rmin"] = bool(getattr(cfg.simulator, "bias_rmin", False))
            env_config["bias_profile"] = str(getattr(cfg.simulator, "bias_profile", "n0"))


def action_bias_config(enabled: bool) -> dict:
    """Bias stays the start-row inverted voltage; only the action-to-volt slope is fixed."""
    from .start_bias import FIXED_SLOPE_MAP
    return {"enabled": bool(enabled), "missing": "error", "map": FIXED_SLOPE_MAP}


def eval_mode() -> str:
    """offline: an eval node validates saved checkpoints. sync: callback validates."""
    raw = os.environ.get("DINA_EVAL_MODE", "offline").strip().lower()
    return raw if raw in ("offline", "sync", "off") else "offline"


def two_phase_target_rand() -> dict:
    rate = float(os.environ.get("DINA_IP_RATE_MAX", "") or IP_RATE_MAX_KA_PER_MS)
    return {
        "ip_scale_l0": (0.95, 1.05),
        "ip_scale_l1": (0.70, 1.10),
        "mode_probs": {"two_phase": 0.50, "table": 0.50, "own_experiment": 0.0},
        "ip_rate_max_kA_per_ms": rate,
        "p_start_offset": 0.3,
        "shape_ramp_frac": 0.6,
    }


def early_replay_config() -> dict:
    """Reset-time replay of every terminated episode, not only early disruptions.

    DINA_EARLY_REPLAY is the replay probability per reset; 0 turns it off.
    """
    raw = os.environ.get("DINA_EARLY_REPLAY", "").strip()
    prob = float(raw) if raw else 0.30
    return {"enabled": prob > 0.0, "prob": prob, "max_size": 32, "max_tries": 2}


def _horizon_from_env():
    raw = os.environ.get("DINA_HORIZON", "200,540").strip()
    parts = [int(part) for part in raw.split(",") if part.strip()]
    if len(parts) == 1:
        return parts[0], parts[0]
    return parts[0], parts[1]


def _stop_plant_servers() -> None:
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode(
                errors="ignore")
        except OSError:
            continue
        if "plant_server.py" not in cmd:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(1.0)


def _listening_inodes(port: int) -> set[str]:
    """Socket inodes listening on a local TCP port (any address), from /proc/net."""
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        try:
            lines = path.read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A":
                continue
            if int(parts[1].rsplit(":", 1)[1], 16) == int(port):
                inodes.add(parts[9])
    return inodes


def _pids_holding(inodes: set[str]) -> list[int]:
    if not inodes:
        return []
    targets = {f"socket:[{inode}]" for inode in inodes}
    me = os.getpid()
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            for fd in (entry / "fd").iterdir():
                if os.readlink(fd) in targets:
                    pids.append(int(entry.name))
                    break
        except OSError:
            continue
    return pids


def port_in_use(port: int) -> bool:
    if _listening_inodes(port):
        return True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


def free_ports(ports, timeout: float = 15.0) -> list[int]:
    """Kill leftover processes still listening on ports. Returns ports that stay busy.

    A plant left over from an earlier job (for example after its Apptainer
    mount was torn down) still accepts connections but fails on RESET, so a
    port check alone would connect to a broken plant.
    """
    busy = [int(port) for port in ports if port_in_use(port)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not busy:
            return []
        for port in busy:
            for pid in _pids_holding(_listening_inodes(port)):
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
        deadline = time.time() + timeout / 2.0
        while time.time() < deadline:
            busy = [port for port in busy if port_in_use(port)]
            if not busy:
                return []
            time.sleep(0.2)
    return busy


PLANT_ROOT_SOURCES = (
    "python/core/dina_core.py",
    "python/core/controller.py",
    "python/core/run_config.py",
)


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plant_root_mismatches(plant_root: Path, dina: Path | None = None) -> list[str]:
    """Python sources a DINA_PLANT_ROOT bundle uses instead of the DINA checkout."""
    dina = dina_root() if dina is None else Path(dina)
    out = []
    for rel in PLANT_ROOT_SOURCES:
        ref = dina / rel
        copy = Path(plant_root) / rel
        if not ref.is_file():
            continue
        if not copy.is_file():
            out.append(f"{rel}: plant root 缺少该文件")
        elif _sha256(copy) != _sha256(ref):
            out.append(f"{rel}: 与 {ref} 不一致")
    return out


def check_plant_root() -> None:
    """With DINA_PLANT_ROOT set, plant_server imports dina_core.py from that copy.

    Refuse to start when the copy differs from the DINA checkout, unless
    DINA_PLANT_ROOT_ALLOW_MISMATCH=1.
    """
    raw = os.environ.get("DINA_PLANT_ROOT", "").strip()
    if not raw:
        return
    problems = plant_root_mismatches(Path(raw).expanduser())
    if not problems:
        return
    text = "；".join(problems)
    if os.environ.get("DINA_PLANT_ROOT_ALLOW_MISMATCH", "").strip().lower() in _TRUE:
        print(f"警告：DINA_PLANT_ROOT 与 DINA 仓库不一致：{text}", flush=True)
        return
    raise RuntimeError(
        f"DINA_PLANT_ROOT={raw} 的代码拷贝与 DINA 仓库 {dina_root()} 不一致：{text}。"
        "重新拷贝，或设 DINA_PLANT_ROOT_ALLOW_MISMATCH=1 强制使用")


def _wait_port(port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def resolved_plant_count(default: int = NATIVE_PLANT_COUNT) -> int:
    """DINA_NUM_PLANTS overrides the host plant count. Minimum is 2."""
    raw = os.environ.get("DINA_NUM_PLANTS", "").strip()
    if not raw:
        return int(default)
    return max(int(raw), 2)


def formal_plant_count(explicit: int | None = None) -> int:
    """Plant count for a full run. ``DINA_NUM_PLANTS`` wins over ``explicit``.

    Unset keeps 32. Any integer of 2 or more is accepted, so one job can
    start as many plants as it has cores instead of leaving those cores idle.
    """
    raw = os.environ.get("DINA_NUM_PLANTS", "").strip()
    if raw:
        value = int(raw)
    elif explicit is not None:
        value = int(explicit)
    else:
        value = int(NATIVE_PLANT_COUNT)
    if value < 2:
        raise ValueError(f"植物数至少为 2，收到 {value}")
    return value


def ray_cpu_slots(num_plants: int) -> int:
    """Ray CPU slots for a native plant set.

    One slot per rollout runner. One plant stays spare for the driver reset
    and one serves evaluation, so the slot count is ``num_plants - 2``.
    """
    return max(int(num_plants) - 2, 1)


def fixed_train_batch() -> int:
    """DINA_TRAIN_BATCH overrides the fixed 6000-step batch (plan 7.2, option two)."""
    raw = os.environ.get("DINA_TRAIN_BATCH", "").strip()
    return max(int(raw), 1) if raw else FIXED_TRAIN_BATCH


def resolved_train_batch_size(plant_mode: str, num_env_runners: int,
                              num_envs: int, fragment: int) -> int:
    """Native/multi-node sampling keeps a fixed batch. Other modes follow the workers."""
    if plant_mode in ("native", "external"):
        return fixed_train_batch()
    return (max(int(num_env_runners), 1)
            * max(int(num_envs), 1)
            * max(int(fragment), 1))


def plant_env(base_env) -> dict:
    """Environment for plant_server processes.

    plant_server wipes its work directory on every RESET. DINA_RUN_DIR is the
    FusionControl results directory, so it must never reach a plant.
    """
    env = dict(base_env)
    env.pop("DINA_RUN_DIR", None)
    env.setdefault("DINA_PLANT_WORK_DIR", "/tmp/dina_plant_work")
    return env


def launch_plants(base_port: int, num_plants: int, bind_host: str | None = None,
                  log_dir: Path | None = None, stop_existing: bool = True,
                  timeout: float = 30.0) -> list[int]:
    """Start num_plants plant_server processes on this node. Returns the ports.

    bind_host defaults to DINA_PLANT_BIND (127.0.0.1). Multi-node runs bind
    0.0.0.0 so Ray workers on other nodes can reach the plants.
    """
    if not _PLANT_SERVER.is_file():
        raise FileNotFoundError(f"找不到 plant_server: {_PLANT_SERVER}")
    check_plant_root()
    ports = [base_port + i for i in range(num_plants)]
    if stop_existing:
        _stop_plant_servers()
    busy = free_ports(ports)
    if busy:
        raise RuntimeError(f"端口仍被占用（可能是别的用户或无法结束的残留 plant）: {busy}")
    host = bind_host or os.environ.get("DINA_PLANT_BIND", "127.0.0.1").strip() or "127.0.0.1"
    log_dir = Path(log_dir or os.environ.get("DINA_PLANT_LOG_DIR", "/tmp/dina_plants"))
    log_dir.mkdir(parents=True, exist_ok=True)
    env = plant_env(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    python = os.environ.get("DINA_PLANT_PYTHON", sys.executable)
    for port in ports:
        log_path = log_dir / f"plant_{port}.log"
        logf = open(log_path, "w", encoding="utf-8")
        subprocess.Popen(
            [python, str(_PLANT_SERVER), "--host", host,
             "--port", str(port), "--checkpoint-ms", "700"],
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    missing = [port for port in ports if not _wait_port(port, timeout=float(timeout))]
    if missing:
        raise RuntimeError(f"plant 未监听: {missing}，日志在 {log_dir}")
    return ports


def native_start(base_port: int, num_plants: int = NATIVE_PLANT_COUNT) -> tuple[int, int]:
    """Launch host DINA plants. Returns (num_plants, evaluation_port)."""
    launch_plants(base_port, num_plants)
    evaluation_port = base_port + num_plants - 1
    print(f"DINA 本机 plant 已启动 {num_plants} 个，"
          f"端口 {base_port}–{evaluation_port}，评估端口 {evaluation_port}")
    return num_plants, evaluation_port


def docker_start(cpus_per_container, reserve_percentage, base_port, sleep_time=10):
    total_cores = os.cpu_count() or 32
    reserved_cores = max(int(total_cores * reserve_percentage / 100), 1)
    available_cores = total_cores - reserved_cores
    num_containers = max(available_cores // max(int(cpus_per_container), 1), 2)
    num_workers = num_containers - 1
    evaluation_port = base_port + num_workers

    target_dir = os.path.dirname(os.path.abspath(__file__))
    plant_dir = os.path.abspath(os.path.join(target_dir, "..", "envs", "DINAmodel"))
    print(f"关闭已有 dina plant: {plant_dir}")
    os.system(f"cd {plant_dir} && python3 scripts/start_plants.py stop")
    time.sleep(max(sleep_time, 2))
    generate_command = (
        f"cd {plant_dir} && python3 scripts/start_plants.py start "
        f"-n {num_containers} -p {base_port} -c {cpus_per_container} -m 4G"
    )
    os.system(generate_command)
    time.sleep(sleep_time + 5)
    print("DINA plant 已启动")
    return num_containers, evaluation_port


def get_config(start_docker: bool | None = None) -> ml_collections.ConfigDict:
    plant_mode = _resolve_plant_mode(start_docker)

    config = ml_collections.ConfigDict()
    config.name = "DINA_RAY"
    config.path = os.path.dirname(os.path.abspath(__file__))
    config.target_keys = list(TARGET_KEYS)
    config.train_shots = list(TRAIN_SHOTS)
    config.eval_shot = EVAL_SHOT
    config.observation_keys = list(TARGET_KEYS) + [f"{k}_ref" for k in TARGET_KEYS]
    obs_version = os.environ.get("DINA_OBS_VERSION", "v7").strip().lower() or "v7"
    obs_blocks = _obs_blocks_from_env()
    pf34 = pf34_enabled()
    config.pf34_enabled = pf34
    config.observation_dim = observation_dim_for(obs_version, obs_blocks, pf34)
    config.action_min = list(ACTION_MIN)
    config.action_max = list(ACTION_MAX)
    config.action_dim = len(ACTION_MAX)

    system = config.system = ml_collections.ConfigDict()
    system.save_path = str(results_root() / config.name)
    system.plot_results = True
    system.save_results = True
    system.dt = 0.001
    system.observation_operators = [
        {"name": "extract2numpy", "params": {"keys": list(TARGET_KEYS)}},
    ]
    system.action_operators = [
        {"name": "rescale", "params": {
            "min_value": list(ACTION_MIN),
            "max_value": list(ACTION_MAX),
            "forward_mode": False,
        }},
    ]
    _action_ops = [
        {"name": "rescale", "params": {
            "min_value": list(ACTION_MIN),
            "max_value": list(ACTION_MAX),
            "forward_mode": False,
        }},
    ]

    simulator = config.simulator = ml_collections.ConfigDict()
    simulator.name = "DINA_Simulator"
    simulator.observation_names = list(TARGET_KEYS)
    simulator.observation_dim = config.observation_dim
    simulator.obs_version = obs_version
    simulator.obs_blocks = list(obs_blocks)
    simulator.pf34_enabled = pf34
    simulator.pf34_res_ohm = pf34_res_ohm()
    simulator.action_dim = config.action_dim
    simulator.action_low = [-1.0] * config.action_dim
    simulator.action_high = [1.0] * config.action_dim
    base_steps, full_steps = _horizon_from_env()
    simulator.base_max_steps = int(base_steps)
    simulator.full_max_steps = int(full_steps)
    simulator.max_steps = int(base_steps)
    simulator.train_shots = list(TRAIN_SHOTS)
    simulator.apply_obs_noise = True
    delay_env = os.environ.get("DINA_OBS_DELAY", "").strip().lower()
    simulator.apply_obs_delay = delay_env not in ("0", "false", "no", "off") if delay_env else True
    simulator.obs_delay_steps = 4
    simulator.target_mode = os.environ.get("DINA_TARGET_MODE", "two_phase").strip() or "two_phase"
    if simulator.target_mode in ("two_phase", "two_phase_only"):
        simulator.target_rand = two_phase_target_rand()
    else:
        simulator.target_rand = {
            "ip_scale_l0": (0.95, 1.05),
            "ip_scale_l1": (0.70, 1.10),
            "mode_probs": {"anchored_random": 0.50, "table": 0.50, "own_experiment": 0.0},
            "ip_rate_max_kA_per_ms": float(os.environ.get("DINA_IP_RATE_MAX", "1.2") or 1.2),
            "shape_ramp_frac": 0.6,
        }
    curriculum_mode = os.environ.get("DINA_CURRICULUM", "linear_steps").strip() or "linear_steps"
    wide_physics = curriculum_mode in ("gated", "linear_steps")
    # linear_steps keeps client, vs_pid and dina on from the first iteration.
    # The retained gated table still switches terms on by level when selected.
    simulator.physics_dr = parse_physics_dr(os.environ.get(
        "DINA_PHYSICS_DR", "client,vs_pid,dina" if wide_physics else "client,vs_pid"))
    simulator.start_ms_choices = _start_ms_from_env()
    simulator.duration_ms = 1250.0
    simulator.cutoff_ms = float(os.environ.get("DINA_CUTOFF_MS", "") or CUTOFF_MS)
    simulator.action_bias = action_bias_config(action_bias_enabled(obs_version))
    simulator.eval_mode = eval_mode()
    simulator.curriculum_mode = curriculum_mode
    simulator.curriculum_step = 0.25
    simulator.curriculum_score_gate = 65.0
    simulator.curriculum_early_gate = 0.10
    simulator.curriculum_ramp_iters = 60
    simulator.curriculum_level = float(os.environ.get("DINA_CURRICULUM_START", "0") or 0)
    simulator.dref_tau_ms = float(os.environ.get("DINA_DREF_TAU_MS", "50") or 50)
    simulator.terminal_schedule = [float(value) for value in TERMINAL_SCHEDULE]
    simulator.early_replay = early_replay_config()
    if obs_version in ("v3", "v4", "v5", "v6", "v7"):
        from .critic_obs import critic_obs_spec
        spec = critic_obs_spec()
        if obs_version in ("v4", "v5", "v6", "v7"):
            if obs_version == "v7":
                from .obs_v7 import OBS_V7_DIM, OBS_V7_TOTAL, integral_meta
                policy_dim = OBS_V7_DIM
                total_dim = OBS_V7_TOTAL
                simulator.integral = integral_meta()
            elif obs_version == "v6":
                from .obs_v6 import OBS_V6_DIM, OBS_V6_TOTAL, integral_meta
                policy_dim = OBS_V6_DIM
                total_dim = OBS_V6_TOTAL
                simulator.integral = integral_meta()
            elif obs_version == "v5":
                from .obs_v5 import OBS_V5_DIM, OBS_V5_TOTAL, integral_meta
                policy_dim = OBS_V5_DIM
                total_dim = OBS_V5_TOTAL
                simulator.integral = integral_meta()
            else:
                from .obs_v4 import OBS_V4_DIM, OBS_V4_TOTAL
                policy_dim = OBS_V4_DIM
                total_dim = OBS_V4_TOTAL
            spec = dict(spec)
            spec["policy_dim"] = policy_dim
            spec["total_dim"] = total_dim
            if obs_version == "v7":
                extra = ["bias_ema", "bias_gate", "target_abs"]
            elif obs_version == "v6":
                extra = ["bias_ema", "target_abs"]
            else:
                extra = ["target_abs"]
            spec["blocks"] = list(spec["blocks"]) + extra
            spec["dims"] = dict(spec["dims"])
            if obs_version in ("v6", "v7"):
                spec["dims"]["bias_ema"] = 3
            if obs_version == "v7":
                spec["dims"]["bias_gate"] = 2
            spec["dims"]["target_abs"] = 4
            spec["scales"] = dict(spec["scales"])
            spec["scales"]["target_abs"] = [500.0, 0.31, 1.25, 1.9]
            if obs_version in ("v6", "v7"):
                spec["scales"]["bias_ema"] = 1.0
            if obs_version == "v7":
                spec["scales"]["bias_gate"] = 1.0
        simulator.critic_obs = spec
    raw_cs = os.environ.get("DINA_INIT_CS_V", "nan").strip() or "nan"
    simulator.init_cs_volt = float(raw_cs)
    scale_env = os.environ.get("DINA_RESIDUAL_SCALE", "").strip()
    if scale_env:
        scale_v = [float(part) for part in scale_env.split(",") if part.strip()]
    else:
        scale_v = default_residual_scale(pf34)
    residual_mode = os.environ.get("DINA_RESIDUAL", "none").strip().lower()
    simulator.residual = {
        "enabled": residual_mode in ("pid", "teacher"),
        "base": residual_mode if residual_mode in ("pid", "teacher") else "none",
        "scale_v": scale_v,
        "pid_gains": os.environ.get("DINA_PID_GAINS", "").strip(),
        "teacher_path": teacher_path(),
    }
    simulator.init_from_bc = os.environ.get("DINA_INIT_FROM_BC", "").strip()
    simulator.stop_rules = True
    simulator.diag_steps = 200
    seed_env = os.environ.get("DINA_SEED", "0").strip() or "0"
    simulator.seed = int(seed_env)
    simulator.target = None
    simulator.action_operators = _action_ops
    simulator.reward_scale = REWARD_SCALE
    simulator.terminal_penalty = TERMINAL_PENALTY
    simulator.zero_volt_action = zero_volt_action()
    plateau = ka500_target(900.0)
    simulator.reward_function = reward_function_config(plateau)

    socket_config = simulator.socket_config = ml_collections.ConfigDict()
    socket_config.enabled = True
    socket_config.base_port = 5560
    socket_config.port_key = "port"
    socket_config.lock_dir = None
    socket_config.cpus_per_container = 1
    socket_config.reserve_percentage = 10

    from .multinode import endpoints_from_env, fragment_for
    endpoints = endpoints_from_env("DINA_PLANT_ENDPOINTS")
    eval_endpoints = endpoints_from_env("DINA_EVAL_ENDPOINTS")
    socket_config.endpoints = [list(item) for item in endpoints]
    socket_config.evaluation_endpoint = list(eval_endpoints[0]) if eval_endpoints else None
    if endpoints and plant_mode != "surrogate":
        # Plants were started per node (multinode.py); nothing is launched here.
        plant_mode = "external"
        num_containers = len(endpoints) + 2
        evaluation_port = None
        if eval_endpoints:
            evaluation_port = int(eval_endpoints[0][1])
    elif plant_mode == "docker":
        num_containers, evaluation_port = docker_start(
            socket_config.cpus_per_container,
            socket_config.reserve_percentage,
            socket_config.base_port,
            sleep_time=8,
        )
    elif plant_mode == "native":
        num_containers, evaluation_port = native_start(
            socket_config.base_port, resolved_plant_count())
    elif plant_mode == "surrogate":
        socket_config.enabled = False
        num_containers, evaluation_port = 2, None
    else:
        num_containers, evaluation_port = 2, socket_config.base_port + 1
    socket_config.evaluation_port = evaluation_port
    config.socket_eval_port = evaluation_port

    predictor = config.predictor = ml_collections.ConfigDict()
    predictor.time_step = system.dt
    if endpoints:
        # train_controller resets the system simulator before Ray starts. With
        # no spare local plant, that reset has to hit a real endpoint; the
        # trainer drops the socket before workers connect.
        predictor.host = str(endpoints[0][0])
        predictor.port = int(endpoints[0][1])
    else:
        predictor.port = 0 if evaluation_port is None else int(evaluation_port) - 1
        predictor.host = "127.0.0.1"
    predictor.action_dim = PLANT_ACTION_DIM
    predictor.observation_dim = config.observation_dim
    predictor.shot = int(TRAIN_SHOTS[0])
    predictor.timeout = 600.0

    trainer = config.trainer = ml_collections.ConfigDict()
    trainer.backend = "ray"
    trainer.algorithm = "PPO"
    trainer.local_mode = False
    trainer.save_dir = os.path.join(system.save_path)

    resources = trainer.resources = ml_collections.ConfigDict()
    resources.num_gpus = 0
    framework = trainer.framework = ml_collections.ConfigDict()
    framework.framework = "torch"
    framework.torch_skip_nan_gradients = True

    api_stack = trainer.api_stack = ml_collections.ConfigDict()
    api_stack.enable_rl_module_and_learner = False
    api_stack.enable_env_runner_and_connector_v2 = False

    env_runners = trainer.env_runners = ml_collections.ConfigDict()
    env_runners.num_env_runners = ray_cpu_slots(num_containers)
    runners_env = os.environ.get("DINA_NUM_ENV_RUNNERS", "").strip()
    if runners_env:
        env_runners.num_env_runners = max(int(runners_env), 1)
    env_runners.num_envs_per_env_runner = 1
    env_runners.num_cpus_per_env_runner = 1
    fragment_env = os.environ.get("DINA_FRAGMENT", "").strip()
    if fragment_env:
        env_runners.rollout_fragment_length = max(int(fragment_env), 1)
    elif plant_mode in ("native", "external"):
        env_runners.rollout_fragment_length = fragment_for(
            fixed_train_batch(), env_runners.num_env_runners)
    else:
        env_runners.rollout_fragment_length = 200
    env_runners.sample_timeout_s = 3600.0
    env_runners.create_env_on_local_worker = False
    env_runners.create_local_env_runner = False

    training = trainer.training = ml_collections.ConfigDict()
    lr_env = os.environ.get("DINA_LR", "").strip()
    training.lr = float(lr_env) if lr_env else 3e-4
    # No fixed lr_schedule: RLlib cannot follow the curriculum. The callback
    # holds 3e-4 until L2, then rewrites optimizer param groups. A manual
    # DINA_LR stays constant and skips that rule.
    training.train_batch_size = resolved_train_batch_size(
        plant_mode,
        env_runners.num_env_runners,
        env_runners.num_envs_per_env_runner,
        env_runners.rollout_fragment_length,
    )
    training.minibatch_size = int(os.environ.get("DINA_MINIBATCH", "") or 200)
    training.num_epochs = int(os.environ.get("DINA_NUM_EPOCHS", "") or 10)
    training.gamma = 0.995
    training.lambda_ = 0.97
    training.kl_target = 0.01
    training.kl_coeff = 0.2
    training.vf_loss_coeff = 0.10
    training.clip_param = 0.2
    # Ray 先对价值误差取平方再截断。百分制回报下 1000 会把梯度截成 0。
    # 奖励已乘 0.01，价值大约在 100 以内，1e4 不再截掉正常样本。
    training.vf_clip_param = 1.0e4
    training.entropy_coeff = 0.0
    # 0.5 时每一轮的梯度范数都被裁满，策略更新被价值损失挤掉。10 只挡住极端步。
    training.grad_clip = 10.0
    trainer.num_iters = max(TARGET_ENV_STEPS // int(training.train_batch_size), 1)
    num_iters_env = os.environ.get("DINA_NUM_ITERS", "").strip()
    if num_iters_env:
        trainer.num_iters = max(int(num_iters_env), 1)

    model = training.model = ml_collections.ConfigDict()
    model.fcnet_hiddens = [64, 64]
    model.fcnet_activation = "tanh"
    model.vf_share_layers = False
    # 旧 API 的 FullyConnectedNetwork 读这个键，把 log_std 从网络输出里拆成独立参数。
    # 默认初始值是 0（标准差 1）。建好算法后由 DinaTrainCallback 改成 log(0.2) 并夹住。
    model.free_log_std = True
    if obs_version in ("v3", "v4", "v5", "v6", "v7"):
        from .asymmetric_critic import (
            CUSTOM_MODEL_NAME, TEMPORAL_COEFF, TEMPORAL_DEADBAND,
            ensure_registered, smooth_config,
        )
        from .critic_obs import POLICY_DIM, VF_HIDDENS
        ensure_registered()
        # Policy trunk stays 64×64 tanh. v7/v6/v5 read 28 values, v4 reads 25,
        # v3 reads 22. The value trunk is a separate 128×128 tanh net on the
        # full observation. Privileged columns, including the absolute target,
        # the bias mean and the flat-top gate, start at zero. v5/v6/v7 also
        # zero the policy trunk's integral columns so step 0 matches v4.
        if obs_version == "v7":
            from .obs_v7 import OBS_V7_DIM
            policy_dim = OBS_V7_DIM
        elif obs_version == "v6":
            from .obs_v6 import OBS_V6_DIM
            policy_dim = OBS_V6_DIM
        elif obs_version == "v5":
            from .obs_v5 import OBS_V5_DIM
            policy_dim = OBS_V5_DIM
        elif obs_version == "v4":
            from .obs_v4 import OBS_V4_DIM
            policy_dim = OBS_V4_DIM
        else:
            policy_dim = POLICY_DIM
        custom_model = {
            "policy_dim": int(policy_dim),
            "vf_hiddens": list(VF_HIDDENS),
            "smooth": smooth_config(
                temporal_coeff=TEMPORAL_COEFF, temporal_deadband=TEMPORAL_DEADBAND),
        }
        if obs_version in ("v5", "v6", "v7"):
            custom_model["zero_policy_input_cols"] = [25, 26, 27]
        if obs_version == "v7":
            custom_model["kappa_bypass"] = True
        model.custom_model = CUSTOM_MODEL_NAME
        model.custom_model_config = custom_model

    run = trainer.run = ml_collections.ConfigDict()
    run.stop_iters = trainer.num_iters
    initial_checkpoint = os.environ.get("DINA_INITIAL_CHECKPOINT", "").strip()
    if initial_checkpoint:
        run.initial_checkpoint = initial_checkpoint
    # 只在随机初始化时把均值偏置到 0 V。续跑会盖掉已经学到的均值。
    simulator.init_policy_mean = not bool(initial_checkpoint)
    run.storage_path = system.save_path
    run.metric = "env_runners/episode_return_mean"
    run.mode = "max"

    checkpoint = trainer.checkpoint = ml_collections.ConfigDict()
    checkpoint.checkpoint_frequency = 10
    checkpoint.checkpoint_at_end = True
    checkpoint.num_to_keep = None
    # 回调在该键 >= 1 时结束这一段。Tune 的轮次上限仍然生效。
    run.extra_stop = {"dina_stop": 1}

    debugging = trainer.debugging = ml_collections.ConfigDict()
    debugging.seed = int(seed_env)

    # Ray 旧 API 每拿到一回合就会再发出一次 sample。下一轮评估把那次结果
    # 当成过期迭代丢掉，控制台里的验证回报就是 nan。验证改由回调每 10 轮
    # 在评估端口上同步跑完 14795，不再走这条异步评估。
    evaluation = trainer.evaluation = ml_collections.ConfigDict()
    evaluation.evaluation_interval = None
    evaluation.evaluation_duration = 1
    evaluation.evaluation_num_env_runners = 0
    evaluation.evaluation_sample_timeout_s = 1800.0
    evaluation.evaluation_config = {
        "env_config": {
            "is_evaluation": True,
            "apply_obs_noise": False,
            "apply_obs_delay": True,
            "obs_version": obs_version,
            "obs_blocks": list(obs_blocks),
            "observation_dim": config.observation_dim,
            "reward_scale": REWARD_SCALE,
            "terminal_penalty": TERMINAL_PENALTY,
            "shot": EVAL_SHOT,
            "fixed_shot": EVAL_SHOT,
            "train_shots": [EVAL_SHOT],
            # 14795 table task, 700 -> 900 ms. Logged only; not an early-stop input.
            "max_steps": 200,
            "base_max_steps": 200,
            "full_max_steps": 200,
            "start_ms_override": 700,
            "cutoff_ms": simulator.cutoff_ms,
            "target_mode": "table",
            "physics_dr": {"enabled": False},
            "ignore_curriculum_file": True,
            "pf34_enabled": pf34,
            "action_bias": dict(simulator.action_bias),
        }
    }

    from .train_callback import DinaTrainCallback

    callbacks = trainer.callbacks = ml_collections.ConfigDict()
    callbacks.callbacks_class = DinaTrainCallback

    controller = config.controller = ml_collections.ConfigDict()
    controller.model_path = ""
    controller.observation_dim = config.observation_dim
    controller.action_dim = config.action_dim
    controller.action_low = -1.0
    controller.action_high = 1.0
    controller.algorithm = config.trainer.algorithm
    controller.device = "cpu"
    controller.deterministic = True
    return config
