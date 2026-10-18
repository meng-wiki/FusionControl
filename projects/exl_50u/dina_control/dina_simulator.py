"""Gymnasium simulator wrapping the DINA plant with time-varying targets."""
from __future__ import annotations

import copy
import os
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .curriculum import horizon_for, level_spec
from .default_ray import (
    ACTION_MAX, ACTION_MIN, PF34_PAIR, pf34_enabled, pf34_res_ohm, zero_volt_action,
)
from .critic_obs import OBS_WITH_CRITIC_DIM, compose_critic
from .obs_v2 import DEFAULT_BLOCKS, compose_v2, dead_coils, load_ipf_scale, obs_dim
from .obs_v3 import (
    ErrorObservation, coil_utilization, current_limit_factor, load_v3_scales,
    pair_coil_obs, tracking_error,
)
from .references import (
    CUTOFF_MS, TABLE_VARIANT_MODE, TEST_SHOT, TRAIN_SHOTS, TWO_PHASE_MODE, ReferenceBook,
    TableVariantParams, TargetParams, TwoPhaseParams, TwoPhaseSampler, apply_ramp_limits,
    build_two_phase, phase_of,
)
from .start_bias import (
    PIECEWISE_MAP, bias_map_action, bias_map_volts, box_normalized, start_bias_volts,
)
from .rewards import DinaTrackingReward, relative_errors, reward_function_config

# evaluate_suite rolls episodes in threads; concurrent first imports of
# ray.rllib.algorithms inside Policy.from_checkpoint fail as a circular import.
_TEACHER_LOAD_LOCK = threading.Lock()

_IP_NOISE_A = 6000.0
# Policy v1 sees Ip in units of 500 kA. Rmin/Rmax/kappa stay in metres / dimensionless.
IP_OBS_SCALE = 500.0
# CS, PF1=PF2, PF3=PF4, PF5=PF6, PF7=PF8, PF9=PF10. VS stays on the plant PID.
PAIR_TO_COIL = (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
_BIAS_SCALE = np.array([30.0, 5.0, 5.0, 5.0, 5.0, 5.0])
_MEAS_BIAS_SCALE = np.array([0.01, 0.003, 0.01, 0.02])
# Same cut as early_frac: an episode shorter than this many steps is early.
EARLY_STEPS = 80


def scale_policy_obs(obs: np.ndarray) -> np.ndarray:
    """Divide Ip and Ip_ref by IP_OBS_SCALE. Other channels are unchanged."""
    out = np.array(obs, dtype=float, copy=True)
    out[0] = out[0] / IP_OBS_SCALE
    if out.size > 4:
        out[4] = out[4] / IP_OBS_SCALE
    return out


def expand_symmetric_pf(action: np.ndarray) -> np.ndarray:
    """Map 6 paired voltages onto the 11 coils the plant expects."""
    volts = np.asarray(action, dtype=float).ravel()
    if volts.size == len(PAIR_TO_COIL):
        return volts
    if volts.size != 6:
        raise ValueError(f"动作应为 6 维（CS+五对 PF）或已展开的 11 维，得到 {volts.size}")
    return volts[list(PAIR_TO_COIL)]


try:
    import gymnasium as gym
    _GymBase = gym.Env
except Exception:  # pragma: no cover
    gym = None
    _GymBase = object


class _GaussianNoise:
    def __init__(self, mean: float, std: float, channels: Sequence[int] | None,
                 relative: bool = False, rng=None):
        self.mean = float(mean)
        self.base_std = float(std)
        self.std = float(std)
        self.channels = None if channels is None else list(channels)
        self.relative = bool(relative)
        self.rng = rng

    def reset(self) -> None:
        return None

    def bind_rng(self, rng) -> None:
        self.rng = rng

    def _draw(self) -> float:
        rng = self.rng if self.rng is not None else np.random
        return float(rng.normal(self.mean, self.std))

    def __call__(self, data: np.ndarray) -> np.ndarray:
        out = np.array(data, dtype=float, copy=True)
        indexes = range(out.size) if self.channels is None else self.channels
        for idx in indexes:
            noise = self._draw()
            if self.relative:
                out[idx] = out[idx] * (1.0 + noise)
            else:
                out[idx] = out[idx] + noise
        return out


class _Delay:
    """HFM DelaySignal: first output is the current sample (buffer prefilled)."""

    def __init__(self, delay_steps: int, channels: Sequence[int] | None = None,
                 fill_value: float | None = None):
        self.delay_steps = max(int(delay_steps), 0)
        self.channels = None if channels is None else list(channels)
        self.fill_value = fill_value
        self.buffer: deque | None = None

    def reset(self) -> None:
        self.buffer = None

    def __call__(self, data: np.ndarray) -> np.ndarray:
        src = np.array(data, dtype=float, copy=True)
        if self.delay_steps == 0:
            return src
        work = src if self.channels is None else src[self.channels]
        if self.buffer is None:
            if self.fill_value is None:
                fill = np.array(work, copy=True)
            else:
                fill = np.full_like(work, self.fill_value)
            self.buffer = deque(
                [np.array(fill, copy=True) for _ in range(self.delay_steps)],
                maxlen=self.delay_steps,
            )
        delayed = np.array(self.buffer.popleft(), copy=True)
        self.buffer.append(np.array(work, copy=True))
        out = src
        if self.channels is None:
            return delayed
        out[self.channels] = delayed
        return out


class _ObsNoisePipeline:
    def __init__(self, operators: Sequence[Any]):
        self.operators = list(operators)

    def reset(self) -> None:
        for op in self.operators:
            if hasattr(op, "reset"):
                op.reset()

    def bind_rng(self, rng) -> None:
        for op in self.operators:
            if hasattr(op, "bind_rng"):
                op.bind_rng(rng)

    def __call__(self, data: np.ndarray) -> np.ndarray:
        out = np.array(data, dtype=float, copy=True)
        for op in self.operators:
            out = op(out)
        return out


def default_noise_ops() -> list[dict]:
    """Gaussian measurement noise only. Delay is a separate switch."""
    return [
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": _IP_NOISE_A, "channels": [0]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.005, "channels": [1]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.03, "channels": [2]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.03, "channels": [3]}},
    ]


def default_noise_ops_v2() -> list[dict]:
    ops = default_noise_ops()
    ops.append({
        "name": "gaussian_noise",
        "params": {
            "mean": 0.0,
            "std": 0.01,
            "channels": list(range(4, 15)),
            "relative": True,
        },
    })
    return ops


def default_noise_ops_v3() -> list[dict]:
    """Measurement noise plus 1% relative noise on the 11 coil currents."""
    return default_noise_ops_v2()


def default_delay_ops(delay_steps: int = 4, channels=(0, 1, 2, 3)) -> list[dict]:
    return [{"name": "delay", "params": {
        "delay_steps": int(delay_steps), "channels": list(channels)}}]


def build_noise_pipeline(ops: Sequence[dict] | None, rng=None) -> _ObsNoisePipeline:
    steps = []
    for spec in ops or []:
        name = spec["name"]
        params = dict(spec.get("params") or {})
        if name == "gaussian_noise":
            steps.append(_GaussianNoise(
                params.get("mean", 0.0), params.get("std", 0.0),
                params.get("channels"), bool(params.get("relative", False)), rng))
        elif name == "delay":
            steps.append(_Delay(
                params.get("delay_steps", 4), params.get("channels"),
                params.get("fill_value")))
        else:
            raise ValueError(f"unsupported noise operator: {name}")
    return _ObsNoisePipeline(steps)


def _as_dict(config: Any) -> Dict[str, Any]:
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "to_dict"):
        return config.to_dict()
    return dict(config)


def _worker_index(cfg: Dict[str, Any]) -> int:
    value = cfg.get("worker_index")
    if value is None:
        value = getattr(cfg, "worker_index", 0)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _identity_physics() -> dict:
    return {
        "gain": np.ones(6),
        "bias": np.zeros(6),
        "act_delay": 0,
        "meas_bias": np.zeros(4),
        "noise_mult": 1.0,
        "vs_pid_scale": None,
        "variant": None,
    }


class DinaSimulator(_GymBase):
    """v1: 8-d noisy measures + targets. v2: relative blocks, no clock feature."""

    def __init__(self, name: str, config: Dict[str, Any]):
        if gym is not None:
            gym.Env.__init__(self)
        self.name = name
        cfg = _as_dict(config)
        self.config = cfg
        self.dtype = np.float32
        self.engine = cfg.get("engine") or cfg.get("model")
        self.train_shots = tuple(cfg.get("train_shots", TRAIN_SHOTS))
        self.fixed_shot = cfg.get("shot") or cfg.get("fixed_shot")
        if self.fixed_shot is not None:
            self.fixed_shot = int(self.fixed_shot)
        self.apply_obs_noise = bool(cfg.get("apply_obs_noise", True))
        self.apply_obs_delay = bool(cfg.get("apply_obs_delay", True))
        self.is_evaluation = bool(cfg.get("is_evaluation", False))
        if self.is_evaluation:
            self.apply_obs_noise = bool(cfg.get("apply_obs_noise", False))
            self.apply_obs_delay = bool(cfg.get("apply_obs_delay", True))
        self.obs_version = str(cfg.get("obs_version", "v1")).lower()
        blocks = cfg.get("obs_blocks") or DEFAULT_BLOCKS
        if isinstance(blocks, str):
            blocks = [part.strip() for part in blocks.split(",") if part.strip()]
        self.obs_blocks = tuple(blocks)
        # PF3/PF4: open in the experiment and in calibration, connected for RL by default.
        self.pf34_enabled = pf34_enabled(cfg.get("pf34_enabled"))
        self.pf34_res_ohm = float(cfg.get("pf34_res_ohm") or pf34_res_ohm())
        self.dead_pairs = () if self.pf34_enabled else (PF34_PAIR,)
        self.skip_coils = dead_coils(self.pf34_enabled)
        if self.obs_version == "v2":
            self.observation_dim = obs_dim(self.obs_blocks, pf34=self.pf34_enabled)
        elif self.obs_version == "v3":
            # 25-d policy observation plus the critic-only block. The policy
            # trunk slices the first 25 entries and ignores the rest.
            self.observation_dim = OBS_WITH_CRITIC_DIM
        else:
            self.observation_dim = 8
        scales = load_v3_scales()
        # An explicit mode wins over obs_scales.json. Old run_meta has no
        # int_mode; apply_run_meta then sets lowpass before the env is built.
        if "int_mode" in cfg:
            scales["int_mode"] = str(cfg.get("int_mode") or "lowpass")
        if cfg.get("tau_leak_ms") not in (None, ""):
            scales["tau_leak_ms"] = float(cfg["tau_leak_ms"])
        if cfg.get("tau_int_ms") not in (None, ""):
            scales["tau_int_ms"] = float(cfg["tau_int_ms"])
        if cfg.get("int_clip") not in (None, ""):
            scales["int_clip"] = float(cfg["int_clip"])
        self._err_obs = ErrorObservation(scales) if self.obs_version == "v3" else None
        self._ipf0 = np.zeros(11, dtype=float)
        self._err_fresh = True
        self.action_dim = int(cfg.get("action_dim", 6))
        self.base_max_steps = int(cfg.get("base_max_steps", cfg.get("max_steps", 200)))
        self.full_max_steps = int(cfg.get("full_max_steps", max(self.base_max_steps, 500)))
        self.cutoff_ms = float(cfg.get("cutoff_ms") or CUTOFF_MS)
        self.curriculum_level = float(cfg.get("curriculum_level", 0.0))
        start_env = os.environ.get("DINA_CURRICULUM_START", "").strip()
        if start_env:
            self.curriculum_level = float(start_env)
        self.curriculum_level = float(min(max(self.curriculum_level, 0.0), 1.0))
        # Early-disruption replay: a reset may redraw the shot, start, physics and
        # target of an episode that disrupted before EARLY_STEPS at this level.
        replay = dict(cfg.get("early_replay") or {})
        self.replay_prob = 0.0
        if replay.get("enabled", False) and not self.is_evaluation and self.fixed_shot is None:
            self.replay_prob = float(min(max(float(replay.get("prob", 0.0)), 0.0), 1.0))
        self.replay_tries = int(replay.get("max_tries", 2))
        self._replay_buf: deque = deque(maxlen=max(int(replay.get("max_size", 16)), 1))
        self._episode_cond = None
        self.replayed = False
        self.curriculum_file = cfg.get("curriculum_file") or ""
        self.ignore_curriculum_file = bool(cfg.get("ignore_curriculum_file", False))
        # Gated curriculum (plan 4.3): the level table fixes starts, horizon and
        # physics randomization. Evaluation episodes keep their own settings.
        gated = str(cfg.get("curriculum_mode", "")).lower() == "gated"
        self.level_table = bool(cfg.get("level_table", gated)) and not self.is_evaluation
        self._fixed_max_steps = (
            "max_steps" in cfg and "base_max_steps" not in cfg and "full_max_steps" not in cfg)
        self.max_steps = self._horizon()
        if self._fixed_max_steps:
            self.max_steps = int(cfg["max_steps"])
            self.base_max_steps = self.max_steps
            self.full_max_steps = max(self.full_max_steps, self.max_steps)
        bias_cfg = cfg.get("action_bias") or {}
        if isinstance(bias_cfg, (bool, str)):
            bias_cfg = {"enabled": str(bias_cfg).lower() in ("1", "true", "yes", "on")}
        self.action_bias = dict(bias_cfg)
        self.bias_enabled = bool(self.action_bias.get("enabled", False))
        # Run metas written before the fixed-slope map carry no "map" key.
        self.bias_map = str(self.action_bias.get("map") or PIECEWISE_MAP)
        self.bias_volts = np.zeros(6, dtype=float)
        self._last_total_volts = np.zeros(6, dtype=float)
        self.time_step = float(cfg.get("time_step", 0.001))
        self.action_low = np.asarray(
            cfg.get("action_low", [-1.0] * self.action_dim), dtype=self.dtype)
        self.action_high = np.asarray(
            cfg.get("action_high", [1.0] * self.action_dim), dtype=self.dtype)
        if gym is not None:
            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.observation_dim,),
                dtype=self.dtype)
            self.action_space = gym.spaces.Box(
                low=self.action_low, high=self.action_high, dtype=self.dtype)
        self.reward_fn = DinaTrackingReward(
            terminal_penalty=float(cfg.get("terminal_penalty", -1000.0)))
        self.reward_scale = float(cfg.get("reward_scale", 1.0))
        self.reward_function = cfg.get(
            "reward_function", reward_function_config())
        self.target = None
        self.target_params: TargetParams | None = None
        self.target_mode = str(cfg.get("target_mode", "table"))
        self.target_rand = dict(cfg.get("target_rand") or {})
        self._target_override = cfg.get("target_override")
        self.current_step = 0
        self.current_state = None
        self.history = {"observation": [], "action": [], "reward": [], "info": []}
        self.action_pipeline = None
        self.observation_pipeline = None
        self._rescale = None
        self._build_operator_pipelines(
            cfg.get("action_operators") or [],
            cfg.get("observation_operators") or [],
        )
        self.ref_book = ReferenceBook(cfg.get("csv_14079"))
        self.shot = int(self.fixed_shot or self.train_shots[0])
        self.start_ms_choices = [int(v) for v in (cfg.get("start_ms_choices") or [700])]
        self.start_ms = int(self.start_ms_choices[0])
        self.duration_ms = float(cfg.get("duration_ms", 1250.0))
        self.duration_ms_by_shot = {
            int(key): float(value)
            for key, value in dict(cfg.get("duration_ms_by_shot") or {}).items()
        }
        self.physics_dr = dict(cfg.get("physics_dr") or {"enabled": False})
        self._physics = _identity_physics()
        self._act_fifo: deque = deque()
        self.residual = dict(cfg.get("residual") or {"enabled": False})
        self._pid = None
        self._teacher = None
        self._last_obs_v1 = np.zeros(8, dtype=np.float32)
        self.prev_action = np.zeros(self.action_dim, dtype=float)
        self._delayed_meas = np.zeros(4, dtype=float)
        self._last_raw: Dict[str, Any] = {}
        self.ipf_scale = load_ipf_scale()
        self._base_seed = cfg.get("seed", None)
        worker = _worker_index(cfg)
        if self._base_seed is None or self._base_seed == "":
            self.rng = np.random.default_rng()
        else:
            self.rng = np.random.default_rng(int(self._base_seed) * 1000 + worker)
        self._install_noise_pipeline(cfg)
        self.obs_delay_steps = self._configured_delay_steps()
        self._last_command = np.zeros(self.action_dim, dtype=float)
        self._last_ipf_norm = np.zeros(11, dtype=float)
        self._apply_terminal_schedule()

    def _install_noise_pipeline(self, cfg: Dict[str, Any]) -> None:
        noise_ops = cfg.get("noise_operators")
        if noise_ops is None:
            if self.obs_version == "v2":
                noise_ops = default_noise_ops_v2()
            elif self.obs_version == "v3":
                noise_ops = default_noise_ops_v3()
            else:
                noise_ops = default_noise_ops()
        delay_steps = int(cfg.get("obs_delay_steps", 4))
        delay_ops = cfg.get("delay_operators")
        if delay_ops is None:
            # v3 delays the four measurements and the 11 coil currents together.
            channels = list(range(15)) if self.obs_version in ("v2", "v3") else [0, 1, 2, 3]
            delay_ops = default_delay_ops(delay_steps, channels)
        has_delay = any(op.get("name") == "delay" for op in noise_ops)
        if self.apply_obs_noise:
            ops = list(noise_ops)
        else:
            ops = [op for op in noise_ops if op.get("name") == "delay"]
        if self.apply_obs_delay and not has_delay:
            ops += list(delay_ops)
        self._noise_pipeline = build_noise_pipeline(ops, self.rng) if ops else None
        if self._noise_pipeline is not None:
            self._noise_pipeline.bind_rng(self.rng)

    def _configured_delay_steps(self) -> int:
        if not self.apply_obs_delay or self._noise_pipeline is None:
            return 0
        for op in self._noise_pipeline.operators:
            if isinstance(op, _Delay):
                return int(op.delay_steps)
        return 0

    def _build_operator_pipelines(self, action_operators=None,
                                  observation_operators=None):
        action_operators = list(
            self.config.get("action_operators", action_operators or []))
        self._rescale = None
        self.action_pipeline = None
        for spec in action_operators:
            if spec.get("name") == "rescale":
                params = spec.get("params") or {}
                self._rescale = (
                    np.asarray(params.get("min_value"), dtype=float),
                    np.asarray(params.get("max_value"), dtype=float),
                    bool(params.get("forward_mode", True)),
                )
        try:
            from fusion_control.operator import build_operator_pipeline
        except Exception:
            return
        if action_operators:
            self.action_pipeline = build_operator_pipeline(action_operators)
        obs_ops = list(
            self.config.get("observation_operators", observation_operators or []))
        if obs_ops:
            self.observation_pipeline = build_operator_pipeline(obs_ops)

    def _reset_operator_pipelines(self) -> None:
        if hasattr(self.reward_fn, "reset"):
            self.reward_fn.reset()
        if self.action_pipeline is not None:
            self.action_pipeline.reset()
        if self.observation_pipeline is not None:
            self.observation_pipeline.reset()

    def _reset_history_buffers(self) -> None:
        for key in self.history:
            self.history[key] = []

    def _record_history(self, observation=None, action=None, reward=None, info=None):
        if observation is not None:
            self.history["observation"].append(observation)
        if action is not None:
            self.history["action"].append(action)
        if reward is not None:
            self.history["reward"].append(reward)
        if info is not None:
            self.history["info"].append(info)

    def _horizon(self) -> int:
        if self.level_table:
            return int(level_spec(self.curriculum_level)["horizon"])
        return horizon_for(self.curriculum_level, self.base_max_steps, self.full_max_steps)

    def set_curriculum_level(self, level: float) -> None:
        level = float(min(max(level, 0.0), 1.0))
        if abs(level - float(self.curriculum_level)) > 1e-9:
            # Stored conditions were drawn from the previous level's table.
            self._replay_buf.clear()
        self.curriculum_level = level
        if not self._fixed_max_steps:
            self.max_steps = self._horizon()
        self._apply_terminal_schedule()

    def _apply_terminal_schedule(self) -> None:
        schedule = self.config.get("terminal_schedule")
        if not schedule or self.is_evaluation:
            return
        low, high = float(schedule[0]), float(schedule[1])
        level = float(self.curriculum_level)
        self.reward_fn.terminal_reward = low + (high - low) * level

    def _pull_curriculum(self) -> None:
        if self.ignore_curriculum_file:
            return
        path = self.curriculum_file or os.environ.get("DINA_CURRICULUM_FILE", "")
        if not path or not Path(path).is_file():
            return
        try:
            import json
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if "level" in payload:
            self.set_curriculum_level(float(payload["level"]))

    def _reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        if self._noise_pipeline is not None:
            self._noise_pipeline.bind_rng(self.rng)

    def _level_scale(self) -> float:
        if self.level_table:
            amp = float(level_spec(self.curriculum_level)["physics_amp"])
            return amp * float(self.physics_dr.get("scale", 1.0))
        return float(self.curriculum_level) * float(self.physics_dr.get("scale", 1.0))

    def _physics_spec(self) -> dict:
        """Configured randomization terms, restricted to the level table when gated."""
        spec = dict(self.physics_dr or {})
        if not self.level_table or not spec.get("enabled", False):
            return spec
        allowed = set(level_spec(self.curriculum_level)["physics"])
        for key in ("client", "vs_pid", "variants", "dina"):
            spec[key] = bool(spec.get(key, key == "client")) and key in allowed
        spec["enabled"] = any(spec[key] for key in ("client", "vs_pid", "variants", "dina"))
        return spec

    def _sample_physics(self) -> dict:
        spec = self._physics_spec()
        if not spec.get("enabled", False):
            return _identity_physics()
        level = self._level_scale()
        rng = self.rng
        out = _identity_physics()
        if spec.get("client", True):
            out["gain"] = 1.0 + level * rng.uniform(-0.1, 0.1, size=6)
            out["bias"] = level * rng.uniform(-1.0, 1.0, size=6) * _BIAS_SCALE
            out["act_delay"] = int(rng.integers(0, 1 + int(round(2 * level))))
            out["meas_bias"] = level * rng.uniform(-1.0, 1.0, size=4) * _MEAS_BIAS_SCALE
            draw = float(rng.uniform(0.5, 1.5))
            out["noise_mult"] = 1.0 + level * (draw - 1.0)
        if spec.get("vs_pid", False):
            out["vs_pid_scale"] = {
                "kp": float(1.0 + level * rng.uniform(-0.2, 0.2)),
                "kd": float(1.0 + level * rng.uniform(-0.2, 0.2)),
            }
        names = list(spec.get("variant_names") or [])
        if spec.get("variants", False) and names:
            out["variant"] = str(rng.choice(np.asarray(names)))
        if spec.get("dina", False):
            # Transport parameters re-read from dina_data.dat at every plant RESET.
            out["dina_overrides"] = {
                "te_scale": float(1.0 + level * rng.uniform(-0.25, 0.25)),
                "ne_scale": float(1.0 + level * rng.uniform(-0.25, 0.25)),
                "q_threshold": float(0.935 + level * rng.uniform(-0.055, 0.055)),
                "eccd_scale": float(1.0 + level * rng.uniform(-0.5, 0.5)),
            }
        return out

    def _apply_noise_scale(self, mult: float) -> None:
        if self._noise_pipeline is None:
            return
        for op in self._noise_pipeline.operators:
            if hasattr(op, "base_std"):
                op.std = float(op.base_std) * float(mult)

    def teacher_volts(self) -> np.ndarray:
        """Voltage of the v1 teacher for the current v1 observation.

        The teacher was trained with PF3/PF4 open, so its PF3=PF4 output never
        reached the plant. That channel is replaced by 0 V.
        """
        if self._teacher is None:
            from ray.rllib.policy.policy import Policy
            path = str(self.residual.get("teacher_path") or "")
            if not path:
                from .default_ray import teacher_path
                path = teacher_path()
            with _TEACHER_LOAD_LOCK:
                self._teacher = Policy.from_checkpoint(
                    str(Path(path).expanduser().resolve()))
            space = getattr(self._teacher, "observation_space", None)
            shape = getattr(space, "shape", None)
            if shape and int(shape[0]) != 8:
                raise RuntimeError(f"教师观测维度应为 8，得到 {shape}")
        out = self._teacher.compute_single_action(
            np.asarray(self._last_obs_v1, dtype=np.float32), explore=False)
        a_t = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=float).ravel()
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        volts = (np.clip(a_t[:lo.size], -1.0, 1.0) + 1.0) * 0.5 * (hi - lo) + lo
        volts[PF34_PAIR] = 0.0
        return volts

    def _voltage_from_normalized(self, action: np.ndarray) -> np.ndarray:
        data = np.asarray(action, dtype=float).ravel()
        if self.bias_enabled and not self.residual.get("enabled"):
            return bias_map_volts(self.bias_map, data, self.bias_volts, ACTION_MIN, ACTION_MAX)
        if self.residual.get("enabled") and self.residual.get("base") == "teacher":
            scale = np.asarray(self.residual.get("scale_v") or [150, 40, 30, 30, 60, 60], dtype=float)
            base = self.teacher_volts()
            volts = base + scale[:data.size] * np.clip(data, -1.0, 1.0)
            return np.clip(volts, ACTION_MIN, ACTION_MAX)
        if self.residual.get("enabled"):
            scale = np.asarray(
                self.residual.get("scale_v", [200, 40, 30, 30, 60, 60]), dtype=float)
            if self._pid is None:
                from .baseline_pid import DecoupledPID
                self._pid = DecoupledPID()
            base = self._pid.compute(self._delayed_meas, self.target, dt_ms=1.0)
            volts = base + scale[:data.size] * np.clip(data, -1.0, 1.0)
            return np.clip(volts, ACTION_MIN, ACTION_MAX)
        if self.action_pipeline is not None:
            data = np.asarray(self.action_pipeline(data), dtype=float).ravel()
        elif self._rescale is not None:
            lo, hi, forward = self._rescale
            if forward:
                data = (data - lo) / (hi - lo + 1e-10) * 2.0 - 1.0
            else:
                data = (data + 1.0) * 0.5 * (hi - lo) + lo
        return data

    def _apply_actuator(self, volts: np.ndarray) -> np.ndarray:
        gain = np.asarray(self._physics.get("gain", np.ones(6)), dtype=float)
        bias = np.asarray(self._physics.get("bias", np.zeros(6)), dtype=float)
        data = np.asarray(volts, dtype=float).ravel()
        width = min(data.size, gain.size, bias.size)
        data[:width] = gain[:width] * data[:width] + bias[:width]
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        data[:lo.size] = np.clip(data[:lo.size], lo, hi)
        return data

    def _delay_action(self, volts: np.ndarray) -> np.ndarray:
        delay = int(self._physics.get("act_delay", 0))
        data = np.asarray(volts, dtype=float).ravel()
        if delay <= 0:
            self._act_fifo.clear()
            return data
        if len(self._act_fifo) != delay:
            self._act_fifo = deque(
                [np.zeros(data.size) for _ in range(delay)], maxlen=delay)
        held = np.array(self._act_fifo.popleft(), copy=True)
        self._act_fifo.append(np.array(data, copy=True))
        return held

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        volts = self._voltage_from_normalized(action)
        total = np.array(volts, dtype=float, copy=True)
        for idx in self.dead_pairs:
            if idx < total.size:
                total[idx] = 0.0
        self._last_total_volts = total
        volts = self._apply_actuator(volts)
        volts = self._delay_action(volts)
        for idx in self.dead_pairs:
            volts[idx] = 0.0
        self._last_command = np.asarray(volts, dtype=float).ravel()
        return expand_symmetric_pf(volts)

    def _select_shot(self) -> int:
        if self.fixed_shot is not None:
            return int(self.fixed_shot)
        return int(self.rng.choice(np.asarray(self.train_shots, dtype=int)))

    def start_ms_choices_for(self, level: float) -> list[int]:
        choices = [int(v) for v in self.start_ms_choices] or [700]
        if self.level_table:
            allowed = [int(v) for v in level_spec(level)["start_ms"]]
            picked = [item for item in choices if item in allowed]
            return picked or allowed
        if float(level) < 0.5:
            return [700] if 700 in choices else [choices[0]]
        return choices

    def _duration_for_shot(self, shot: int) -> float:
        return float(self.duration_ms_by_shot.get(int(shot), self.duration_ms))

    def _pick_start_ms(self) -> int:
        override = self.config.get("start_ms_override")
        if override is not None:
            return int(override)
        choices = self.start_ms_choices_for(self.curriculum_level)
        end = self._duration_for_shot(self.shot) - 10.0
        feasible = [item for item in choices
                    if min(item + float(self.max_steps), self.cutoff_ms) <= end]
        if not feasible:
            feasible = [min(choices)]
        return int(self.rng.choice(np.asarray(feasible, dtype=int)))

    def _meas_ka(self, raw: Dict[str, Any]) -> Dict[str, float]:
        ip_a = float(raw.get("Ip", raw.get("ip_A", 0.0)) or 0.0)
        return {
            "Ip": ip_a / 1000.0,
            "Rmin": float(raw.get("Rmin", raw.get("xleft_m", 0.0)) or 0.0),
            "Rmax": float(raw.get("Rmax", raw.get("xright_m", 0.0)) or 0.0),
            "kappa": float(raw.get("kappa", raw.get("elong", 0.0)) or 0.0),
        }

    def physical_measurement(self, info: Dict[str, Any]) -> np.ndarray:
        """Return [Ip kA, Rmin, Rmax, kappa] with no noise and no delay."""
        meas = self._meas_ka(info)
        return np.array(
            [meas["Ip"], meas["Rmin"], meas["Rmax"], meas["kappa"]], dtype=float)

    def _lookup_target(self, time_ms: float) -> np.ndarray:
        return self.ref_book.target(self.shot, time_ms, self.target_params).astype(float)

    def _assign_target_params(self, meas0: np.ndarray, t0: float) -> None:
        if self._target_override:
            params = dict(self._target_override)
            anchor = params.get("anchor")
            if str(params.get("mode")) == TWO_PHASE_MODE:
                self.target_params = build_two_phase(
                    float(params.get("t0_ms", t0)),
                    tuple(meas0 if anchor is None else anchor),
                    float(params.get("ip_flat_kA", 500.0)),
                    tuple(params.get("shape_flat", (0.31, 1.25, 1.9))),
                    ip_profile=str(params.get("ip_profile", "linear")),
                    shape_end_ms=params.get("shape_end_ms"),
                    shape_profile=str(params.get("shape_profile", "linear")),
                    ip_change=params.get("ip_change"),
                    shape_change=params.get("shape_change"),
                    rate=float(self.target_rand.get("ip_rate_max_kA_per_ms", 1.5)))
                return
            self.target_params = TargetParams(
                mode=str(params.get("mode", "anchored_random")),
                t0_ms=float(params.get("t0_ms", t0)),
                anchor=tuple(meas0 if anchor is None else anchor),
                ip_flat_kA=float(params.get("ip_flat_kA", 500.0)),
                shape_flat=tuple(params.get("shape_flat", (0.31, 1.25, 1.9))),
                ip_ramp_ms=float(params.get("ip_ramp_ms", 100.0)),
                shape_ramp_ms=float(params.get("shape_ramp_ms", 50.0)),
                rampdown_start_ms=params.get("rampdown_start_ms"),
                rampdown_rate_kA_per_ms=float(params.get("rampdown_rate_kA_per_ms", 1.25)),
            )
            if self.target_params.mode in ("table", "fixed"):
                self.target_params = None
            elif self.target_params.mode == "table_14079_shape":
                return
            elif self.target_params.mode == "anchored_random":
                apply_ramp_limits(self.target_params, self.target_rand)
            return
        if self.target_mode == "fixed" or self.shot == TEST_SHOT:
            self.target_params = None
            return
        if self.target_mode in ("table", ""):
            self.target_params = None
            return
        if self.target_mode in (TWO_PHASE_MODE, "two_phase_only"):
            cfg = dict(self.target_rand)
            if self.target_mode == "two_phase_only":
                cfg["mode_probs"] = {TWO_PHASE_MODE: 1.0}
            params = TwoPhaseSampler(cfg, self.rng).sample(
                self.shot, t0, meas0, level_spec(self.curriculum_level))
            self.target_params = None if params.mode == "table" else params
            return
        from .references import TargetSampler
        sampler = TargetSampler(self.target_rand, self.rng)
        if self.target_mode == "anchored_random":
            cfg = dict(self.target_rand)
            cfg["mode_probs"] = {"anchored_random": 1.0}
            sampler = TargetSampler(cfg, self.rng)
        elif self.target_mode == "own_experiment":
            self.target_params = TargetParams(
                mode="own_experiment", t0_ms=t0, anchor=tuple(meas0))
            return
        self.target_params = sampler.sample(
            self.shot, t0, meas0, self.curriculum_level, float(self.max_steps))

    def _plant_vector(self, raw: Dict[str, Any]) -> np.ndarray:
        ipf = np.asarray(raw.get("I_PF", np.zeros(12)), dtype=float).ravel()
        if ipf.size < 11:
            ipf = np.pad(ipf, (0, 11 - ipf.size))
        meas = np.array([
            float(raw.get("Ip", 0.0) or 0.0),
            float(raw.get("Rmin", 0.0) or 0.0),
            float(raw.get("Rmax", 0.0) or 0.0),
            float(raw.get("kappa", 0.0) or 0.0),
        ], dtype=float)
        bias = np.asarray(self._physics.get("meas_bias", np.zeros(4)), dtype=float)
        meas[0] *= 1.0 + float(bias[0])
        meas[1:] = meas[1:] + bias[1:4]
        if self.obs_version in ("v2", "v3"):
            vec = np.concatenate([meas, ipf[:11]])
        else:
            vec = meas
        if self._noise_pipeline is not None:
            vec = np.asarray(self._noise_pipeline(vec), dtype=float)
        return vec

    def _target_rate(self, time_ms: float) -> np.ndarray:
        forward = self._lookup_target(time_ms + 1.0)
        backward = self._lookup_target(time_ms - 1.0)
        return (forward - backward) / 2.0

    def _coil_current(self, raw: Dict[str, Any]) -> np.ndarray:
        """11 coil currents from the plant, before observation noise and delay."""
        ipf = np.asarray(raw.get("I_PF", np.zeros(12)), dtype=float).ravel()
        if ipf.size < 11:
            ipf = np.pad(ipf, (0, 11 - ipf.size))
        return ipf[:11]

    def _compose_obs(self, raw: Dict[str, Any], step_index: int | None = None) -> np.ndarray:
        self._last_raw = raw if isinstance(raw, dict) else {}
        time_ms = float(raw.get("time_ms", 0.0) or 0.0)
        target = self._lookup_target(time_ms)
        self.target = target.astype(self.dtype)
        vec = self._plant_vector(raw)
        delayed = np.array([
            float(vec[0]) / 1000.0, float(vec[1]), float(vec[2]), float(vec[3])], dtype=float)
        self._delayed_meas = delayed
        # v1 teacher input: delayed measurement + current target, both Ip divided by 500 kA.
        self._last_obs_v1 = scale_policy_obs(
            np.concatenate([delayed, np.asarray(target, dtype=float)])).astype(np.float32)
        if self.obs_version == "v2":
            ipf = vec[4:15] if vec.size >= 15 else np.zeros(11)
            self._last_ipf_norm = np.asarray(ipf[:11], dtype=float) / np.maximum(
                np.asarray(self.ipf_scale, dtype=float)[:11], 1e-6)
            obs = compose_v2(
                self.obs_blocks, delayed, target, self._target_rate(time_ms),
                ipf, self.prev_action, self.ipf_scale, skip_coils=self.skip_coils,
                tau_ms=float(self.config.get("dref_tau_ms", 50.0)))
            if obs.size != self.observation_dim:
                fixed = np.zeros(self.observation_dim, dtype=np.float32)
                width = min(obs.size, fixed.size)
                fixed[:width] = obs[:width]
                return fixed
            return obs.astype(self.dtype)
        if self.obs_version == "v3":
            err = tracking_error(target, delayed)
            coils = self._coil_current(raw if isinstance(raw, dict) else {})
            prev = box_normalized(self._last_total_volts, ACTION_MIN, ACTION_MAX)
            if self._err_fresh:
                self._err_obs.reset(err)
                self._ipf0 = np.array(coils, copy=True)
                self._err_fresh = False
            else:
                self._err_obs.update(err, prev)
            # Coils in the plant vector are delayed and noised with the measurements.
            # The critic below keeps the raw currents.
            delayed_coils = vec[4:15] if vec.size >= 15 else coils
            from .wall import wall_triple
            policy = self._err_obs.compose(
                self._target_rate(time_ms), prev, pair_coil_obs(delayed_coils),
                rmin_m=float(delayed[1]), wall_m=wall_triple(self.shot)[0])
            step = self.current_step if step_index is None else int(step_index)
            true_err = tracking_error(target, self.physical_measurement(
                raw if isinstance(raw, dict) else {}))
            critic = compose_critic(
                coils, self._ipf0, true_err, time_ms, step, int(self.max_steps),
                float(self.curriculum_level), self._physics, self.bias_volts,
                ACTION_MIN, ACTION_MAX, ipf_scale=self.ipf_scale,
                err_scale=self._err_obs.scale)
            return np.concatenate([policy, critic]).astype(self.dtype)
        obs = np.concatenate([delayed.astype(self.dtype), self.target])
        return scale_policy_obs(obs).astype(self.dtype)

    def _params_dict(self) -> dict:
        params = self.target_params
        if params is None:
            mode = "fixed" if self.shot == TEST_SHOT or self.target_mode == "fixed" else "table"
            return {"mode": mode, "ip_scale": None, "start_ms": self.start_ms}
        if isinstance(params, TableVariantParams) or getattr(params, "mode", "") == TABLE_VARIANT_MODE:
            return {
                "mode": TABLE_VARIANT_MODE,
                "t0_ms": float(getattr(params, "t0_ms", self.start_ms)),
                "anchor": [float(v) for v in params.anchor],
                "ip_flat_kA": float(params.ip_flat_kA),
                "kappa_flat": float(params.kappa_flat),
                "ip_scale": float(params.ip_flat_kA) / 500.0,
                "shape_flat": [0.31, 1.25, float(params.kappa_flat)],
                "start_ms": self.start_ms,
            }
        if isinstance(params, TwoPhaseParams):
            return {
                "mode": params.mode,
                "t0_ms": float(params.t0_ms),
                "anchor": [float(v) for v in params.anchor],
                "start": [float(v) for v in params.start],
                "ip_800_kA": float(params.ip_800_kA),
                "ip_flat_kA": float(params.ip_flat_kA),
                "shape_flat": [float(v) for v in params.shape_800],
                "ip_profile": params.ip_profile,
                "shape_end_ms": float(params.shape_end_ms),
                "ip_change": None if params.ip_change is None else [float(v) for v in params.ip_change],
                "shape_change": None if params.shape_change is None else [
                    float(params.shape_change[0]), float(params.shape_change[1]),
                    [float(v) for v in params.shape_change[2]]],
                "catch_up": bool(params.catch_up),
                "ip_scale": float(params.ip_flat_kA) / 500.0,
                "start_ms": self.start_ms,
            }
        return {
            "mode": params.mode,
            "t0_ms": float(params.t0_ms),
            "anchor": [float(v) for v in params.anchor],
            "ip_flat_kA": float(params.ip_flat_kA),
            "shape_flat": [float(v) for v in params.shape_flat],
            "ip_ramp_ms": float(params.ip_ramp_ms),
            "shape_ramp_ms": float(params.shape_ramp_ms),
            "rampdown_start_ms": params.rampdown_start_ms,
            "ip_scale": float(params.ip_flat_kA) / 500.0,
            "start_ms": self.start_ms,
        }

    def _ensure_pid(self) -> None:
        if not self.residual.get("enabled"):
            self._pid = None
            return
        if self._pid is None:
            from .baseline_pid import DecoupledPID
            path = str(self.residual.get("pid_gains") or "")
            self._pid = DecoupledPID.from_file(path) if path else DecoupledPID()
        else:
            self._pid.reset()

    def _install_start_bias(self) -> None:
        """Bias from the start row only; zero-volt start when the bias is off."""
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        if self.bias_enabled:
            try:
                self.bias_volts = start_bias_volts(self.shot, self.start_ms, lo, hi)
            except (FileNotFoundError, KeyError):
                if str(self.action_bias.get("missing", "error")) != "zero":
                    raise
                self.bias_volts = np.zeros(lo.size, dtype=float)
        else:
            self.bias_volts = np.zeros(lo.size, dtype=float)
        for idx in self.dead_pairs:
            self.bias_volts[idx] = 0.0
        self._last_total_volts = np.array(self.bias_volts, copy=True)
        if self.obs_version == "v3" and not self.residual.get("enabled"):
            # v3 prev_action is the normalized total voltage, not the raw action.
            self.prev_action = box_normalized(self._last_total_volts, lo, hi)

    def zero_volt_policy_action(self) -> np.ndarray:
        """Normalized action that commands 0 V on every pair under the current mapping."""
        if self.bias_enabled and not self.residual.get("enabled"):
            return bias_map_action(self.bias_map, np.zeros(len(ACTION_MIN)), self.bias_volts,
                                   ACTION_MIN, ACTION_MAX).astype(np.float32)
        return np.asarray(zero_volt_action(), dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None,
              initial_state: Optional[np.ndarray] = None):
        if seed is not None:
            self._reseed(int(seed))
        self._pull_curriculum()
        self._reset_operator_pipelines()
        self._reset_history_buffers()
        if self._noise_pipeline is not None:
            self._noise_pipeline.reset()
            self._noise_pipeline.bind_rng(self.rng)
        self.current_step = 0
        self._act_fifo.clear()
        self._ensure_pid()
        if self.residual.get("enabled"):
            self.prev_action = np.zeros(self.action_dim, dtype=float)
        else:
            self.prev_action = np.asarray(zero_volt_action(), dtype=float)
        cond_state, tries = self._next_condition()
        main_rng = self.rng
        if self.replayed:
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = cond_state
        try:
            raw = self._reset_condition()
        finally:
            # Observation noise keeps drawing from the main stream, so a replay
            # repeats the episode conditions but not its noise.
            self.rng = main_rng
        self._episode_cond = (cond_state, tries) if self.replay_prob > 0.0 else None
        obs = self._compose_obs(raw)
        self.current_state = obs
        info = self._step_info(raw)
        self._record_history(observation=obs, info=info)
        return obs, info

    def _next_condition(self) -> tuple[dict, int]:
        """RNG state that draws this episode's shot, start, physics and target."""
        if self._replay_buf and self.rng.random() < self.replay_prob:
            state, tries = self._replay_buf.popleft()
            self.replayed = True
            return state, int(tries) + 1
        self.replayed = False
        state = copy.deepcopy(self.rng.bit_generator.state) if self.replay_prob > 0.0 else {}
        return state, 0

    def _note_disruption(self) -> None:
        """Queue the episode conditions for replay if it disrupted early."""
        cond = self._episode_cond
        self._episode_cond = None
        if cond is None or self.replay_prob <= 0.0:
            return
        state, tries = cond
        # current_step counts completed steps; the disrupting step is one more.
        if self.current_step + 1 < EARLY_STEPS and tries < self.replay_tries:
            self._replay_buf.append((state, tries))

    def _reset_condition(self):
        self.shot = self._select_shot()
        self._physics = self._sample_physics()
        self._apply_noise_scale(float(self._physics.get("noise_mult", 1.0)))
        self.start_ms = self._pick_start_ms()
        self._install_start_bias()
        self._err_fresh = True
        raw = {}
        if hasattr(self.engine, "reset"):
            reset_kwargs = {
                "shot": self.shot,
                "checkpoint_ms": int(self.start_ms),
            }
            if self._physics.get("vs_pid_scale"):
                reset_kwargs["vs_pid_scale"] = dict(self._physics["vs_pid_scale"])
            if self._physics.get("variant"):
                reset_kwargs["variant"] = self._physics["variant"]
            fixed = self.config.get("dina_overrides_fixed")
            if fixed:
                reset_kwargs["dina_overrides"] = dict(fixed)
            elif self._physics.get("dina_overrides"):
                reset_kwargs["dina_overrides"] = dict(self._physics["dina_overrides"])
            if self.pf34_enabled:
                reset_kwargs["pf34_connect"] = True
                reset_kwargs["pf34_res_ohm"] = float(self.pf34_res_ohm)
            try:
                raw = self.engine.reset(**reset_kwargs) or {}
            except TypeError:
                raw = self.engine.reset(shot=self.shot) or {}
        if not isinstance(raw, dict):
            raw = {"Ip": 0.0, "Rmin": 0.0, "Rmax": 0.0, "kappa": 0.0,
                   "time_ms": float(self.start_ms)}
        meas0 = self.physical_measurement(raw)
        t0 = float(raw.get("time_ms", self.start_ms) or self.start_ms)
        self._assign_target_params(meas0, t0)
        return raw

    def _step_info(self, result: Dict[str, Any]) -> dict:
        info = dict(result) if isinstance(result, dict) else {}
        info["shot"] = self.shot
        info["target"] = np.asarray(self.target if self.target is not None else np.zeros(4), dtype=float)
        info["target_params"] = self._params_dict()
        info["obs_delay_steps"] = int(self.obs_delay_steps)
        info["start_ms"] = int(self.start_ms)
        info["curriculum_level"] = float(self.curriculum_level)
        info["replayed"] = bool(self.replayed)
        if self.target is not None:
            info["rel_err"] = [
                float(value) for value in relative_errors(self._meas_ka(result), self.target)
            ]
        info["terminal_reward"] = float(self.reward_fn.terminal_reward)
        info["obs_v1"] = [float(v) for v in self._last_obs_v1]
        info["pf34_enabled"] = bool(self.pf34_enabled)
        time_ms = info.get("time_ms")
        if time_ms is not None:
            info["phase"] = phase_of(float(time_ms))
        info["action_bias_v"] = [float(v) for v in self.bias_volts]
        info["total_volts"] = [float(v) for v in self._last_total_volts]
        if getattr(self, "_last_command", None) is not None and len(self._last_command):
            info["cs_command_v"] = float(self._last_command[0])
        norm = getattr(self, "_last_ipf_norm", None)
        if norm is not None:
            info["ipf_norm_abs"] = [float(value) for value in np.abs(norm)]
        coils = np.asarray(info.get("I_PF", np.zeros(12)), dtype=float).ravel()
        util = coil_utilization(coils)
        info["coil_util"] = [float(value) for value in util]
        info["coil_util_max"] = float(np.max(util)) if util.size else 0.0
        if self._err_obs is not None:
            packed = self._err_obs.blocks(np.zeros(4), np.zeros(6))["e_int"]
            info["e_int"] = [float(value) for value in packed]
            info["int_paused"] = [bool(value) for value in self._err_obs.last_paused]
            info["int_at_clip"] = [bool(value) for value in self._err_obs.last_at_clip]
        return info

    def step(self, action: np.ndarray):
        norm = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        if norm.size < self.action_dim:
            padded = np.zeros(self.action_dim, dtype=float)
            padded[:norm.size] = norm
            norm = padded
        processed_action = self._process_action(norm)
        try:
            result = self.engine.step(processed_action)
        except Exception as exc:
            self._note_disruption()
            last_obs = (self.history["observation"][-1]
                        if self.history["observation"]
                        else np.zeros(self.observation_dim, dtype=self.dtype))
            return last_obs, -1000.0 * self.reward_scale, True, False, {"error": str(exc)}

        if isinstance(result, dict) and result.get("failure"):
            self._note_disruption()
            last_obs = (self.history["observation"][-1]
                        if self.history["observation"]
                        else np.zeros(self.observation_dim, dtype=self.dtype))
            info = self._step_info(result)
            info["failure"] = True
            info["reward_scaled"] = float(self.reward_fn.terminal_reward) * self.reward_scale
            self._annotate_wall(info, self._meas_ka(result), phase_of(
                float(result.get("time_ms", 0.0) or 0.0)))
            return last_obs, info["reward_scaled"], True, False, info

        obs = self._compose_obs(result, step_index=self.current_step + 1)
        meas_now = self._meas_ka(result)
        time_ms = float(result.get("time_ms", 0.0) or 0.0) if isinstance(result, dict) else 0.0
        phase = phase_of(time_ms)
        reward = float(self.reward_fn(
            observation=meas_now,
            target=self.target,
            action=norm,
            phase=phase,
            shot=self.shot,
        ))
        if not np.isfinite(reward):
            reward = 0.0
        coils_now = self._coil_current(result if isinstance(result, dict) else {})
        factor, over_limit = current_limit_factor(coils_now)
        reward *= factor
        if self.obs_version == "v3" and not self.residual.get("enabled"):
            self.prev_action = box_normalized(self._last_total_volts, ACTION_MIN, ACTION_MAX)
        else:
            self.prev_action = np.asarray(norm[:self.action_dim], dtype=float)
        info = self._step_info(result if isinstance(result, dict) else {})
        info["current_limit_factor"] = float(factor)
        info["current_overlimit"] = bool(over_limit)
        self._annotate_wall(info, meas_now, phase)
        if over_limit:
            # Same penalty table as a disruption, counted separately. The short
            # episode still feeds the early-disruption curriculum gate.
            self._note_disruption()
            penalty = float(self.reward_fn.terminal_reward) * self.reward_scale
            info["reward_scaled"] = penalty
            info["failure"] = False
            self.current_step += 1
            self.current_state = obs
            self._record_history(
                observation=obs, action=processed_action, reward=reward, info=info)
            return obs, penalty, True, False, info
        self.current_step += 1
        self.current_state = obs
        time_ms = float((result or {}).get("time_ms", 0.0) or 0.0) if isinstance(result, dict) else 0.0
        truncated = self.current_step >= self.max_steps or time_ms >= self.cutoff_ms - 1e-6
        info["reward_scaled"] = float(reward) * self.reward_scale
        self._record_history(
            observation=obs, action=processed_action, reward=reward, info=info)
        return obs, float(reward) * self.reward_scale, False, truncated, info

    def _annotate_wall(self, info: dict, meas: Dict[str, float], phase: str) -> None:
        from .wall import flat_wall_contact, on_wall

        target = info.get("target")
        target_vec = np.asarray(target if target is not None else np.zeros(4), dtype=float).ravel()
        rmin_target = float(target_vec[1]) if target_vec.size > 1 else float("nan")
        kappa_target = float(target_vec[3]) if target_vec.size > 3 else float("nan")
        info["on_wall"] = bool(on_wall(meas.get("Rmin"), self.shot))
        info["wall_contact"] = bool(flat_wall_contact(
            phase, meas.get("Rmin"), rmin_target, self.shot))
        info["kappa_meas"] = float(meas.get("kappa", float("nan")))
        info["kappa_ref"] = kappa_target


def _register_asymmetric_critic() -> None:
    """Workers unpickle this module before they build the policy."""
    try:
        from .asymmetric_critic import ensure_registered
        ensure_registered()
    except Exception as exc:
        print(f"asymmetric critic registration skipped: {exc}", flush=True)


_register_asymmetric_critic()
