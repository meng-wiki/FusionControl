"""Gymnasium simulator wrapping the DINA plant with time-varying targets."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .references import TRAIN_SHOTS, ReferenceBook
from .rewards import DinaTrackingReward, relative_errors, reward_function_config

_IP_NOISE_A = 6000.0
# Policy sees Ip in units of 500 kA. Rmin/Rmax/kappa stay in metres / dimensionless,
# so the eight inputs are all order-1. Reward still uses physical kA.
IP_OBS_SCALE = 500.0
# CS, PF1=PF2, PF3=PF4, PF5=PF6, PF7=PF8, PF9=PF10. VS stays on the plant PID.
PAIR_TO_COIL = (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)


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
    def __init__(self, mean: float, std: float, channels: Sequence[int] | None):
        self.mean = float(mean)
        self.std = float(std)
        self.channels = None if channels is None else list(channels)

    def reset(self) -> None:
        return None

    def __call__(self, data: np.ndarray) -> np.ndarray:
        out = np.array(data, dtype=float, copy=True)
        if self.channels is None:
            out = out + np.random.normal(self.mean, self.std, size=out.shape)
        else:
            for idx in self.channels:
                out[idx] = out[idx] + np.random.normal(self.mean, self.std)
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

    def __call__(self, data: np.ndarray) -> np.ndarray:
        out = np.array(data, dtype=float, copy=True)
        for op in self.operators:
            out = op(out)
        return out


def default_noise_ops() -> list[dict]:
    return [
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": _IP_NOISE_A, "channels": [0]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.005, "channels": [1]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.03, "channels": [2]}},
        {"name": "gaussian_noise", "params": {
            "mean": 0.0, "std": 0.03, "channels": [3]}},
        {"name": "delay", "params": {
            "delay_steps": 4, "channels": [0, 1, 2, 3]}},
    ]


def build_noise_pipeline(ops: Sequence[dict] | None) -> _ObsNoisePipeline:
    steps = []
    for spec in ops or []:
        name = spec["name"]
        params = dict(spec.get("params") or {})
        if name == "gaussian_noise":
            steps.append(_GaussianNoise(
                params.get("mean", 0.0), params.get("std", 0.0),
                params.get("channels")))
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


class DinaSimulator(_GymBase):
    """8-d observation: noisy/delayed measures + current (undelayed) targets."""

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
        if cfg.get("is_evaluation"):
            self.apply_obs_noise = bool(cfg.get("apply_obs_noise", False))
        self.ref_book = ReferenceBook(cfg.get("csv_14079"))
        self.shot = int(self.fixed_shot or self.train_shots[0])
        self.observation_dim = int(cfg.get("observation_dim", 8))
        self.action_dim = int(cfg.get("action_dim", 6))
        self.max_steps = int(cfg.get("max_steps", 200))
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
        noise_ops = cfg.get("noise_operators")
        if noise_ops is None:
            noise_ops = default_noise_ops()
        self._noise_pipeline = (
            build_noise_pipeline(noise_ops) if self.apply_obs_noise else None
        )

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

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        data = np.asarray(action, dtype=float).ravel()
        if self.action_pipeline is not None:
            data = np.asarray(self.action_pipeline(data), dtype=float).ravel()
        elif self._rescale is not None:
            lo, hi, forward = self._rescale
            if forward:
                data = (data - lo) / (hi - lo + 1e-10) * 2.0 - 1.0
            else:
                data = (data + 1.0) * 0.5 * (hi - lo) + lo
        return expand_symmetric_pf(data)

    def _select_shot(self) -> int:
        if self.fixed_shot is not None:
            return int(self.fixed_shot)
        return int(np.random.choice(self.train_shots))

    def _meas_ka(self, raw: Dict[str, Any]) -> Dict[str, float]:
        ip_a = float(raw.get("Ip", raw.get("ip_A", 0.0)) or 0.0)
        return {
            "Ip": ip_a / 1000.0,
            "Rmin": float(raw.get("Rmin", raw.get("xleft_m", 0.0)) or 0.0),
            "Rmax": float(raw.get("Rmax", raw.get("xright_m", 0.0)) or 0.0),
            "kappa": float(raw.get("kappa", raw.get("elong", 0.0)) or 0.0),
        }

    def _lookup_target(self, time_ms: float) -> np.ndarray:
        return self.ref_book.target(self.shot, time_ms).astype(self.dtype)

    def _compose_obs(self, raw: Dict[str, Any]) -> np.ndarray:
        meas_a = np.array([
            float(raw.get("Ip", 0.0) or 0.0),
            float(raw.get("Rmin", 0.0) or 0.0),
            float(raw.get("Rmax", 0.0) or 0.0),
            float(raw.get("kappa", 0.0) or 0.0),
        ], dtype=self.dtype)
        if self._noise_pipeline is not None:
            meas_a = np.asarray(self._noise_pipeline(meas_a), dtype=self.dtype)
        meas_a[0] = meas_a[0] / 1000.0
        time_ms = float(raw.get("time_ms", 0.0) or 0.0)
        target = self._lookup_target(time_ms)
        self.target = target
        obs = np.concatenate([meas_a, target])
        return scale_policy_obs(obs).astype(self.dtype)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None,
              initial_state: Optional[np.ndarray] = None):
        if seed is not None:
            np.random.seed(seed)
        self._reset_operator_pipelines()
        self._reset_history_buffers()
        if self._noise_pipeline is not None:
            self._noise_pipeline.reset()
        self.current_step = 0
        self.shot = self._select_shot()
        raw = {}
        if hasattr(self.engine, "reset"):
            raw = self.engine.reset(shot=self.shot) or {}
        if not isinstance(raw, dict):
            raw = {"Ip": 0.0, "Rmin": 0.0, "Rmax": 0.0, "kappa": 0.0,
                   "time_ms": 700.0}
        obs = self._compose_obs(raw)
        self.current_state = obs
        self._record_history(observation=obs, info=raw if isinstance(raw, dict) else {})
        return obs, {"shot": self.shot, "time_ms": float(raw.get("time_ms", 0.0) or 0.0)}

    def step(self, action: np.ndarray):
        processed_action = self._process_action(action)
        try:
            result = self.engine.step(processed_action)
        except Exception as exc:
            last_obs = (self.history["observation"][-1]
                        if self.history["observation"]
                        else np.zeros(self.observation_dim, dtype=self.dtype))
            return last_obs, -1000.0 * self.reward_scale, True, False, {"error": str(exc)}

        if isinstance(result, dict) and result.get("failure"):
            last_obs = (self.history["observation"][-1]
                        if self.history["observation"]
                        else np.zeros(self.observation_dim, dtype=self.dtype))
            return last_obs, float(self.reward_fn.terminal_reward) * self.reward_scale, True, False, {
                "failure": True, "shot": self.shot}

        obs = self._compose_obs(result)
        reward = self.reward_fn(
            observation=self._meas_ka(result),
            target=self.target,
            action=action,
        )
        self.current_step += 1
        self.current_state = obs
        truncated = self.current_step >= self.max_steps
        info = dict(result) if isinstance(result, dict) else {}
        info["shot"] = self.shot
        info["target"] = np.asarray(self.target, dtype=float)
        info["rel_err"] = [
            float(value) for value in relative_errors(self._meas_ka(result), self.target)
        ]
        self._record_history(
            observation=obs, action=processed_action, reward=reward, info=info)
        return obs, float(reward) * self.reward_scale, False, truncated, info
