"""Controller with operator pipelines (fusion_control.controller.base_controller, step part only).

step(observation, target, info):
    processed_target = target_pipeline(target)
    processed_obs    = observation_pipeline(observation, context={"target": target, "info": info})
    model_input      = output_pipeline(processed_obs, context={"target": processed_target, ...})
    action           = action_pipeline(policy(model_input, processed_target, info), context={"info": info})
Each pipeline starts with extract2numpy; arrays are cast to ``dtype`` (float32) on entry.
"""
from typing import Any, Dict, Optional

import numpy as np

from ..operator import build_operator_pipeline


class BaseController:
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = dict(config or {})
        self.dtype = self.config.get("dtype", np.float32)
        self._build_operator_pipelines()
        self._reset_operator_pipelines()

    def policy(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, observation: np.ndarray, target: np.ndarray, info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        processed_target = self._process_target(target, info=info)
        processed_observation = self._process_observation(observation, target=target, info=info)
        model_input = self._process_output(processed_observation, processed_target, info=info)
        action = self.policy(model_input, processed_target, info=info)
        return self._process_action(action, info=info)

    def reset(self):
        self._reset_operator_pipelines()

    def _build_operator_pipelines(self, action_operators: Any = (), observation_operators: Any = (),
                                  target_operators: Any = (), output_operators: Any = ()):
        cfg = self.config
        self.observation_pipeline = build_operator_pipeline(
            [{"name": "extract2numpy", "params": {"keys": cfg.get("observation_names")}}]
            + list(cfg.get("observation_operators", observation_operators)))
        self.action_pipeline = build_operator_pipeline(
            [{"name": "extract2numpy", "params": {"keys": cfg.get("action_names")}}]
            + list(cfg.get("action_operators", action_operators)))
        self.target_pipeline = build_operator_pipeline(
            [{"name": "extract2numpy", "params": {"keys": cfg.get("target_names")}}]
            + list(cfg.get("target_operators", target_operators)))
        self.output_pipeline = build_operator_pipeline(list(cfg.get("output_operators", output_operators)))

    def _reset_operator_pipelines(self):
        for p in (self.observation_pipeline, self.action_pipeline, self.target_pipeline, self.output_pipeline):
            if p:
                p.reset()

    def _as_array(self, x):
        if isinstance(x, dict):
            return x
        out = np.array(x, dtype=self.dtype, copy=True)
        return out.reshape(1) if out.ndim == 0 else out

    def _process_observation(self, observation, target=None, info=None):
        processed = self._as_array(observation)
        if self.observation_pipeline:
            processed = self.observation_pipeline(processed, context={"target": target, "info": info or {}})
        return processed

    def _process_output(self, observation, target=None, info=None):
        if self.output_pipeline:
            return self.output_pipeline(observation, context={"target": target, "info": info or {}})
        return observation

    def _process_action(self, action, info=None):
        processed = self._as_array(action)
        if self.action_pipeline:
            processed = self.action_pipeline(processed, context={"info": info or {}})
        return processed

    def _process_target(self, target, info=None):
        if target is None:
            return None
        processed = self._as_array(target)
        if self.target_pipeline:
            processed = self.target_pipeline(processed, context={"target": processed, "info": info or {}})
        return processed
