"""FGESimulator: one FGE episode on top of HFMSocketPredictor (step/reset order of hfm_control's
projects/exl_50u/envs/Environment_enn/fge_simulator.py; no reward, no h5 output).

reset() -> ({"observation": float32[4], "target": float32[4]}, info)
step(UREC 12) -> (same dict, 0.0, terminated, truncated, info)
info = {"observation": <raw FGE dict>, "target": {key: float32[1]}}
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from fc_lite.operator.simple_ops import _to_numpy


class TargetProvider:
    """Per-step targets {key: (max_steps, 1)} in ``dtype``; at_step clamps to the last row."""

    def __init__(self, keys: Sequence[str], table: np.ndarray, dtype=np.float32):
        table = np.asarray(table, dtype=np.float64)
        self.keys = list(keys)
        self.dtype = dtype
        self._targets = {k: table[:, [j]].astype(dtype) for j, k in enumerate(self.keys)}
        self._length = len(table)

    @classmethod
    def from_config(cls, target_cfg: Dict[str, Any], max_steps: int, dt: float, dtype=np.float32):
        """hfm_control ``config.targets``: mode "constant" (values {key: v}) or
        "trajectory" (values {key: [(t_s, [v]), ...]}, linear in time, sampled at k*dt)."""
        keys = list(target_cfg["keys"])
        values = target_cfg["values"]
        if target_cfg.get("mode", "constant") == "constant":
            row = np.array([float(np.asarray(values[k]).reshape(-1)[0]) for k in keys])
            return cls(keys, np.tile(row, (max_steps, 1)), dtype)
        t = np.arange(max_steps) * dt
        cols = []
        for k in keys:
            wt = np.array([float(p[0]) for p in values[k]])
            wv = np.array([float(np.asarray(p[1]).reshape(-1)[0]) for p in values[k]])
            cols.append(np.interp(t, wt, wv))
        return cls(keys, np.stack(cols, axis=1), dtype)

    def at_step(self, current_step: int) -> Dict[str, np.ndarray]:
        idx = int(np.clip(current_step, 0, self._length - 1))
        return {k: np.array(self._targets[k][idx], copy=True, dtype=self.dtype) for k in self.keys}

    def step(self, current_step: int) -> Dict[str, np.ndarray]:
        return self.at_step(current_step)


class FGESimulator:
    def __init__(self, name: str = "HFM", config: Optional[Dict[str, Any]] = None):
        cfg = dict(config or {})
        self.name = name
        self.engine = cfg["engine"]
        self.observation_names = list(cfg["observation_names"])
        self.max_steps = int(cfg["max_steps"])
        self.dt = float(cfg.get("dt", 0.001))
        self.dtype = cfg.get("dtype", np.float32)
        self.target_provider = TargetProvider.from_config(cfg["target"], self.max_steps, self.dt, self.dtype)
        self.current_step = 0
        self.target = None
        self.history: Dict[str, list] = {}

    def _record_history(self, **kw):
        for k, v in kw.items():
            self.history.setdefault(k, []).append(v)

    def _output(self, result: Dict[str, Any]) -> Dict[str, np.ndarray]:
        obs = _to_numpy(result, self.observation_names)
        tgt = _to_numpy(self.target, self.observation_names)
        return {"observation": obs, "target": tgt}

    def reset(self):
        self.history = {}
        self.current_step = 0
        self.target = self.target_provider.at_step(0)
        result = self.engine.reset()
        info = {"observation": dict(result), "target": self.target}
        self._record_history(info=info)
        return self._output(result), info

    def step(self, action: np.ndarray):
        processed_action = np.array(action, dtype=self.dtype, copy=True)
        result = self.engine.step(processed_action)
        if result.get("failure", False):
            return self._output(result), 0.0, True, False, {"failure": True}
        self.current_step += 1
        self.target = self.target_provider.step(self.current_step)
        info = {"observation": dict(result), "target": self.target}
        self._record_history(info=info, actions=processed_action)
        truncated = self.current_step >= self.max_steps
        return self._output(result), 0.0, False, truncated, info

    def close(self):
        try:
            self.engine.close()
        except Exception:
            pass
