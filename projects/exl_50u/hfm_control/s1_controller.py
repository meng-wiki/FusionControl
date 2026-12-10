# -*- coding: utf-8 -*-
"""S seed 1 (iteration 1080) policy as a controller on the hfm_control interface.

Pipelines around policy() (built from default_config/system.py by fc_lite BaseController):
    obs:    extract2numpy[Ip, Rmin, Rmax, kappa] -> gaussian_noise x4 -> delay(3) -> error_penalty
            -> merge_target("default")                          => rel = (meas - T) / T, float32[4]
    action: rescale([-1,1] -> [action_min, action_max], 7 ch) -> voltage_mapping (7 -> 12 UOUT)
            -> uout_to_urec (7.2 deg/step)                       => UREC float64[12]
policy(): rel (4) + raw I_PF from info -> S 25-d observation (no integral) -> MLP mean -> 6 S pair volts
          -> inverse PSM -> UOUT (CS, PF pairs; VS = vs_uout) -> 7-d normalized action.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import scipy.io

from fc_lite.controller.base_controller import BaseController

# S training constants (obs_scales.json, coil_limits.py, start_bias.py, default_ray.py of the S code).
S_ERR_SCALE = np.array([25.0, 0.020, 0.050, 0.1])       # Ip kA, Rmin m, Rmax m, kappa
S_DREF_TAU_MS = 50.0
S_OBS_CLIP = 5.0
S_COIL_LIMIT_A = np.array([30, 14, 14, 12, 12, 12, 12, 12, 12, 12, 12], dtype=float) * 1000.0
S_COIL_CLIP = 1.2
S_ACTION_MIN = np.array([-1499, -230, -172, -172, -348, -348], dtype=float)
S_ACTION_MAX = np.array([100, 230, 172, 172, 348, 348], dtype=float)
# Fixed start bias (shot 14488 at 700 ms): CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10 [V].
S_BIAS_V = np.array([-35.83476, 16.674495, 0.0, 4.736041, -178.1175, -221.9924])
# Row of fit_params (12 UOUT channels) used for each S pair: CS, PS1, PS3, PS5, PS7, PS9.
PAIR_FIRST_SUPPLY = (0, 1, 3, 5, 7, 9)


def box_normalized(volts, lo, hi):
    return np.clip((volts - lo) / np.maximum(hi - lo, 1e-9) * 2.0 - 1.0, -1.0, 1.0)


def build_s_observation(rel_err4, target_raw, coil_amps, prev_volts, target_traj, k):
    """S 25-d observation (no integral columns) from the hfm 4-d observation.

    rel_err4:   hfm error_penalty output (meas - T) / T, [Ip, Rmin, Rmax, kappa]
    target_raw: T at this step, Ip in A
    coil_amps:  I_PF[:11] from the FGE observation (CS, PF1..PF10) [A]
    prev_volts: S pair volts applied at the previous step (start bias at k = 0)
    target_traj, k: per-step target table and step index, for the reference rate
    Blocks: e (4) = clip((T - meas)/scale), dref (4) = clip(50 ms * dT/dt / scale),
            prev (6) = box-normalized prev_volts, coil (11) = clip(I / limit, +-1.2).
    """
    err = -np.asarray(rel_err4, dtype=float)[:4] * target_raw
    err[0] /= 1000.0
    n = len(target_traj)
    rate = (target_traj[min(k + 1, n - 1)] - target_traj[max(k - 1, 0)]) / 2.0
    rate[0] /= 1000.0
    e = np.clip(np.nan_to_num(err / S_ERR_SCALE), -S_OBS_CLIP, S_OBS_CLIP)
    d = np.clip(np.nan_to_num(S_DREF_TAU_MS * rate / S_ERR_SCALE), -S_OBS_CLIP, S_OBS_CLIP)
    prev = box_normalized(prev_volts, S_ACTION_MIN, S_ACTION_MAX)
    coil = np.clip(coil_amps / S_COIL_LIMIT_A, -S_COIL_CLIP, S_COIL_CLIP)
    return np.concatenate([e, d, prev, coil])


class SPolicy:
    """25 -> 64 -> 64 -> 6 tanh MLP, policy mean only (deterministic).

    The trained first layer has 28 inputs; the last 3 are the integral columns, which are always 0
    for this model (integral off), as is kappa_w. best/s1_it1080_policy_obs25.npz keeps W0[:, :25].
    """

    def __init__(self, path):
        z = np.load(path)
        self.W0, self.b0 = z["W0"].astype(np.float64), z["b0"].astype(np.float64)
        self.W1, self.b1 = z["W1"].astype(np.float64), z["b1"].astype(np.float64)
        self.W2, self.b2 = z["W2"].astype(np.float64), z["b2"].astype(np.float64)
        self.global_timestep = int(z["global_timestep"])

        if self.W0.shape[1] != 25:
            raise ValueError(f"expected a 25-input first layer, got W0 {self.W0.shape}")

    def __call__(self, obs25: np.ndarray) -> np.ndarray:
        h = np.tanh(self.W0 @ obs25 + self.b0)
        h = np.tanh(self.W1 @ h + self.b1)
        return self.W2 @ h + self.b2


class S1Controller(BaseController):
    """config: default_config/controller.py (model_path, action_min/max, psm_config_path,
    target_trajectory, vs_uout and the four *_operators lists)."""

    def __init__(self, name: str = "S1_it1080", config: Optional[Dict[str, Any]] = None):
        cfg = dict(config or {})
        self.hfm_min = np.asarray(cfg["action_min"], dtype=float)
        self.hfm_max = np.asarray(cfg["action_max"], dtype=float)
        self.vs_uout = float(cfg.get("vs_uout", 0.0))
        fit = scipy.io.loadmat(cfg["psm_config_path"])["fit_params"]
        rows = list(PAIR_FIRST_SUPPLY)
        self.psm_slope = fit[rows, 0].astype(float)
        self.psm_icpt = fit[rows, 1].astype(float)
        self.net = SPolicy(cfg["model_path"])
        self.target_traj = np.asarray(cfg["target_trajectory"], dtype=float)
        super().__init__(name, cfg)
        self._reset_state()

    def _reset_state(self):
        self.prev_volts = S_BIAS_V.copy()
        self._k = 0
        self.trace: list[dict] = []

    def reset(self):
        super().reset()
        self._reset_state()

    @staticmethod
    def _last_info(info) -> dict:
        items = info.get("info") if isinstance(info, dict) else None
        if isinstance(items, list) and items and isinstance(items[-1], dict):
            return items[-1]
        return {}

    def _target(self, info) -> np.ndarray:
        tgt = self._last_info(info)["target"]
        keys = ("Ip", "Rmin", "Rmax", "kappa")
        return np.asarray([tgt[k] for k in keys] if isinstance(tgt, dict) else tgt, dtype=float).ravel()[:4]

    def _coil_amps(self, info) -> np.ndarray:
        obs = self._last_info(info).get("observation") or {}
        return np.asarray(obs.get("I_PF", np.zeros(12)), dtype=float).ravel()[:11]

    def policy(self, observation, target, info=None) -> np.ndarray:
        rel = np.asarray(observation, dtype=float).ravel()
        tgt = self._target(info)
        coils = self._coil_amps(info)
        obs25 = build_s_observation(rel, tgt, coils, self.prev_volts, self.target_traj, self._k)
        self._k += 1
        a = np.clip(self.net(obs25), -1.0, 1.0)
        volts = np.clip(S_BIAS_V + a * 0.5 * (S_ACTION_MAX - S_ACTION_MIN), S_ACTION_MIN, S_ACTION_MAX)
        self.prev_volts = volts.copy()
        uout = (volts - self.psm_icpt) / self.psm_slope            # inverse PSM
        uout7 = np.clip(np.concatenate([uout, [self.vs_uout]]), self.hfm_min, self.hfm_max)
        a_hfm = (uout7 - self.hfm_min) / (self.hfm_max - self.hfm_min) * 2.0 - 1.0
        self.trace.append({"obs25": obs25, "a": a, "volts_S": volts, "uout7": uout7,
                           "coil_A": coils, "target": tgt, "rel_err": rel})
        return a_hfm.astype(np.float32)
