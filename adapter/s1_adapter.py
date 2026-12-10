"""Local adapter: S seed 1 (iteration 1080) policy behind the hfm_control interface.

hfm_control (codeup feature/sgy) is used unchanged. Its controller-side
pipelines still run around this class:

    obs:    extract2numpy[Ip, Rmin, Rmax, kappa] -> gaussian_noise -> delay(3)
            -> error_penalty  ((meas - target) / target)
    action: rescale([-1,1] -> [action_min, action_max], 7 ch)
            -> voltage_mapping (7 -> 12 UOUT) -> uout_to_urec (7.2 deg/step)
    engine: HFMSocketPredictor (PSM v4: actual = slope * UOUT + intercept, VS bypass) -> FGE

This class turns the 4-d hfm_control observation plus the raw I_PF from the
simulator info into the 28-d S policy input, runs the policy mean, and turns
the S pair voltages back into the 7-d normalized hfm_control action.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import scipy.io

from fusion_control.controller.base_controller import BaseController

HERE = Path(__file__).resolve().parent

# S training constants (cep-s code, obs_scales.json / coil_limits.py / start_bias.py / default_ray.py).
S_ERR_SCALE = np.array([25.0, 0.020, 0.050, 0.1])       # Ip kA, Rmin m, Rmax m, kappa
S_DREF_TAU_MS = 50.0
S_OBS_CLIP = 5.0
S_COIL_LIMIT_A = np.array([30, 14, 14, 12, 12, 12, 12, 12, 12, 12, 12], dtype=float) * 1000.0
S_COIL_CLIP = 1.2
S_ACTION_MIN = np.array([-1499, -230, -172, -172, -348, -348], dtype=float)
S_ACTION_MAX = np.array([100, 230, 172, 172, 348, 348], dtype=float)
# Fixed start bias, shot 14488 at 700 ms (run_meta action_origin), CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10.
S_BIAS_V = np.array([-35.83476, 16.674495, 0.0, 4.736041, -178.1175, -221.9924])

# I_PF from FGE: CS, PS1..PS10, VS. S uses the first 11 (CS, PF1..PF10).
# hfm 12-channel UOUT index of the first supply of each S pair.
PAIR_FIRST_SUPPLY = (0, 1, 3, 5, 7, 9)


def box_normalized(volts, lo, hi):
    return np.clip((volts - lo) / np.maximum(hi - lo, 1e-9) * 2.0 - 1.0, -1.0, 1.0)


class ErrorIntegrator:
    """Port of cep-s obs_v7.ErrorIntegrator (v7, obs_scales.json "integral").

    Ip/Rmin/Rmax conditional integrals plus z_kappa; tau 100 ms, no leak, clip +-5,
    zeroed at episode reset. Inputs are the same-step policy blocks: e_hat = clipped
    err/scale, dref, box-normalized previous volts, coil I/limit.
    """

    TAU_MS, CLIP, DT_MS = 100.0, 5.0, 1.0
    PAUSE_DREF, PAUSE_ERR, PAUSE_VOLT, PAUSE_COIL = 0.5, 4.0, 0.98, 0.90

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self.z = np.zeros(3)
        self.gate = np.zeros(3)
        self.z_kappa = 0.0
        self.kappa_gate = 0.0

    def update(self, e_hat4, dref4, prev6, coil11):
        if not self.enabled:
            self.reset()
            return
        volt_ok = bool(np.all(np.abs(prev6) < self.PAUSE_VOLT))
        ip_coil_ok = abs(float(coil11[0])) < self.PAUSE_COIL
        shape_coil_ok = bool(np.all(np.abs(coil11[1:]) < self.PAUSE_COIL))
        for i in range(3):
            coil_ok = ip_coil_ok if i == 0 else shape_coil_ok
            self.gate[i] = 1.0 if (abs(dref4[i]) <= self.PAUSE_DREF and abs(e_hat4[i]) <= self.PAUSE_ERR
                                   and volt_ok and coil_ok) else 0.0
        self.z = np.clip(self.z + self.gate * (self.DT_MS / self.TAU_MS) * e_hat4[:3], -self.CLIP, self.CLIP)
        self.kappa_gate = 1.0 if (abs(dref4[3]) <= self.PAUSE_DREF and abs(e_hat4[3]) <= self.PAUSE_ERR
                                  and volt_ok and shape_coil_ok) else 0.0
        self.z_kappa = float(np.clip(self.z_kappa + self.kappa_gate * (self.DT_MS / self.TAU_MS) * e_hat4[3],
                                     -self.CLIP, self.CLIP))


class SPolicy:
    """28 -> 64 -> 64 -> 6 tanh MLP, policy mean only (deterministic)."""

    def __init__(self, path: Path = HERE / "s1_it1080_policy.npz"):
        z = np.load(path)
        self.W0, self.b0 = z["W0"].astype(np.float64), z["b0"].astype(np.float64)
        self.W1, self.b1 = z["W1"].astype(np.float64), z["b1"].astype(np.float64)
        self.W2, self.b2 = z["W2"].astype(np.float64), z["b2"].astype(np.float64)
        self.kappa_w = z["kappa_w"].astype(np.float64) if "kappa_w" in z.files else np.zeros(64)
        self.global_timestep = int(z["global_timestep"])

    def __call__(self, obs28: np.ndarray, z_kappa: float = 0.0) -> np.ndarray:
        # asymmetric_critic._features: the first layer adds _kappa_w * z_kappa (trailing obs column).
        h = np.tanh(self.W0 @ obs28 + self.b0 + float(z_kappa) * self.kappa_w)
        h = np.tanh(self.W1 @ h + self.b1)
        return self.W2 @ h + self.b2


class SAdapterController(BaseController):
    """S seed 1 policy as a FusionControl controller for hfm_control.

    config keys (besides the BaseController ones):
        hfm_action_min / hfm_action_max: 7-ch hfm_control rescale box.
        target_values: [Ip A, Rmin, Rmax, kappa] fallback target.
        psm_mode: "inverse" (pre-invert the PSM so the actual pair voltage is the
            S voltage) or "direct" (send the S voltage as UOUT, PSM error accepted).
        psm_config_path: PSM .mat used by the hfm predictor.
        vs_uout: VS UOUT command in volts (hfm_control rescale 7th channel).
    """

    def __init__(self, name: str = "S1_it1080", config: Optional[Dict[str, Any]] = None):
        cfg = dict(config or {})
        self.hfm_min = np.asarray(cfg["hfm_action_min"], dtype=float)
        self.hfm_max = np.asarray(cfg["hfm_action_max"], dtype=float)
        self.target_fallback = np.asarray(cfg["target_values"], dtype=float)
        self.psm_mode = str(cfg.get("psm_mode", "inverse"))
        self.vs_uout = float(cfg.get("vs_uout", 0.0))
        self.zero_policy = bool(cfg.get("zero_policy", False))
        vo = cfg.get("volt_offset")
        self.volt_offset = np.zeros(6) if vo is None else np.asarray(vo, dtype=float)
        bv = cfg.get("bias_v")
        self.bias_v = S_BIAS_V.copy() if bv is None else np.asarray(bv, dtype=float)
        fit = scipy.io.loadmat(cfg["psm_config_path"])["fit_params"]
        rows = list(PAIR_FIRST_SUPPLY)
        self.psm_slope = fit[rows, 0].astype(float)
        self.psm_icpt = fit[rows, 1].astype(float)
        self.net = SPolicy(Path(cfg.get("policy_npz") or HERE / "s1_it1080_policy.npz"))
        self.integrator = ErrorIntegrator(bool(cfg.get("integral_enabled", False)))
        tt = cfg.get("target_traj")
        self.target_traj = None if tt is None else np.asarray(tt, dtype=float)
        self._k = 0
        self.trace: list[dict] = []
        super().__init__(name, cfg)
        self._reset_state()

    def _reset_state(self):
        self.prev_volts = self.bias_v.copy()
        self.prev_target = None
        self.integrator.reset()
        self._k = 0
        self.trace = []

    def reset(self):
        super().reset()
        self._reset_state()

    @staticmethod
    def _last_info(info) -> dict:
        if not isinstance(info, dict):
            return {}
        items = info.get("info")
        if isinstance(items, list) and items:
            last = items[-1]
            return last if isinstance(last, dict) else {}
        return {}

    def _target(self, info) -> np.ndarray:
        last = self._last_info(info)
        tgt = last.get("target")
        if tgt is not None:
            arr = np.asarray(
                [tgt[k] for k in ("Ip", "Rmin", "Rmax", "kappa")] if isinstance(tgt, dict) else tgt,
                dtype=float).ravel()
            if arr.size >= 4 and np.all(np.isfinite(arr[:4])) and np.all(np.abs(arr[:4]) > 0):
                return arr[:4]
        return self.target_fallback.copy()

    def _coil_amps(self, info) -> np.ndarray:
        obs = self._last_info(info).get("observation") or {}
        ipf = np.asarray(obs.get("I_PF", np.zeros(12)), dtype=float).ravel()
        if ipf.size < 11:
            ipf = np.pad(ipf, (0, 11 - ipf.size))
        return ipf[:11]

    def build_obs(self, rel_err4, target_raw, coil_amps) -> np.ndarray:
        # hfm error_penalty: (meas - T) / T. S: e = T - meas, Ip in kA.
        err = -np.asarray(rel_err4, dtype=float)[:4] * target_raw
        err[0] /= 1000.0
        tgt_ka = target_raw.copy()
        tgt_ka[0] /= 1000.0
        if self.target_traj is not None:
            # dina_simulator._target_rate: central difference, per ms.
            n = len(self.target_traj)
            fwd = self.target_traj[min(self._k + 1, n - 1)].copy()
            bwd = self.target_traj[max(self._k - 1, 0)].copy()
            rate = (fwd - bwd) / 2.0
            rate[0] /= 1000.0
        elif self.prev_target is None:
            rate = np.zeros(4)
        else:
            rate = tgt_ka - self.prev_target  # per 1 ms step
        self.prev_target = tgt_ka
        e = np.clip(np.nan_to_num(err / S_ERR_SCALE), -S_OBS_CLIP, S_OBS_CLIP)
        d = np.clip(np.nan_to_num(S_DREF_TAU_MS * rate / S_ERR_SCALE), -S_OBS_CLIP, S_OBS_CLIP)
        prev = box_normalized(self.prev_volts, S_ACTION_MIN, S_ACTION_MAX)
        coil = np.clip(coil_amps / S_COIL_LIMIT_A, -S_COIL_CLIP, S_COIL_CLIP)
        # dina_simulator._compose_obs: the first observation after reset only resets the integrator.
        if self._k > 0:
            self.integrator.update(e, d, prev, coil)
        z = np.clip(self.integrator.z, -S_OBS_CLIP, S_OBS_CLIP)
        return np.concatenate([e, d, prev, coil, z])

    def policy(self, observation, target, info=None) -> np.ndarray:
        rel = np.asarray(observation, dtype=float).ravel()
        tgt = self._target(info)
        coils = self._coil_amps(info)
        obs28 = self.build_obs(rel, tgt, coils)
        z_kappa = self.integrator.z_kappa
        self._k += 1
        a = np.zeros(6) if self.zero_policy else np.clip(self.net(obs28, z_kappa), -1.0, 1.0)
        volts = np.clip(self.bias_v + a * 0.5 * (S_ACTION_MAX - S_ACTION_MIN) + self.volt_offset,
                        S_ACTION_MIN, S_ACTION_MAX)
        self.prev_volts = volts.copy()
        if self.psm_mode == "inverse":
            uout = (volts - self.psm_icpt) / self.psm_slope
        else:
            uout = volts.copy()
        uout7 = np.concatenate([uout, [self.vs_uout]])
        uout7 = np.clip(uout7, self.hfm_min, self.hfm_max)
        a_hfm = (uout7 - self.hfm_min) / (self.hfm_max - self.hfm_min) * 2.0 - 1.0
        self.trace.append({
            "obs28": obs28, "a": a, "volts_S": volts, "uout7": uout7,
            "expected_actual": uout7[:6] * self.psm_slope + self.psm_icpt,
            "coil_A": coils, "target": tgt, "rel_err": rel,
            "z_kappa": z_kappa, "int_gate": np.r_[self.integrator.gate, self.integrator.kappa_gate],
        })
        return a_hfm.astype(np.float32)
