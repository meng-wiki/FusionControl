"""HFMSocketPredictor: PSM + FGE observation parsing on top of the socket client
(projects/exl_50u/envs/HFMmodel/hfm_predictor.py in hfm_control, without isoflux/Bm options).

step(UREC 12): PSM  out[i] = UREC[i] * slope[i] + intercept[i] + voltage_bias[i]  for i < 11,
VS (index 11) passes through; then STEP to the server and parse the JSON observation.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import scipy.io

from fc_lite.predictor.docker_socket_predictor import DockerSocketPredictor


class HFMSocketPredictor(DockerSocketPredictor):
    _VECTOR_LEN = dict(I_PF=12, Fx=4290, rx=66, zx=65, Bm=164, rX=6, zX=6, rB=32, zB=32, FX=6)
    _PF_CURRENT_NAMES = ("CS_EXP", *(f"PS{i}_EXP" for i in range(1, 11)), "VS_EXP")
    _LCFS_NUM_POINTS = 32

    def __init__(self, name: str = "HFMSocketPredictor", config: dict[str, Any] | None = None):
        config = config or {}
        self.use_psm: bool = config.get("use_psm", False)
        self.voltage_bias = config.get("voltage_bias", 0.0)
        self.psm_slopes: np.ndarray | None = None
        self.psm_intercepts: np.ndarray | None = None
        self._load_psm_params(config)
        super().__init__(name, config)

    def _get_init_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if "fge_init_config" in config:
            fge_config = config.get("fge_init_config", {})
        elif "FGE_init_dict" in config:
            fge_config = config.get("FGE_init_dict", {})
        else:
            fge_config = config
        if hasattr(fge_config, "to_dict"):
            fge_config = fge_config.to_dict()
        return dict(fge_config)

    def _load_psm_params(self, config: dict[str, Any]) -> None:
        """fit_params (12, 2) from psm_config_path: column 0 slope, column 1 intercept."""
        psm_config_path = config.get("psm_config_path") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "psm_config", "fitting_coefficients_v4.mat")
        fit_params = scipy.io.loadmat(psm_config_path)["fit_params"]
        self.psm_slopes = fit_params[:, 0].flatten()
        self.psm_intercepts = fit_params[:, 1].flatten()

    @staticmethod
    def _resample_curve(values: np.ndarray, num_points: int) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == num_points:
            return values
        if values.size == 0:
            return np.zeros((num_points,), dtype=np.float64)
        if values.size == 1:
            return np.full((num_points,), float(values[0]), dtype=np.float64)
        return np.interp(np.linspace(0.0, 1.0, num_points), np.linspace(0.0, 1.0, values.size), values)

    def _power_model(self, input_voltage: np.ndarray) -> np.ndarray:
        if not isinstance(input_voltage, np.ndarray):
            input_voltage = np.array(input_voltage, dtype=float)
        else:
            input_voltage = input_voltage.astype(float)
        bias = np.array(self.voltage_bias, dtype=float)
        if bias.ndim == 0:
            bias = np.full(len(self.psm_slopes), bias.item())
        elif len(bias) < len(self.psm_slopes):
            bias = np.pad(bias, (0, len(self.psm_slopes) - len(bias)), constant_values=0)
        else:
            bias = bias[: len(self.psm_slopes)]
        output_voltage = input_voltage.copy()
        for i in range(len(input_voltage) - 1):
            if i < len(self.psm_slopes):
                output_voltage[i] = input_voltage[i] * self.psm_slopes[i] + self.psm_intercepts[i] + bias[i]
        return output_voltage

    def _parse_observation(self, obs_dict: dict[str, Any]) -> dict[str, Any]:
        for key, size in self._VECTOR_LEN.items():
            obs_dict[key] = np.asarray(obs_dict.get(key, [0] * size), dtype=np.float64).reshape(size)
        for name, value in zip(self._PF_CURRENT_NAMES, obs_dict["I_PF"]):
            obs_dict[name] = float(value)
        obs_dict["FA"] = float(obs_dict.get("FA", 0.0)) / (2.0 * np.pi)
        obs_dict["FB"] = float(obs_dict.get("FB", 0.0)) / (2.0 * np.pi)
        obs_dict["failure"] = obs_dict.get("is_failure", False)
        obs_dict["lcfs_points"] = np.stack([self._resample_curve(obs_dict["rB"], self._LCFS_NUM_POINTS),
                                            self._resample_curve(obs_dict["zB"], self._LCFS_NUM_POINTS)], axis=-1)
        return obs_dict

    def step(self, action: np.ndarray) -> dict[str, Any]:
        self.ensure_connected()
        if self.use_psm:
            action = self._power_model(action)
        return self._parse_observation(self._protocol_step(action))

    def reset(self, signeo: float | None = None, bp: float | None = None, q0: float | None = None,
              ICS: float | None = None) -> dict[str, Any]:
        reset_params = {k: v for k, v in (("signeo", signeo), ("bp", bp), ("q0", q0), ("ICS", ICS)) if v is not None}
        obs_dict = super().reset(**reset_params) if reset_params else super().reset()
        obs_dict["failure"] = obs_dict.get("is_failure", False)
        return self._parse_observation(obs_dict)
