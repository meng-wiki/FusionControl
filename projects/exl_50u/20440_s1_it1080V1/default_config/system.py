# -*- coding: utf-8 -*-
"""FGE/HFM UnitSystem 配置。

本文件同时是算子插件（system.operator_plugins 指向本文件）：UnitSystem 初始化时由
fusion_control.operator.external_ops.register_operators_from_module 加载，按类名注册下面两个算子：

    SPolicyObservation  观测管线末尾，追加 dref(4) 与上一步指令电压 prev(6)
    SPolicyCommand      动作管线中，记下本步 6 路指令电压，供下一步 SPolicyObservation 使用

codeup 已有算子拿不到上一步的指令电压（history 里的 actions 是变化率限制和 PSM 逆映射之后的 UREC），
控制器管线的 context 里也没有步数，不能对目标表做中心差分，所以这两项只能在这里补上。
"""

import os

import ml_collections
import numpy as np

# SPolicyCommand 写、SPolicyObservation 读：最近一步的 6 路指令电压
_S_COMMAND = {}


class SPolicyObservation:
    """在观测末尾追加 dref = clip(dref_tau_ms * dT/dt / err_scale) 与 prev = box_normalized(上一步指令电压)。"""

    def __init__(self, target_trajectory, err_scale, dref_tau_ms, obs_clip, u_min, u_max, u_init):
        self.target_trajectory = np.asarray(target_trajectory, dtype=np.float64)
        self.err_scale = np.asarray(err_scale, dtype=np.float64)
        self.dref_tau_ms = float(dref_tau_ms)
        self.obs_clip = float(obs_clip)
        self.u_min = np.asarray(u_min, dtype=np.float64)[:6]
        self.u_max = np.asarray(u_max, dtype=np.float64)[:6]
        self.u_init = np.asarray(u_init, dtype=np.float64)[:6]
        self.reset()

    def reset(self):
        self.k = 0
        _S_COMMAND["volts"] = self.u_init.copy()

    def step(self, data, context=None):
        n = len(self.target_trajectory)
        rate = (self.target_trajectory[min(self.k + 1, n - 1)] - self.target_trajectory[max(self.k - 1, 0)]) / 2.0
        dref = np.clip(np.nan_to_num(self.dref_tau_ms * rate / self.err_scale), -self.obs_clip, self.obs_clip)
        prev = np.clip((_S_COMMAND["volts"] - self.u_min) / np.maximum(self.u_max - self.u_min, 1e-9) * 2.0 - 1.0,
                       -1.0, 1.0)
        self.k += 1
        return np.concatenate([np.asarray(data, dtype=np.float64).reshape(-1), dref, prev])


class SPolicyCommand:
    """记下本步 6 路指令电压（CS, PS1/2 ... PS9/10），数据原样返回。"""

    def step(self, data, context=None):
        _S_COMMAND["volts"] = np.asarray(data, dtype=np.float64).reshape(-1)[:6].copy()
        return data


def fge_observation_preprocess_operators(config: ml_collections.ConfigDict):
    """测量噪声（按 noise_std_groups）+ 观测延迟 obs_delay_steps 步，只作用于 Ip、Rmin、Rmax、kappa。

    默认不接入；要打开时在 build_system_config 中把 observation_operators 改为
    [*disturbance_operators, *policy_operators]（须排在 policy_operators 之前）。
    """
    return [
        {"name": "gaussian_noise", "params": {"mean": 0.0, "std": float(std), "channels": list(chs)}}
        for std, chs in config.noise_std_groups
    ] + [
        {"name": "delay", "params": {"delay_steps": config.obs_delay_steps, "channels": [0, 1, 2, 3]}},
    ]


def fge_policy_observation_operators(config: ml_collections.ConfigDict):
    """16 维观测 -> 26 维 ONNX 输入（布局见 controller.py）。"""
    ctrl = config.controller
    pol = ctrl.policy
    err_scale = list(pol["err_scale"])
    coil_limit = list(pol["coil_limit_A"])
    return [
        {"name": "error_penalty", "params": {"target": [0.0] * 4, "penalty_flag": False, "channels": [0, 1, 2, 3]}},
        *[{"name": "scale", "params": {"scale_factor": -1.0 / err_scale[i], "channels": [i]}} for i in range(4)],
        {"name": "clamp", "params": {"min_value": -pol["obs_clip"], "max_value": pol["obs_clip"],
                                     "channels": [0, 1, 2, 3]}},
        *[{"name": "scale", "params": {"scale_factor": 1.0 / coil_limit[i], "channels": [4 + i]}} for i in range(11)],
        {"name": "clamp", "params": {"min_value": -pol["coil_clip"], "max_value": pol["coil_clip"],
                                     "channels": list(range(4, 15))}},
        {
            "name": "SPolicyObservation",
            "params": {
                "target_trajectory": list(ctrl.target_trajectory),
                "err_scale": err_scale,
                "dref_tau_ms": pol["dref_tau_ms"],
                "obs_clip": pol["obs_clip"],
                "u_min": list(ctrl.u_min),
                "u_max": list(ctrl.u_max),
                "u_init": list(ctrl.u_init),
            },
        },
    ]


def fge_action_operators(config: ml_collections.ConfigDict):
    """7 路 [-1, 1] -> 指令电压 -> 12 路 -> PSM 逆映射成 UOUT -> 执行电压 UREC（每步最多变化 7.2°）。"""
    ctrl = config.controller
    u_init = np.asarray(ctrl.u_init, dtype=np.float64)
    half = (np.asarray(ctrl.u_max, dtype=np.float64) - np.asarray(ctrl.u_min, dtype=np.float64)) / 2.0
    return [
        {
            "name": "rescale",
            "params": {"min_value": (u_init - half).tolist(), "max_value": (u_init + half).tolist(),
                       "forward_mode": False},
        },
        {"name": "clamp", "params": {"min_value": list(ctrl.u_min), "max_value": list(ctrl.u_max)}},
        {"name": "SPolicyCommand"},
        {"name": "voltage_mapping", "params": {"mapping_indices": list(ctrl.u_map)}},
        {"name": "psm_inverse", "params": {"coeff_file": ctrl.psm_inverse_path}},
        {"name": "clamp", "params": {"min_value": list(ctrl.u_out_min), "max_value": list(ctrl.u_out_max)}},
        {
            "name": "uout_to_urec", # 将输出电压转换为执行电压
            "params": {
                "um_values": [      # 各线圈电源的满幅电压
                    1500.0,
                    231.0, 231.0,
                    173.0, 173.0, 173.0, 173.0,
                    348.0, 348.0, 348.0, 348.0,
                    80
                ],
                "rate_deg": 7.2,
                "previous_voltage_key": "actions",
            },
        },
    ]


def build_system_config(config: ml_collections.ConfigDict) -> None:
    """FGE/HFM 系统配置。"""
    system = config.system = ml_collections.ConfigDict()
    system.save_path = config.save_path
    system.plot_results = True
    system.save_results = True
    system.dt = config.dt
    system.max_steps = config.max_steps
    system.observation_names = config.observation_names
    system.action_names = config.action_names
    system.operator_plugins = [os.path.abspath(__file__)]

    policy_operators = fge_policy_observation_operators(config)
    disturbance_operators = fge_observation_preprocess_operators(config) if config.run_mode != "deploy" else []
    system.observation_operators = [
        *policy_operators,
    ]
    system.target_operators = []
    system.output_operators = []
    system.action_operators = fge_action_operators(config)
