# -*- coding: utf-8 -*-
"""FGE/HFM UnitSystem 配置。

本文件同时是算子插件（system.operator_plugins 指向本文件）：UnitSystem 初始化时由
fusion_control.operator.external_ops.register_operators_from_module 加载，按类名注册下面两个算子：

    SPolicyObservation  观测管线末尾，追加 dref(4) 与上一步指令电压 prev(6)
    SPolicyCommand      动作管线中，由 rescale 输出的 UOUT 换算回本步 6 路指令电压，供下一步 SPolicyObservation 使用

codeup 已有算子拿不到上一步的指令电压（history 里的 actions 是 PSM 逆映射和变化率限制之后的 UREC），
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
    """记下本步 6 路指令电压 clip(psm_slope * U + psm_offset, u_min, u_max)（CS, PS1/2 ... PS9/10），数据原样返回。"""

    def __init__(self, psm_slope, psm_offset, u_min, u_max):
        self.psm_slope = np.asarray(psm_slope, dtype=np.float64)
        self.psm_offset = np.asarray(psm_offset, dtype=np.float64)
        self.u_min = np.asarray(u_min, dtype=np.float64)[:6]
        self.u_max = np.asarray(u_max, dtype=np.float64)[:6]

    def step(self, data, context=None):
        uout = np.asarray(data, dtype=np.float64).reshape(-1)[:6]
        _S_COMMAND["volts"] = np.clip(self.psm_slope * uout + self.psm_offset, self.u_min, self.u_max)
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
    """7 路 [-1, 1] -> UOUT（PSM 逆映射已并进 rescale）-> 12 路 -> 执行电压 UREC（每步最多变化 7.2°）。

    指令电压 v = u_init ± half 经逆映射 U = (v - c) / s 后仍是仿射的，所以 rescale 的 min/max 直接取
    ((u_init ∓ half) - c) / s，VS 取 0。原链先把 v 裁到 [u_min, u_max] 再把 U 裁到同一 box；
    s > 0 时两次裁剪等于把 U 裁到两个区间的交集，CS 上限因此为 (100 - 113) / 0.958。
    """
    ctrl = config.controller
    u_min = np.asarray(ctrl.u_min, dtype=np.float64)
    u_max = np.asarray(ctrl.u_max, dtype=np.float64)
    u_init = np.asarray(ctrl.u_init, dtype=np.float64)
    half = (u_max - u_min) / 2.0
    s = np.asarray(ctrl.psm_slope, dtype=np.float64)
    c = np.asarray(ctrl.psm_offset, dtype=np.float64)
    u_low = ((u_init[:6] - half[:6]) - c) / s
    u_high = ((u_init[:6] + half[:6]) - c) / s
    box_min = np.maximum(u_min[:6], (u_min[:6] - c) / s)
    box_max = np.minimum(u_max[:6], (u_max[:6] - c) / s)
    return [
        {
            "name": "rescale",
            "params": {"min_value": [*u_low.tolist(), 0.0], "max_value": [*u_high.tolist(), 0.0],
                       "forward_mode": False},
        },
        {
            "name": "SPolicyCommand",
            "params": {"psm_slope": s.tolist(), "psm_offset": c.tolist(),
                       "u_min": u_min.tolist(), "u_max": u_max.tolist()},
        },
        {"name": "clamp", "params": {"min_value": [*box_min.tolist(), float(u_min[6])],
                                     "max_value": [*box_max.tolist(), float(u_max[6])]}},
        {"name": "voltage_mapping", "params": {"mapping_indices": list(ctrl.u_map)}},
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
