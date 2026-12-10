# -*- coding: utf-8 -*-
"""S 策略控制器配置：codeup RayController + assets/s1_it1080_policy.onnx（S 种子 1 第 1080 轮的策略均值网络）。

常数照搬 S 训练代码 cep-s 75e2f44（obs_scales、coil_limits、start_bias）。

观测布局（simulator 按 config.target_keys 顺序展平 HFM 输出，共 16 维）::

    0..3     Ip, Rmin, Rmax, kappa
    4..15    I_PF(12)         线圈电流 CS, PF1..PF10, VS

经 system.observation_operators 后成为 ONNX 的 26 维输入::

    0..3     e     = clip((T - meas) / err_scale, ±obs_clip)，meas 默认不加噪声、无延迟（见 system.py），Ip 以 A 计
    4..15    coil  = clip(I_PF / coil_limit_A, ±coil_clip)；VS（15）不缩放，ONNX 中权重为 0
    16..19   dref  = clip(dref_tau_ms * dT/dt / err_scale, ±obs_clip)，dT/dt 为目标表中心差分（每 ms）
    20..25   prev  = 上一步 6 路指令电压按 [u_min, u_max] 归一化到 [-1, 1]（首步为 u_init）

ONNX 输出 7 路 a ∈ [-1, 1]（VS 恒为 0），system.action_operators 换成指令电压 u_init + a * (u_max - u_min) / 2，
PSM 逆映射成 UOUT，按 u_map 展开为 12 路，再换算为执行电压 UREC。
"""

import ml_collections


def build_controller_config(config: ml_collections.ConfigDict) -> None:
    controller = config.controller = ml_collections.ConfigDict()
    controller.model_path = config.model_path
    controller.observation_dim = config.observation_dim
    controller.action_dim = config.action_dim
    controller.action_low = -1.0
    controller.action_high = 1.0
    controller.time_step = config.dt
    controller.deterministic = True

    controller.psm_config_path = config.psm_config_path
    controller.psm_inverse_path = config.psm_inverse_path

    # 12 路线圈 -> 7 路输入编号，同号的线圈共用一路电压。
    # 7 路输入：CS, PS1/2, PS3/4, PS5/6, PS7/8, PS9/10, VS；以下 u_min / u_max / u_init 均按这 7 路排列。
    # 前 6 路的 u_min / u_max 即 S 训练的动作范围（S_ACTION_MIN / MAX）。
    controller.u_map = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]
    controller.u_min = [-1499, -230, -172, -172, -348, -348, -270]
    controller.u_max = [100, 230, 172, 172, 348, 348, 270]
    # 首步指令电压 = S 训练的固定起步偏置（14488 炮 700 ms），也是动作的中心
    controller.u_init = [-35.83476, 16.674495, 0.0, 4.736041, -178.1175, -221.9924, 0.0]
    # 指令不生效的输入：VS 由 HFM 内部 Z 向 PID 接管，S 策略不输出 VS，UOUT 置 0（psm_inverse 的 force_zero）
    controller.u_inactive = [6]
    # 12 路 UOUT 限幅（按 u_map 展开的 u_min / u_max）
    controller.u_out_min = [controller.u_min[i] for i in controller.u_map]
    controller.u_out_max = [controller.u_max[i] for i in controller.u_map]

    # 每步目标表 [Ip(A), Rmin, Rmax, kappa]，用于 dref 的中心差分
    controller.target_trajectory = config.target_trajectory

    # S 策略观测归一化
    controller.policy = {
        "err_scale": [25.0e3, 0.020, 0.050, 0.1],  # Ip A, Rmin m, Rmax m, kappa
        "dref_tau_ms": 50.0,
        "obs_clip": 5.0,
        "coil_limit_A": [30e3, 14e3, 14e3] + [12e3] * 8,  # CS, PF1..PF10
        "coil_clip": 1.2,
    }
