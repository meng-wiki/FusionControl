# -*- coding: utf-8 -*-
"""EXL-50U S 策略（种子 1，第 1080 轮）+ HFM：配置入口。

控制器为 codeup 的 RayController（controller_backend = "ray"），读 assets 中导出的 ONNX 策略均值网络。
20440 炮，FGE 从 assets/20440.yml 的 LX_addr（ini_20440_400_v4.mat，与示例相同）起步；
目标为 150→400 ms 的 20440 轨迹（未随起点调整）。
"""

import os
import sys

import ml_collections
import numpy as np
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from controller import build_controller_config
from predictor import build_predictor_config
from simulator import build_simulator_config
from system import build_system_config

# 20440 目标 [Ip(A), Rmin, Rmax, kappa]：150 ms 为 FGE 起步（ini_20440_150_v4.1）的输出，
# 400 ms 为 20440 平衡（codeup hfm_control/assets/20440.yml）；中间线性，400 ms 之后不变。
W20440_150 = [336.05e3, 0.270, 1.115, 1.574]
W20440_400 = [500e3, 0.332, 1.278, 1.927]


def w20440_trajectory(n: int, t0_ms: float = 150.0) -> np.ndarray:
    """(n, 4) 目标表，从 t0_ms 起每 1 ms 一行。"""
    t = t0_ms + np.arange(n)
    w = np.clip((t - 150.0) / 250.0, 0.0, 1.0)[:, None]
    return np.asarray(W20440_150) + w * (np.asarray(W20440_400) - np.asarray(W20440_150))


def get_config(docker_mode = False) -> ml_collections.ConfigDict:

    config = ml_collections.ConfigDict()
    config.path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config.name = "S1_it1080_HFM"
    config.output_mode = "default"
    config.predictor_name = "HFM"
    config.controller_backend = "ray"
    config.run_mode = "train"
    config.docker_mode = docker_mode
    config.docker_image='hfm-matlab-server:latest'
    config.hfm_shot = 20440
    config.fge_config_file = os.path.join(config.path, "assets", f"{config.hfm_shot}.yml")
    with open(config.fge_config_file, "r", encoding="utf-8") as f:
        config.fge_config = yaml.safe_load(f)
    config.psm_config_path = os.path.join(config.path, "assets", "fitting_coefficients_v4.mat")
    config.model_path = os.path.join(config.path, "assets", "s1_it1080_policy.onnx")
    config.psm_inverse_path = os.path.join(config.path, "assets", "psm_inverse_v4_pair.npz")
    config.docker_port = 2241

    config.max_steps = 500
    config.dt = 0.001

    # simulator 按 target_keys 顺序展平 HFM 观测 dict（布局见 controller.py）
    config.target_keys = ["Ip", "Rmin", "Rmax", "kappa", "I_PF"]
    config.target_trajectory = w20440_trajectory(config.max_steps + 5).tolist()
    # I_PF 的目标为框架要求的占位值，不使用
    config.targets = {
        "mode": "trajectory",
        "keys": config.target_keys,
        "values": {
            **{k: [(i * config.dt, [row[j]]) for i, row in enumerate(config.target_trajectory)]
               for j, k in enumerate(config.target_keys[:4])},
            "I_PF": [(0.0, [0.0] * 12), ((len(config.target_trajectory) - 1) * config.dt, [0.0] * 12)],
        },
    }
    config.save_path = os.path.join(config.path, "results", config.name)
    config.action_names = [
        "CS_UOUT", "PS1_UOUT", "PS2_UOUT", "PS3_UOUT", "PS4_UOUT", "PS5_UOUT",
        "PS6_UOUT", "PS7_UOUT", "PS8_UOUT", "PS9_UOUT", "PS10_UOUT", "VS_UOUT",
    ]
    config.observation_names = config.target_keys
    config.raw_observation_dim = 16
    config.target_dim = 16
    config.observation_dim = 16
    # 策略输出 7 路 [-1, 1]（CS, PS1/2, PS3/4, PS5/6, PS7/8, PS9/10, VS），由 system.action_operators 换成 12 路电压
    config.action_dim = 7
    config.action_high = [1.0] * 7
    config.action_low = [-1.0] * 7

    # 测量噪声标准差 (std, channels)，与 codeup hfm_control 相同；只加在 Ip、Rmin、Rmax、kappa 上。
    # 与示例相同，噪声 / 延迟算子在 system.py 中生成但默认不接入观测（无噪声、无延迟）
    config.noise_std_groups = [
        (6000.0, [0]),
        (0.01, [1]),
        (0.03, [2]),
        (0.03, [3]),
    ]
    config.obs_delay_steps = 3

    build_controller_config(config)
    build_system_config(config)  # 观测与动作算子的参数取自 controller 配置，所以排在 controller 之后
    build_simulator_config(config)
    build_predictor_config(config)
    return config


if __name__ == "__main__":
    cfg = get_config()
    print(f"{cfg.name}: backend={cfg.controller_backend}, model={os.path.basename(cfg.controller.model_path)}, "
          f"HFM=127.0.0.1:{cfg.predictor.port}, LX={cfg.fge_config['LX_addr']}")
