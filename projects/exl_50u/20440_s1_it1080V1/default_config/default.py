# -*- coding: utf-8 -*-
"""EXL-50U S 策略（种子 1，第 1080 轮）+ HFM：配置入口。

控制器为 codeup 的 RayController（controller_backend = "ray"），读 assets 中导出的 ONNX 策略均值网络。
20440 炮，FGE 从 assets/20440.yml 的 LX_addr（ini_20440_400_v4.mat，与示例相同）起步；
目标与 codeup feature/sgy 的 hfm_control/default_config/default.py 相同：常值目标，
取 yml 的 Ip、Rmin、Rmax、kappa（400 ms 平衡值），控制 400–500 ms 共 100 步。
"""

import os
import sys

import ml_collections
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from controller import build_controller_config
from predictor import build_predictor_config
from simulator import build_simulator_config
from system import build_system_config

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

    config.initial_values = {
        "Ip": float(config.fge_config.get("Ip", 500e3)),
        "Rmin": float(config.fge_config.get("Rmin", 0.332)),
        "Rmax": float(config.fge_config.get("Rmax", 1.278)),
        "kappa": float(config.fge_config.get("kappa", 1.927)),
    }
    # simulator 按 target_keys 顺序展平 HFM 观测 dict（布局见 controller.py）
    config.target_keys = ["Ip", "Rmin", "Rmax", "kappa", "I_PF"]
    config.target_values = {
        key: float(config.fge_config.get(key, config.initial_values[key]))
        for key in config.target_keys[:4]
    }
    config.max_steps = 100
    config.dt = 0.001
    config.default_values = [config.target_values[key] for key in config.target_keys[:4]]
    # I_PF 的目标为框架要求的占位值，不使用
    config.targets = {
        "mode": "constant",
        "keys": config.target_keys,
        "values": {**config.target_values, "I_PF": [0.0] * 12},
    }
    config.target_trajectory = [list(config.default_values)] * (config.max_steps + 5)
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
