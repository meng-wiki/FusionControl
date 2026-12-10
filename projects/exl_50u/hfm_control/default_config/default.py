# -*- coding: utf-8 -*-
"""FGE/HFM config entry for the S1 it1080 package (hfm_control/default_config/default.py without RL/torch).

Parameter names and values follow hfm_control feature/sgy. Differences:
  hfm_shot "20440_150" (assets/20440_150.yml, 150 ms start), docker_mode False (container started by hand),
  docker_port 2241, max_steps 500, model_path best/s1_it1080_policy_obs25.npz, targets = 20440 ramp trajectory.
"""
import os
import sys

import ml_collections
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from controller import build_controller_config  # noqa: E402
from predictor import build_predictor_config  # noqa: E402
from simulator import build_simulator_config  # noqa: E402
from system import build_system_config  # noqa: E402

# 20440 waypoints: FGE output at the 150 ms start (ini_20440_150_v4.1) and assets/20440.yml (400 ms);
# linear in between, flat after. Ip in A.
W20440_150 = [336.05e3, 0.270, 1.115, 1.574]
W20440_400 = [500e3, 0.332, 1.278, 1.927]


def w20440_trajectory(n: int, t0_ms: float = 150.0):
    """(n, 4) [Ip, Rmin, Rmax, kappa], one row per 1 ms step starting at t0_ms."""
    import numpy as np
    t = t0_ms + np.arange(n)
    w = np.clip((t - 150.0) / 250.0, 0.0, 1.0)[:, None]
    return np.asarray(W20440_150) + w * (np.asarray(W20440_400) - np.asarray(W20440_150))


def get_config(docker_port: int = 2241, max_steps: int = 500, run_mode: str = "train",
               target: str = "w20440") -> ml_collections.ConfigDict:
    config = ml_collections.ConfigDict()
    config.path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config.name = "HFM_S1_it1080"
    config.predictor_name = "HFM"
    config.output_mode = "default"
    config.run_mode = run_mode            # "train": noise + delay operators on; "deploy": off
    config.docker_mode = False
    config.docker_image = "hfm-matlab-server:latest"
    config.docker_port = docker_port
    config.hfm_shot = "20440_150"
    config.fge_config_path = os.path.join(config.path, "assets", f"{config.hfm_shot}.yml")
    with open(config.fge_config_path, "r", encoding="utf-8") as file:
        config.fge_config = yaml.load(file, Loader=yaml.FullLoader)
    config.initial_values = {
        "Ip": float(config.fge_config.get("Ip", 500e3)),
        "Rmin": float(config.fge_config.get("Rmin", 0.332)),
        "Rmax": float(config.fge_config.get("Rmax", 1.278)),
        "kappa": float(config.fge_config.get("kappa", 1.927)),
    }
    config.target_keys = ["Ip", "Rmin", "Rmax", "kappa"]
    config.target_values = {
        key: float(config.fge_config.get(key, config.initial_values[key])) for key in config.target_keys
    }
    config.max_steps = max_steps
    config.dt = 0.001
    if target == "w20440":
        traj = w20440_trajectory(max_steps + 5)
        config.target_trajectory = traj.tolist()
        config.targets = {
            "mode": "trajectory",
            "keys": config.target_keys,
            "values": {k: [(i * config.dt, [float(traj[i, j])]) for i in range(len(traj))]
                       for j, k in enumerate(config.target_keys)},
        }
    else:  # "constant": hfm_control default, yml values
        config.target_trajectory = None
        config.targets = {"mode": "constant", "keys": config.target_keys, "values": config.target_values}
    config.psm_config_path = os.path.join(config.path, "../envs/HFMmodel/psm_config/fitting_coefficients_v4.mat")
    config.model_path = os.path.join(config.path, "best", "s1_it1080_policy_obs25.npz")
    config.save_path = os.path.join(config.path, "results", config.name)
    config.action_names = [
        "CS_UOUT", "PS1_UOUT", "PS2_UOUT", "PS3_UOUT",
        "PS4_UOUT", "PS5_UOUT", "PS6_UOUT", "PS7_UOUT",
        "PS8_UOUT", "PS9_UOUT", "PS10_UOUT", "VS_UOUT",
    ]
    config.action_max = [100, 230, 172, 172, 348, 348, 270]
    config.action_min = [-1499, -230, -172, -172, -348, -348, -270]
    config.raw_observation_dim = len(config.target_keys)
    config.observation_names = config.target_keys
    config.observation_keys = config.target_keys
    config.target_dim = config.raw_observation_dim
    config.default_values = [config.target_values[key] for key in config.target_keys]
    config.action_dim = len(config.action_max)
    config.observation_dim = (config.raw_observation_dim + config.target_dim
                              if config.output_mode == "concat" else config.raw_observation_dim)
    build_system_config(config)
    build_controller_config(config)
    build_simulator_config(config)
    build_predictor_config(config)
    return config
