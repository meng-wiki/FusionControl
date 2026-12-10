# -*- coding: utf-8 -*-
"""Controller config for the S1 it1080 policy (keys of hfm_control/default_config/controller.py plus
the S adapter keys read by s1_controller.S1Controller)."""
import ml_collections


def build_controller_config(config: ml_collections.ConfigDict) -> None:
    controller = config.controller = ml_collections.ConfigDict()
    controller.model_path = config.model_path
    controller.observation_dim = config.observation_dim
    controller.action_dim = config.action_dim
    controller.action_low = -1.0
    controller.action_high = 1.0
    controller.deterministic = True
    controller.observation_names = config.target_keys
    controller.action_names = None
    controller.target_names = None
    controller.observation_operators = config.system.observation_operators
    controller.target_operators = config.system.target_operators
    controller.output_operators = config.system.output_operators
    controller.action_operators = config.system.action_operators
    controller.action_min = config.action_min
    controller.action_max = config.action_max
    controller.psm_config_path = config.psm_config_path
    controller.target_trajectory = config.target_trajectory
    controller.vs_uout = 0.0
