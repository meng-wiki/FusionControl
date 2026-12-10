# -*- coding: utf-8 -*-
"""FGE/HFM simulator config (hfm_control/default_config/simulator.py without the reward function)."""
import ml_collections


def build_simulator_config(config: ml_collections.ConfigDict) -> None:
    simulator = config.simulator = ml_collections.ConfigDict()
    simulator.name = "HFM_Simulator"
    simulator.observation_names = config.target_keys
    simulator.raw_observation_dim = config.raw_observation_dim
    simulator.target_dim = config.target_dim
    simulator.state_dim = config.raw_observation_dim
    simulator.observation_dim = config.observation_dim
    simulator.action_dim = config.action_dim
    simulator.action_low = [-1.0] * config.action_dim
    simulator.action_high = [1.0] * config.action_dim
    simulator.max_steps = config.max_steps
    simulator.dt = config.dt
    simulator.target = config.targets
