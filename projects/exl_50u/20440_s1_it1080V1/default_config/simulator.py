# -*- coding: utf-8 -*-
"""FGE/HFM simulator 与 reward 配置。"""

import ml_collections


def build_reward_config(config: ml_collections.ConfigDict) -> ml_collections.ConfigDict:
    """策略闭环评测不需要奖励。"""
    reward_function = ml_collections.ConfigDict()
    reward_function.target_names = config.target_keys
    reward_function.reward_operators = []
    return reward_function


def build_simulator_config(config: ml_collections.ConfigDict) -> None:
    """FGE/HFM simulator 配置。"""
    simulator = config.simulator = ml_collections.ConfigDict()
    simulator.name = "HFM_Simulator"
    simulator.observation_names = config.observation_names
    simulator.raw_observation_dim = config.raw_observation_dim
    simulator.target_dim = config.target_dim
    simulator.state_dim = config.raw_observation_dim
    simulator.observation_dim = config.observation_dim
    simulator.action_dim = config.action_dim
    simulator.action_low = config.action_low
    simulator.action_high = config.action_high
    # action_low/high 是策略输出 7 路 [-1, 1] 的范围，而发给 HFM 的是 12 路 UREC（限幅已在 system.action_operators 中完成），
    # 所以不按它裁剪
    simulator.enforce_action_space = False
    simulator.max_steps = config.max_steps
    simulator.target = config.targets
    simulator.reward_function = build_reward_config(config)
