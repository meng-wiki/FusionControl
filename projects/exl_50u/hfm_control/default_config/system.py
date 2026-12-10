# -*- coding: utf-8 -*-
"""FGE/HFM UnitSystem operator config (same names and values as hfm_control/default_config/system.py)."""
import ml_collections


def fge_observation_preprocess_operators():
    """Observation noise on Ip [A], Rmin [m], Rmax [m], kappa, then 3-step (3 ms) delay."""
    return [
        {"name": "gaussian_noise", "params": {"mean": 0.0, "std": 6000.0, "channels": [0]}},
        {"name": "gaussian_noise", "params": {"mean": 0.0, "std": 0.01, "channels": [1]}},
        {"name": "gaussian_noise", "params": {"mean": 0.0, "std": 0.03, "channels": [2]}},
        {"name": "gaussian_noise", "params": {"mean": 0.0, "std": 0.03, "channels": [3]}},
        {"name": "delay", "params": {"delay_steps": 3, "channels": [0, 1, 2, 3]}},
    ]


def fge_error_penalty_operators(config: ml_collections.ConfigDict):
    """(meas - target) / target; the per-step target comes from the operator context."""
    return [
        {
            "name": "error_penalty",
            "params": {"target": config.default_values, "penalty_flag": True, "channels": [0, 1, 2, 3]},
        },
    ]


def build_system_config(config: ml_collections.ConfigDict) -> None:
    system = config.system = ml_collections.ConfigDict()
    system.save_path = config.save_path
    system.dt = config.dt
    system.max_steps = config.max_steps
    system.observation_names = config.target_keys
    system.action_names = config.action_names
    scale_operators = fge_error_penalty_operators(config)
    disturbance_operators = fge_observation_preprocess_operators() if config.run_mode != "deploy" else []
    system.observation_operators = [
        *disturbance_operators,
        *scale_operators,
    ]
    system.target_operators = scale_operators
    system.output_operators = [
        {"name": "merge_target", "params": {"mode": config.output_mode}},
    ]
    system.action_operators = [
        {
            "name": "rescale",
            "params": {
                "min_value": config.action_min,
                "max_value": config.action_max,
                "forward_mode": False,
            },
        },
        {"name": "voltage_mapping"},
        {
            "name": "uout_to_urec",
            "params": {
                "um_values": [
                    1500.0,
                    231.0, 231.0,
                    173.0, 173.0, 173.0, 173.0,
                    348.0, 348.0, 348.0, 348.0,
                    80,
                ],
                "rate_deg": 7.2,
                "previous_voltage_key": "actions",
            },
        },
    ]
