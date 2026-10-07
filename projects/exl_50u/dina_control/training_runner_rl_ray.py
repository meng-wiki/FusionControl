# -*- coding: utf-8 -*-
"""Train a Ray PPO controller against the DINA plant."""
from fusion_control.system.base_system import UnitSystem
from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor

try:
    from default_ray import get_config
    from dina_simulator import DinaSimulator
except ImportError:
    from .default_ray import get_config
    from .dina_simulator import DinaSimulator


def run_system():
    config = get_config()
    dina_model = DinaWarmStartPredictor(config=config.predictor)
    config.simulator.engine = dina_model
    simulator = DinaSimulator(name="DINA", config=config.simulator)
    system = UnitSystem(
        name="EXL_50U_DINA_RL",
        simulator=simulator,
        config=config.system,
    )
    artifact = system.train_controller(config.trainer)
    try:
        from plot_diagnostics import write_diagnostics
    except ImportError:
        from .plot_diagnostics import write_diagnostics
    write_diagnostics(
        artifact,
        host=str(config.predictor.host),
        port=int(config.predictor.port),
    )


if __name__ == "__main__":
    run_system()
