# -*- coding: utf-8 -*-
"""Train a Ray PPO controller against the DINA plant."""
try:
    from default_ray import get_config
    from profiles import assign_run_dir, write_run_meta
    from train import run_training
except ImportError:
    from .default_ray import get_config
    from .profiles import assign_run_dir, write_run_meta
    from .train import run_training


def run_system():
    config = get_config()
    seed = int(config.trainer.debugging.seed)
    run_dir = assign_run_dir(config, seed, "ray")
    write_run_meta(config, run_dir, seed, "ray")
    run_training(config)


if __name__ == "__main__":
    run_system()
