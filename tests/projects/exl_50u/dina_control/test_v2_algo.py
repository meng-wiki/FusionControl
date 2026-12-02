#!/usr/bin/env python3
import os
import unittest

import numpy as np

from projects.exl_50u.dina_control.default_ray import volt_to_normalized
from projects.exl_50u.dina_control.plot_diagnostics import _ROLLOUTS
from projects.exl_50u.dina_control.profiles import git_revision
from projects.exl_50u.dina_control.references import TEST_SHOT, TargetParams, apply_ramp_limits
from projects.exl_50u.dina_control.train_callback import commit_group_metrics


class _Episode:
    def __init__(self):
        self.user_data = {
            "rel_abs_n": 2,
            "rel_abs_sum": [0.2, 0.1, 0.1, 0.1],
            "target_mode": "anchored_random",
            "ip_scale": 0.8,
            "reward_clean_n": 2,
            "reward_clean_sum": 0.8,
            "cs_v_n": 1,
            "cs_v_sum": -200.0,
            "ip_end_kA": 400.0,
            "disrupted": 0.0,
            "ipf_absmax": [1.0] * 11,
        }
        self.custom_metrics = {}


class TestV2Algo(unittest.TestCase):
    def test_cs_bias_matches_minus_300_v(self):
        # Symmetric CS box [-1499, 1499]: -300 V is action -0.2001.
        self.assertAlmostEqual(volt_to_normalized(-300.0), -0.2001, delta=1e-3)

    def test_ip_ramp_floor(self):
        params = TargetParams(
            mode="anchored_random", t0_ms=702.0, anchor=(350.0, 0.3, 1.2, 1.6),
            ip_flat_kA=500.0, shape_flat=(0.31, 1.25, 1.9),
            ip_ramp_ms=60.0, shape_ramp_ms=30.0,
        )
        apply_ramp_limits(params, {"ip_rate_max_kA_per_ms": 1.2, "shape_ramp_frac": 0.6})
        self.assertGreaterEqual(params.ip_ramp_ms, 1.5 * 150.0 / 1.2 - 1e-6)
        self.assertGreaterEqual(params.shape_ramp_ms, 0.6 * params.ip_ramp_ms - 1e-6)

    def test_terminal_reward_is_linear_in_level(self):
        os.environ["DINA_PLANT_MODE"] = "surrogate"
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
        from projects.exl_50u.dina_control.engine_factory import make_engine

        engine = make_engine(
            {"predictor": {"shot": 14795}, "trainer": {"debugging": {"seed": 0}}},
            port=None, shot=14795,
        )
        sim = DinaSimulator(name="term", config={
            "engine": engine,
            "obs_version": "v1",
            "observation_dim": 8,
            "terminal_schedule": [-200.0, -1000.0],
            "curriculum_level": 0.25,
            "is_evaluation": False,
            "max_steps": 5,
            "shot": 14795,
            "reward_scale": 0.01,
        })
        self.assertAlmostEqual(sim.reward_fn.terminal_reward, -400.0)
        sim.set_curriculum_level(1.0)
        self.assertAlmostEqual(sim.reward_fn.terminal_reward, -1000.0)
        sim.is_evaluation = True
        sim.set_curriculum_level(0.0)
        self.assertAlmostEqual(sim.reward_fn.terminal_reward, -1000.0)

    def test_group_metrics_and_git_and_sealed_rollouts(self):
        episode = _Episode()
        commit_group_metrics(episode)
        self.assertAlmostEqual(episode.custom_metrics["err_ip_anchored_random"], 0.1)
        self.assertIn("err_ip_s08", episode.custom_metrics)
        self.assertAlmostEqual(episode.custom_metrics["per_step_clean"], 40.0)
        revision = git_revision()
        self.assertIn("dirty", revision)
        self.assertIsInstance(revision["dirty"], bool)
        shots = [shot for shot, _steps in _ROLLOUTS]
        self.assertNotIn(TEST_SHOT, shots)
        self.assertTrue(np.isfinite(episode.custom_metrics["cs_v_mean"]))


if __name__ == "__main__":
    unittest.main()
