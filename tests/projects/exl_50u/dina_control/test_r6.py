#!/usr/bin/env python3
"""r6 decisions: 20-d observation, pair currents, coil limits, reward table."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.obs_v3 import (
    BLOCKS_V3, OBS_V3_DIM, current_limit_factor, pair_coil_obs,
)
from projects.exl_50u.dina_control.rewards import REWARD_WEIGHTS, SOFTPLUS, compute_tracking_reward
from projects.exl_50u.dina_control.train_callback import early_fraction_from_result

_sibling = Path(__file__).with_name("test_error_obs_retrain.py")
_spec = importlib.util.spec_from_file_location("test_error_obs_retrain_for_r6", _sibling)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ShiftPlant = _mod.ShiftPlant
_cfg = _mod._cfg


def _meas(values):
    return {"Ip": values[0], "Rmin": values[1], "Rmax": values[2], "kappa": values[3]}


class TestR6Observation(unittest.TestCase):
    def test_policy_block_order_is_20(self):
        self.assertEqual(OBS_V3_DIM, 20)
        self.assertEqual(BLOCKS_V3, ("e", "dref", "prev_action", "coil"))

    def test_pair_keeps_sign_of_larger_absolute_current(self):
        coils = np.zeros(11)
        coils[0] = -25000.0
        coils[1] = 1000.0
        coils[2] = -9000.0
        coils[7] = 6000.0
        coils[8] = -15000.0
        got = pair_coil_obs(coils)
        np.testing.assert_allclose(got[0], -25000.0 / 30000.0)
        np.testing.assert_allclose(got[1], -9000.0 / 14000.0)
        np.testing.assert_allclose(got[4], -1.2)
        quiet = pair_coil_obs(np.zeros(11))
        np.testing.assert_allclose(quiet, 0.0)
        missing = pair_coil_obs(np.full(11, np.nan))
        np.testing.assert_allclose(missing, 0.0)
        factor, over = current_limit_factor(np.full(11, np.nan))
        self.assertEqual(factor, 1.0)
        self.assertFalse(over)

    def test_limit_factor_is_linear_between_90_and_100(self):
        under = np.zeros(11)
        under[0] = 0.9 * 30000.0
        factor, over = current_limit_factor(under)
        self.assertEqual(factor, 1.0)
        self.assertFalse(over)
        mid = np.zeros(11)
        mid[3] = 0.95 * 12000.0
        factor, over = current_limit_factor(mid)
        self.assertAlmostEqual(factor, 0.5)
        self.assertFalse(over)
        exact = np.zeros(11)
        exact[1] = -14000.0
        factor, over = current_limit_factor(exact)
        self.assertEqual(factor, 0.0)
        self.assertFalse(over)
        over_coils = np.zeros(11)
        over_coils[5] = 12000.0 + 1.0
        factor, over = current_limit_factor(over_coils)
        self.assertEqual(factor, 0.0)
        self.assertTrue(over)


class TestR6Overlimit(unittest.TestCase):
    def test_overlimit_ends_with_disruption_penalty_and_early_replay(self):
        plant = ShiftPlant(ipf_scale=50.0)
        sim = DinaSimulator("ol", _cfg(
            plant, shot=None, fixed_shot=None, is_evaluation=False,
            early_replay={"enabled": True, "prob": 1.0, "max_tries": 2, "max_size": 4},
            terminal_schedule=[-200.0, -1000.0], curriculum_level=0.0,
        ))
        sim.reset()
        self.assertIsNotNone(sim._episode_cond)
        _obs, reward, terminated, truncated, info = sim.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["current_overlimit"])
        self.assertFalse(info["failure"])
        self.assertAlmostEqual(reward, -200.0)
        self.assertEqual(len(sim._replay_buf), 1)
        frac = early_fraction_from_result({
            "env_runners": {"hist_stats": {"episode_lengths": [1, 200]}},
        })
        self.assertAlmostEqual(frac, 0.5)

    def test_eval_overlimit_keeps_the_full_penalty(self):
        plant = ShiftPlant(ipf_scale=50.0)
        sim = DinaSimulator("ol-eval", _cfg(
            plant, is_evaluation=True, terminal_schedule=[-200.0, -1000.0],
            curriculum_level=0.0,
        ))
        sim.reset()
        _obs, reward, terminated, _trunc, info = sim.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertTrue(info["current_overlimit"])
        self.assertAlmostEqual(reward, -1000.0)


class TestR6RewardTable(unittest.TestCase):
    def test_weights_and_kappa_bad(self):
        self.assertEqual(REWARD_WEIGHTS, (1.5, 1.0, 1.0, 1.0))
        self.assertEqual(SOFTPLUS[3]["bad"], 0.1)

    def test_single_channel_scores(self):
        perfect = [500.0, 0.31, 1.25, 1.9]
        cases = (
            (94.0, [500.0, 0.31, 1.25, 1.9 * 1.02], perfect),
            (80.8, [400.0, 0.30, 1.20, 1.78], [400.0, 0.30, 1.20, 1.70]),
            (60.2, [400.0, 0.30, 1.20, 1.90], [400.0, 0.30, 1.20, 1.70]),
            (88.6, [500.0 * 1.02, 0.31, 1.25, 1.9], perfect),
            (77.8, [500.0 * 1.04, 0.31, 1.25, 1.9], perfect),
            (95.5, [500.0, 0.31, 1.25 * 1.02, 1.9], perfect),
        )
        for expect, meas, target in cases:
            got = compute_tracking_reward(_meas(meas), target)
            self.assertAlmostEqual(got, expect, delta=0.1)


class TestR6Selection(unittest.TestCase):
    def test_one_episode_survival_gap_is_a_tie(self):
        from projects.exl_50u.dina_control.r6_select import rank_records

        low_surv = {"checkpoint": "a", "survived": 10, "mean_step_score": 80.0, "volt_du_rms": 0.2}
        high_surv = {"checkpoint": "b", "survived": 11, "mean_step_score": 70.0, "volt_du_rms": 0.1}
        far = {"checkpoint": "c", "survived": 8, "mean_step_score": 99.0, "volt_du_rms": 0.0}
        ranked = rank_records([high_surv, far, low_surv])
        self.assertEqual([row["checkpoint"] for row in ranked], ["a", "b", "c"])


class TestR6TemporalRamp(unittest.TestCase):
    def test_coeff_is_zero_then_full_at_iteration_50(self):
        from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered
        from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM, POLICY_DIM
        import gymnasium as gym
        from projects.exl_50u.dina_control import asymmetric_critic as mod

        ensure_registered()
        obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_WITH_CRITIC_DIM,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        config = {
            "fcnet_hiddens": [64, 64], "fcnet_activation": "tanh",
            "vf_share_layers": False, "free_log_std": True,
            "custom_model_config": {
                "policy_dim": POLICY_DIM,
                "temporal": {"lambda": 0.5, "warmup_iters": 50},
            },
        }
        model = mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "r6")
        model.completed_iters = 0
        self.assertEqual(model.temporal_coeff_now(), 0.0)
        model.completed_iters = 49
        self.assertAlmostEqual(model.temporal_coeff_now(), 0.5)
        model.completed_iters = 80
        self.assertAlmostEqual(model.temporal_coeff_now(), 0.5)


class TestR6ShotFigures(unittest.TestCase):
    def test_error_figure_and_flat_stats(self):
        import tempfile

        from projects.exl_50u.dina_control.r6_shot_test import episode_stats, plot_channels, _ERROR_CHANNELS

        rows = []
        for time_ms, ip, kappa in ((700.0, 400.0, 1.50), (790.0, 450.0, 1.70),
                                   (900.0, 400.0, 1.68), (1100.0, 402.0, 1.72)):
            rows.append({
                "time_ms": time_ms, "Ip": ip, "Ip_ref": 400.0,
                "Rmin": 0.30, "Rmin_ref": 0.31, "Rmax": 1.20, "Rmax_ref": 1.25,
                "kappa": kappa, "kappa_ref": 1.70,
            })
        stats = episode_stats(rows)
        self.assertAlmostEqual(stats["kappa_max_ramp"], 1.70)
        self.assertAlmostEqual(stats["kappa_mean_800_1100"], 1.70)
        self.assertAlmostEqual(stats["ip_mean_flat_kA"], 401.0)
        with tempfile.TemporaryDirectory() as folder:
            path = plot_channels(Path(folder) / "error.png", rows, _ERROR_CHANNELS,
                                 "Shot 14079 error", error=True)
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
