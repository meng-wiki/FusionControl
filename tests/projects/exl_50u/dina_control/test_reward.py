#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.rewards import (
    REWARD_WEIGHTS, SOFTPLUS, channel_score, compute_tracking_reward,
)


class TestDinaReward(unittest.TestCase):
    def setUp(self):
        self.target = np.array([500.0, 0.31, 1.25, 1.9], dtype=float)

    def _obs(self, values):
        return {"Ip": values[0], "Rmin": values[1], "Rmax": values[2], "kappa": values[3]}

    def test_perfect_is_100(self):
        reward = compute_tracking_reward(self._obs(self.target), self.target)
        self.assertAlmostEqual(reward, 100.0, places=5)

    def test_bad_kappa_is_much_lower(self):
        bad = self.target.copy()
        bad[3] = self.target[3] * (1.0 + 0.2)
        reward = compute_tracking_reward(self._obs(bad), self.target)
        self.assertLess(reward, 80.0)
        self.assertGreater(reward, 0.0)

    def test_uses_current_target_denominator(self):
        target = np.array([400.0, 0.27, 1.16, 1.5], dtype=float)
        reward = compute_tracking_reward(self._obs(target), target)
        self.assertAlmostEqual(reward, 100.0, places=5)

    def test_every_channel_uses_the_same_band_and_weight(self):
        self.assertEqual(REWARD_WEIGHTS, (1.0, 1.0, 1.0, 1.0))
        for spec in SOFTPLUS:
            self.assertEqual(spec, {"good": 0.0, "bad": 0.050, "wide_bad": 0.250})
        reward = compute_tracking_reward(self._obs(self.target), self.target)
        self.assertAlmostEqual(reward, 99.8, delta=0.3)
        self.assertAlmostEqual(channel_score(0.0, SOFTPLUS[0]), 1.0, places=5)

    def test_same_relative_error_scores_the_same_on_every_channel(self):
        scores = []
        for index in range(4):
            values = self.target.copy()
            values[index] = self.target[index] * 1.04
            scores.append(compute_tracking_reward(self._obs(values), self.target))
        for score in scores[1:]:
            self.assertAlmostEqual(score, scores[0], places=6)

    def test_operator_config_uses_equal_bands(self):
        from projects.exl_50u.dina_control.rewards import reward_function_config
        cfg = reward_function_config()
        self.assertEqual(cfg["reward_operators"][-1]["params"]["weights"], [1.0, 1.0, 1.0, 1.0])
        bads = [op["params"]["bad"] for op in cfg["reward_operators"] if op["name"] == "reward_softplus"]
        wides = [op["params"]["wide_bad"] for op in cfg["reward_operators"] if op["name"] == "reward_softplus"]
        self.assertEqual(bads, [0.050, 0.050, 0.050, 0.050])
        self.assertEqual(wides, [0.25, 0.25, 0.25, 0.25])

    def test_zero_error_is_100(self):
        self.assertAlmostEqual(compute_tracking_reward(self._obs(self.target), self.target), 100.0, places=5)

    def test_narrow_slope_ratio_at_two_and_six_percent(self):
        spec = SOFTPLUS[0]

        def slope(rel: float) -> float:
            step = 1e-4
            high = channel_score(rel + step, spec)
            low = channel_score(rel - step, spec)
            return -(high - low) / (2.0 * step) * 0.01

        ratio = slope(0.02) / slope(0.06)
        self.assertGreater(ratio, 3.0)
        self.assertLess(ratio, 3.4)

    def test_bad_005_ranks_r14_training_state_above_r13(self):
        # Section 3.2 of the r15 plan. Tracking term at bad 0.050.
        r14 = self._reward_at((0.057, 0.038, 0.052, 0.041))
        r13 = self._reward_at((0.041, 0.072, 0.050, 0.035))
        self.assertAlmostEqual(r14, 42.8, delta=0.3)
        self.assertAlmostEqual(r13, 41.9, delta=0.3)
        self.assertGreater(r14, r13)

    def _reward_at(self, relative):
        target = np.ones(4, dtype=float)
        values = target * (1.0 + np.asarray(relative, dtype=float))
        return compute_tracking_reward(self._obs(values), target)
