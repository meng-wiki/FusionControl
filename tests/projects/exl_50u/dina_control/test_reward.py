#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.rewards import (
    REWARD_WEIGHTS, SOFTPLUS, _smooth_max, channel_score, compute_tracking_reward,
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

    def test_every_channel_uses_the_same_tolerance_shape(self):
        self.assertEqual(REWARD_WEIGHTS, (1.4, 1.0, 1.0, 0.8))
        for spec in SOFTPLUS:
            self.assertEqual(spec["good"], 0.0)
            self.assertIn("wide_bad", spec)
            self.assertGreater(spec["wide_bad"], spec["bad"])
        self.assertAlmostEqual(channel_score(0.0, SOFTPLUS[0]), 1.0, places=5)

    def test_equal_tolerance_marginals_follow_the_weights(self):
        base = [spec["bad"] / 3.0 for spec in SOFTPLUS]
        step = 1.0e-4

        def reward(errors):
            parts = [channel_score(errors[index], SOFTPLUS[index]) for index in range(4)]
            return _smooth_max(parts, REWARD_WEIGHTS, alpha=-1.0) * 100.0

        margins = []
        for index, tol in enumerate(base):
            moved = list(base)
            moved[index] += step
            margins.append((reward(base) - reward(moved)) / step * tol)
        ratios = [margins[index] / margins[1] for index in range(4)]
        for got, want in zip(ratios, (1.4, 1.0, 1.0, 0.8)):
            self.assertAlmostEqual(got, want, delta=0.05)
