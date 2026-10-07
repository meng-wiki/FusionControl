#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.rewards import (
    SOFTPLUS, channel_score, compute_tracking_reward,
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

    def test_ip_wide_scale_keeps_a_gradient(self):
        zero = channel_score(0.0, SOFTPLUS[0])
        at_two = channel_score(0.02, SOFTPLUS[0])
        at_ten = channel_score(0.10, SOFTPLUS[0])
        at_seventeen = channel_score(0.17, SOFTPLUS[0])
        self.assertAlmostEqual(zero, 1.0, places=5)
        self.assertGreater(at_two, 0.60)
        self.assertLess(at_two, 0.85)
        self.assertGreater(at_ten, 0.15)
        self.assertLess(at_ten, 0.35)
        self.assertGreater(at_seventeen, 0.05)
        self.assertLess(at_seventeen, 0.20)
        self.assertGreater(at_ten, at_seventeen)
        narrow_only = channel_score(0.17, {"good": 0.0, "bad": 0.06})
        self.assertGreater(at_seventeen, narrow_only * 5.0)

    def test_rmin_without_wide_bad_is_unchanged(self):
        blended = channel_score(0.1, SOFTPLUS[1])
        plain = channel_score(0.1, {"good": 0.001, "bad": 0.1})
        self.assertAlmostEqual(blended, plain, places=6)
