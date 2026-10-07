#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.references import (
    TargetParams, TargetSampler, anchored_target,
)


class TestAnchoredTarget(unittest.TestCase):
    def test_starts_at_anchor_and_reaches_flat_ip(self):
        params = TargetParams(
            mode="anchored_random", t0_ms=700.0,
            anchor=(320.0, 0.28, 1.18, 1.6),
            ip_flat_kA=400.0, shape_flat=(0.30, 1.28, 1.8),
            ip_ramp_ms=80.0, shape_ramp_ms=40.0,
        )
        np.testing.assert_allclose(anchored_target(params, 700.0), params.anchor)
        self.assertAlmostEqual(anchored_target(params, 780.0)[0], 400.0)

    def test_sampler_is_reproducible_and_level0_stays_near_nominal(self):
        def draw(seed, level):
            sampler = TargetSampler({}, np.random.default_rng(seed))
            return sampler.sample(14795, 700.0, (400.0, 0.27, 1.16, 1.5), level, 200.0)

        first = draw(7, 0.0)
        second = draw(7, 0.0)
        self.assertEqual(first.mode, second.mode)
        if first.mode == "anchored_random":
            self.assertAlmostEqual(first.ip_flat_kA, second.ip_flat_kA)
            self.assertGreaterEqual(first.ip_flat_kA, 500.0 * 0.95 - 1e-6)
            self.assertLessEqual(first.ip_flat_kA, 500.0 * 1.05 + 1e-6)

        scales = []
        rng = np.random.default_rng(1)
        sampler = TargetSampler(
            {"mode_probs": {"anchored_random": 1.0}}, rng)
        for _ in range(10000):
            params = sampler.sample(14795, 700.0, (350.0, 0.27, 1.16, 1.5), 1.0, 200.0)
            scales.append(params.ip_flat_kA)
        scales = np.asarray(scales)
        self.assertGreater(scales.min(), 500.0 * 0.70 - 1e-6)
        self.assertLess(scales.max(), 500.0 * 1.10 + 1e-6)
        self.assertLess(scales.min(), 400.0)
        self.assertGreater(scales.max(), 400.0)


if __name__ == "__main__":
    unittest.main()
