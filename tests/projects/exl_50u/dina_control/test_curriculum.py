#!/usr/bin/env python3
import math
import unittest

import numpy as np

from projects.exl_50u.dina_control.aggregate import iqm, stratified_bootstrap_ci
from projects.exl_50u.dina_control.curriculum import CurriculumState, horizon_for, next_level
from projects.exl_50u.dina_control.select_checkpoint import select_checkpoint, val_score


class TestCurriculum(unittest.TestCase):
    def test_horizon_and_three_passes(self):
        self.assertEqual(horizon_for(0.0), 200)
        self.assertEqual(horizon_for(0.5), 500)
        self.assertEqual(horizon_for(0.74), 500)
        self.assertEqual(horizon_for(0.75), 500)
        self.assertEqual(horizon_for(0.75, start_ms=660), 540)
        self.assertEqual(horizon_for(0.75, start_ms=740), 460)
        self.assertEqual(horizon_for(1.0), 540)
        state = CurriculumState()
        for _ in range(2):
            self.assertEqual(next_level(state, 80.0, 0.0), 0.0)
        self.assertAlmostEqual(next_level(state, 80.0, 0.0), 0.25)
        self.assertEqual(next_level(state, 10.0, 0.2), 0.25)
        self.assertAlmostEqual(next_level(CurriculumState(), 0.0, 1.0, mode="off"), 1.0)
        self.assertAlmostEqual(
            next_level(CurriculumState(), 0.0, 1.0, mode="linear", iteration=30, ramp_iters=60),
            0.5,
        )

    def test_plateau_promotes_on_the_tenth_call(self):
        state = CurriculumState()
        for _ in range(9):
            self.assertEqual(next_level(state, 40.0, 0.05), 0.0)
        self.assertAlmostEqual(next_level(state, 40.0, 0.05), 0.25)
        self.assertEqual(state.forced, 0)


class TestSelectionAndAggregate(unittest.TestCase):
    def test_survival_beats_a_higher_score(self):
        good = [{"survived": 1, "mean_step_score": 50, "steps": 100, "max_steps": 100, "mae_ip_rel": 0.02}]
        flashy = [{"survived": 0, "mean_step_score": 90, "steps": 40, "max_steps": 100, "mae_ip_rel": 0.01}]
        self.assertGreater(val_score(good), val_score(flashy))
        chosen = select_checkpoint({"a": good, "b": flashy})
        self.assertEqual(chosen, "a")

    def test_bootstrap_interval_contains_the_mean(self):
        import pandas as pd

        frame = pd.DataFrame({
            "train_seed": [0, 0, 1, 1],
            "mae_ip_rel": [0.1, 0.2, 0.3, 0.4],
        })
        mean, lo, hi = stratified_bootstrap_ci(frame, "mae_ip_rel", n_boot=200, seed=0)
        self.assertTrue(lo <= mean <= hi)
        self.assertTrue(math.isfinite(iqm([0.1, 0.2, 0.3, 9.0])))
        self.assertTrue(np.isfinite(mean))


if __name__ == "__main__":
    unittest.main()
