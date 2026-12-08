#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.obs_v2 import DEFAULT_BLOCKS, compose_v2, obs_dim
from projects.exl_50u.dina_control.references import TRAIN_SHOTS


class _Plant:
    def reset(self, shot=14488, **kwargs):
        self.t = 700.0
        return self._obs()

    def step(self, action=None, **kwargs):
        self.t += 1.0
        return self._obs()

    def _obs(self):
        return {
            "Ip": 400000.0, "Rmin": 0.27, "Rmax": 1.16, "kappa": 1.5,
            "time_ms": self.t, "I_PF": [1000.0] * 12, "failure": False,
        }


def _cfg(**extra):
    cfg = {
        "engine": _Plant(),
        "obs_version": "v2",
        "obs_blocks": list(DEFAULT_BLOCKS),
        "action_dim": 6,
        "action_low": [-1.0] * 6,
        "action_high": [1.0] * 6,
        "max_steps": 20,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "shot": 14795,
        "fixed_shot": 14795,
        "train_shots": list(TRAIN_SHOTS),
        "target_mode": "table",
        "physics_dr": {"enabled": False},
        "seed": 0,
    }
    cfg.update(extra)
    return cfg


class TestObsV2(unittest.TestCase):
    def test_shape_finite_and_zero_error_block(self):
        sim = DinaSimulator("dina", _cfg())
        obs, _info = sim.reset()
        self.assertEqual(obs.shape, (obs_dim(DEFAULT_BLOCKS),))
        self.assertEqual(obs.shape, (28,))
        self.assertTrue(np.all(np.isfinite(obs)))
        # 700 ms table is exactly the fake measurement, and delay/noise are off.
        np.testing.assert_allclose(obs[:4], 0.0, atol=1e-6)

    def test_without_ref_ip_absolute_current_does_not_change_other_blocks(self):
        blocks = ("err", "dref", "ref_shape", "ipf", "prev_action")
        scale = np.full(11, 1.0e4)
        low = compose_v2(
            blocks, [400.0, 0.30, 1.25, 1.7], [400.0, 0.30, 1.25, 1.7],
            [0.0, 0.0, 0.0, 0.0], np.full(11, 2.0e3), np.zeros(6), scale)
        high_ipf = compose_v2(
            blocks, [500.0, 0.30, 1.25, 1.7], [500.0, 0.30, 1.25, 1.7],
            [0.0, 0.0, 0.0, 0.0], np.full(11, 4.0e3), np.zeros(6), scale)
        self.assertEqual(low.shape, (28,))
        np.testing.assert_allclose(low[:11], high_ipf[:11])
        self.assertFalse(np.allclose(low[11:22], high_ipf[11:22]))


if __name__ == "__main__":
    unittest.main()
