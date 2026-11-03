#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.dina_simulator import (
    IP_OBS_SCALE, DinaSimulator, scale_policy_obs,
)
from projects.exl_50u.dina_control.references import TRAIN_SHOTS, ka500_target
from projects.exl_50u.dina_control.rewards import reward_function_config


class FakePlant:
    def __init__(self):
        self.shot = None
        self.t = 700.0
        self.ip = 400000.0
        self.last_action = None

    def reset(self, shot=14488, **kwargs):
        self.shot = int(shot)
        self.t = 700.0
        self.ip = 400000.0
        return self._obs()

    def step(self, action=None, **kwargs):
        self.last_action = None if action is None else np.asarray(action, dtype=float).ravel()
        self.t += 1.0
        self.ip += 1000.0
        return self._obs()

    def _obs(self):
        return {
            "Ip": self.ip,
            "Rmin": 0.27,
            "Rmax": 1.16,
            "kappa": 1.5,
            "time_ms": self.t,
            "failure": False,
        }


def _sim_config(apply_noise=False, shot=None, train_shots=None, max_steps=200):
    target = ka500_target(700.0)
    return {
        "engine": FakePlant(),
        "observation_dim": 8,
        "action_dim": 6,
        "action_low": [-1.0] * 6,
        "action_high": [1.0] * 6,
        "max_steps": max_steps,
        "time_step": 0.001,
        "apply_obs_noise": apply_noise,
        "shot": shot,
        "fixed_shot": shot,
        "train_shots": train_shots or list(TRAIN_SHOTS),
        "noise_operators": [
            {"name": "delay", "params": {"delay_steps": 4, "channels": [0, 1, 2, 3]}},
        ],
        "reward_function": reward_function_config(target),
        "target": None,
        "observation_names": ["Ip", "Rmin", "Rmax", "kappa"],
    }


class TestDinaEnvWindow(unittest.TestCase):
    def test_train_shots_and_steps(self):
        sim = DinaSimulator("dina", _sim_config(apply_noise=False))
        seen = set()
        for _ in range(20):
            obs, info = sim.reset()
            self.assertEqual(obs.shape, (8,))
            self.assertIn(info["shot"], TRAIN_SHOTS)
            seen.add(info["shot"])
            self.assertEqual(sim.max_steps, 200)
        self.assertTrue(seen.issubset(set(TRAIN_SHOTS)))

    def test_eval_no_noise_matches_plant(self):
        cfg = _sim_config(apply_noise=False, shot=14795)
        cfg["is_evaluation"] = True
        cfg.pop("noise_operators")
        sim = DinaSimulator("dina", cfg)
        obs, info = sim.reset()
        self.assertEqual(info["shot"], 14795)
        self.assertEqual(info["obs_delay_steps"], 4)
        # Delay buffer is prefilled, so the first sample is the current measurement.
        np.testing.assert_allclose(
            obs[:4], scale_policy_obs([400.0, 0.27, 1.16, 1.5, 0, 0, 0, 0])[:4])
        np.testing.assert_allclose(obs[4:], scale_policy_obs(
            np.concatenate([[0, 0, 0, 0], ka500_target(700.0)]))[4:])
        obs, _, _, _, step_info = sim.step(np.zeros(6))
        # Step 1 still shows the reset measurement. The target clock is not delayed.
        np.testing.assert_allclose(
            obs[:4], scale_policy_obs([400.0, 0.27, 1.16, 1.5, 0, 0, 0, 0])[:4])
        np.testing.assert_allclose(obs[4:], scale_policy_obs(
            np.concatenate([[0, 0, 0, 0], ka500_target(701.0)]))[4:])
        self.assertAlmostEqual(float(step_info["time_ms"]), 701.0)
        self.assertLess(abs(obs[0]), 5.0)

    def test_eval_keeps_delay(self):
        cfg = _sim_config(apply_noise=False, shot=14795)
        cfg["is_evaluation"] = True
        cfg.pop("noise_operators")
        sim = DinaSimulator("dina", cfg)
        sim.reset()
        for _ in range(4):
            sim.step(np.zeros(6))
        obs, _, _, _, info = sim.step(np.zeros(6))
        self.assertAlmostEqual(obs[0], 401.0 / IP_OBS_SCALE)
        self.assertAlmostEqual(float(info["time_ms"]), 705.0)
        self.assertEqual(info["obs_delay_steps"], 4)

    def test_delay_lags_four_ms(self):
        sim = DinaSimulator("dina", _sim_config(apply_noise=True, shot=14488))
        obs, _ = sim.reset()
        self.assertAlmostEqual(obs[0], 400.0 / IP_OBS_SCALE)
        for _ in range(4):
            sim.step(np.zeros(6))
        obs, _, _, _, info = sim.step(np.zeros(6))
        self.assertAlmostEqual(obs[0], 401.0 / IP_OBS_SCALE)
        self.assertAlmostEqual(float(info["time_ms"]), 705.0)
        np.testing.assert_allclose(obs[4:], scale_policy_obs(
            np.concatenate([[0, 0, 0, 0], ka500_target(705.0)]))[4:])

    def test_14079_uses_experiment_table(self):
        from projects.exl_50u.dina_control.references import (
            SHOT_14079, experiment_csv_path, ka500_target,
        )
        try:
            csv_path = experiment_csv_path(SHOT_14079)
        except FileNotFoundError:
            self.skipTest("14079.csv 不在本机")
        cfg = _sim_config(apply_noise=False, shot=SHOT_14079, train_shots=[SHOT_14079],
                          max_steps=500)
        cfg["csv_14079"] = csv_path
        sim = DinaSimulator("dina_test", cfg)
        obs, info = sim.reset()
        self.assertEqual(sim.max_steps, 500)
        self.assertEqual(info["shot"], SHOT_14079)
        ip_ref_kA = float(obs[4]) * IP_OBS_SCALE
        self.assertGreater(abs(ip_ref_kA - float(ka500_target(700.0)[0])), 20.0)
        last = None
        for _ in range(500):
            obs, reward, term, trunc, last = sim.step(np.zeros(6))
            self.assertTrue(np.isfinite(reward))
            if term or trunc:
                break
        self.assertTrue(trunc)
        self.assertAlmostEqual(float(last["time_ms"]), 1200.0)
        self.assertGreater(abs(float(obs[4]) * IP_OBS_SCALE - 500.0), 20.0)

    def test_symmetric_pf_pairs_share_voltage(self):
        action_min = [-1499, -230, -172, -172, -348, -348]
        action_max = [100, 230, 172, 172, 348, 348]
        plant = FakePlant()
        cfg = _sim_config(apply_noise=False, shot=14795)
        cfg["engine"] = plant
        cfg["action_operators"] = [{
            "name": "rescale",
            "params": {
                "min_value": action_min,
                "max_value": action_max,
                "forward_mode": False,
            },
        }]
        sim = DinaSimulator("dina", cfg)
        sim.reset()
        sim.step(np.array([1.0, -1.0, 0.0, 0.5, -0.5, 1.0]))
        volts = plant.last_action
        self.assertEqual(volts.shape, (11,))
        self.assertAlmostEqual(volts[0], action_max[0])
        self.assertAlmostEqual(volts[1], action_min[1])
        self.assertAlmostEqual(volts[2], volts[1])
        for pair in ((3, 4), (5, 6), (7, 8), (9, 10)):
            self.assertAlmostEqual(volts[pair[0]], volts[pair[1]])


if __name__ == "__main__":
    unittest.main()
