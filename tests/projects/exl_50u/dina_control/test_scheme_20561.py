#!/usr/bin/env python3
"""20561 scheme: observation, coil limit, voltage penalty, reward and best pick."""
import math
import unittest

import numpy as np

from projects.exl_50u.dina_control.coil_limits import coil_limit_name, coil_penalty
from projects.exl_50u.dina_control.default_ray import ACTION_MAX, ACTION_MIN
from projects.exl_50u.dina_control.diagnostics import checkpoint_name
from projects.exl_50u.dina_control.obs_v4 import OBS_V4_DIM, OBS_V4_TOTAL, coil_observation, compose_v4
from projects.exl_50u.dina_control.rewards import combine_step_reward
from projects.exl_50u.dina_control.selection import choose_best, note_fast_eval, select_candidates
from projects.exl_50u.dina_control.train_callback import LOG_STD_MIN
from projects.exl_50u.dina_control.voltage_step import voltage_step_penalty, voltage_step_scale


class TestSchemeNumbers(unittest.TestCase):
    def test_log_std_floor_is_ln_0_05(self):
        self.assertAlmostEqual(LOG_STD_MIN, math.log(0.05), places=12)
        self.assertAlmostEqual(LOG_STD_MIN, -3.0, delta=0.01)

    def test_voltage_scales_and_full_box_penalty(self):
        scale = voltage_step_scale(ACTION_MIN, ACTION_MAX)
        np.testing.assert_allclose(scale, [48.0, 13.8, 10.3, 10.3, 20.9, 20.9])
        previous = np.array(ACTION_MIN, dtype=float)
        full = np.array(ACTION_MAX, dtype=float)
        # CS alone, from the low rail to the high rail, is one full box.
        only_cs = previous.copy()
        only_cs[0] = ACTION_MAX[0]
        penalty, _ratio = voltage_step_penalty(only_cs, previous, scale)
        self.assertAlmostEqual(penalty, 32.8, delta=0.05)
        slow = previous.copy()
        slow[0] = previous[0] + 10.0
        small, _ratio = voltage_step_penalty(slow, previous, scale)
        self.assertAlmostEqual(small, 0.022, delta=0.002)
        capped, _ratio = voltage_step_penalty(full, previous, scale)
        self.assertEqual(capped, 50.0)

    def test_coil_penalty_and_name(self):
        amps = np.zeros(11)
        amps[0] = 0.95 * 30000.0
        self.assertAlmostEqual(coil_penalty(amps), 2.5, places=6)
        amps[0] = 30000.0
        self.assertEqual(coil_limit_name(amps), "CS")
        self.assertAlmostEqual(coil_penalty(amps), 10.0, places=6)
        amps[7] = -12000.0
        self.assertEqual(coil_limit_name(amps), "CS")

    def test_reward_floor(self):
        self.assertEqual(combine_step_reward(10.0, 30.0, 50.0), -20.0)
        self.assertAlmostEqual(combine_step_reward(47.0, 2.0, 0.1), 44.9)

    def test_coil_observation_keeps_sign(self):
        amps = np.zeros(11)
        amps[0] = 10000.0
        amps[7] = -9800.0
        obs = coil_observation(amps, noise_std=0.0)
        self.assertGreater(obs[0], 0.0)
        self.assertLess(obs[7], 0.0)
        self.assertAlmostEqual(float(obs[0]), 10000.0 / 30000.0, places=5)
        self.assertAlmostEqual(float(obs[7]), -9800.0 / 12000.0, places=5)
        self.assertEqual(compose_v4(np.zeros(4), np.zeros(4), np.zeros(6), obs).shape, (OBS_V4_DIM,))

    def test_checkpoint_names_match_ray(self):
        self.assertEqual(checkpoint_name(320, 10, False), "checkpoint_000031")
        self.assertEqual(checkpoint_name(20, 5, False), "checkpoint_000003")
        self.assertEqual(checkpoint_name(625, 5, False), "checkpoint_000124")
        self.assertEqual(checkpoint_name(217, 5, True), "checkpoint_000043")

    def test_early_stop_rules(self):
        state = note_fast_eval(None, env_steps=19200, iteration=20, e4=0.02, n_alive=4)
        self.assertEqual(state["rule"], "")
        self.assertAlmostEqual(state["best_e4"], 0.02)
        for iteration in range(220, 340, 20):
            state = note_fast_eval(
                state, env_steps=iteration * 960, iteration=iteration, e4=0.02, n_alive=4)
        self.assertEqual(state["rule"], "E1")
        broken = note_fast_eval(None, env_steps=200000, iteration=220, e4=0.05, n_alive=2)
        broken = note_fast_eval(broken, env_steps=220000, iteration=240, e4=0.05, n_alive=1)
        self.assertEqual(broken["rule"], "E3")

    def test_candidate_cap_and_tie(self):
        rows = []
        for index, e4 in enumerate((0.03, 0.021, 0.020, 0.025, 0.04)):
            rows.append({
                "checkpoint": f"/ckpt/{index}",
                "iteration": 400 + 20 * index,
                "env_steps": (400 + 20 * index) * 960,
                "e4": e4,
                "n_alive": 4,
                "n_total": 4,
                "p_dv": 1.0 + index,
            })
        catalog = {405: "/ckpt/neighbor"}
        # rank-1 among these is iteration 440 (e4 0.020). Neighbors are not in catalog
        # except a made-up 405, so the core four are the whole set if neighbors miss.
        chosen = select_candidates(rows, catalog)
        self.assertLessEqual(len(chosen), 8)
        self.assertEqual(chosen[0]["checkpoint"], "/ckpt/2")
        scored = [
            {"checkpoint": "/a", "iteration": 400, "env_steps": 4000, "e12": 0.0200,
             "table_alive": 9, "table_total": 9, "p_dv": 4.0},
            {"checkpoint": "/b", "iteration": 420, "env_steps": 3000, "e12": 0.0201,
             "table_alive": 9, "table_total": 9, "p_dv": 4.0},
            {"checkpoint": "/c", "iteration": 440, "env_steps": 1000, "e12": 0.0300,
             "table_alive": 9, "table_total": 9, "p_dv": 4.0},
            {"checkpoint": "/d", "iteration": 460, "env_steps": 100, "e12": 0.0100,
             "table_alive": 8, "table_total": 9, "p_dv": 1.0},
        ]
        best = choose_best(scored)
        self.assertEqual(best["checkpoint"], "/b")


class _Plant:
    def __init__(self, ipf):
        self.t = 700.0
        self.ipf = list(ipf)
        self.last = None

    def reset(self, shot=14795, checkpoint_ms=700, **kwargs):
        self.t = float(checkpoint_ms)
        return self._obs()

    def step(self, action=None, **kwargs):
        self.last = None if action is None else np.asarray(action, dtype=float).ravel()
        self.t += 1.0
        return self._obs()

    def _obs(self):
        from projects.exl_50u.dina_control.references import ka500_target
        target = ka500_target(self.t)
        return {
            "Ip": float(target[0]) * 1000.0, "Rmin": float(target[1]),
            "Rmax": float(target[2]), "kappa": float(target[3]),
            "time_ms": self.t, "I_PF": list(self.ipf), "failure": False,
        }


def _cfg(plant, **extra):
    cfg = {
        "engine": plant,
        "obs_version": "v4",
        "action_dim": 6,
        "action_bias": {"enabled": False},
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "fixed_shot": 14795,
        "train_shots": [14795],
        "max_steps": 5,
        "base_max_steps": 5,
        "full_max_steps": 5,
        "physics_dr": {"enabled": False},
        "ignore_curriculum_file": True,
        "curriculum_mode": "fixed",
        "reward_scale": 0.01,
        "action_operators": [{
            "name": "rescale",
            "params": {
                "min_value": list(ACTION_MIN),
                "max_value": list(ACTION_MAX),
                "forward_mode": False,
            },
        }],
    }
    cfg.update(extra)
    return cfg


class TestV4Simulator(unittest.TestCase):
    def test_observation_and_voltage_penalty(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        ipf = [10000.0, 0, 0, 0, 0, 0, 0, -9800.0, 0, 0, 0, 0]
        sim = DinaSimulator("v4", _cfg(_Plant(ipf)))
        obs, _info = sim.reset()
        self.assertEqual(obs.shape, (OBS_V4_TOTAL,))
        self.assertEqual(OBS_V4_TOTAL, 80)
        self.assertGreater(float(obs[14]), 0.0)
        self.assertLess(float(obs[21]), 0.0)
        _obs, reward, terminated, _truncated, info = sim.step(np.ones(6, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertGreater(float(info["p_dv"]), 10.0)
        self.assertLess(reward, 1.0)
        self.assertGreater(reward, 0.2)

    def test_coil_limit_terminates(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        ipf = [0.0] * 12
        ipf[7] = -12000.0
        sim = DinaSimulator("limit", _cfg(_Plant(ipf)))
        sim.reset()
        _obs, reward, terminated, truncated, info = sim.step(np.zeros(6, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure_reason"], "coil_limit:PF7")
        self.assertAlmostEqual(reward, -10.0)


if __name__ == "__main__":
    unittest.main()
