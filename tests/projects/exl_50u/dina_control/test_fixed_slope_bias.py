#!/usr/bin/env python3
"""Fixed-slope bias map and zero-initialized privileged critic inputs."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.default_ray import ACTION_MAX, ACTION_MIN
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.start_bias import (
    FIXED_SLOPE_MAP, ORIGIN_MS, ORIGIN_SHOT, PIECEWISE_MAP, biased_volts, fixed_slope,
    fixed_slope_action, fixed_slope_volts, inverted_voltage_path, start_bias_volts,
)

from tests.projects.exl_50u.dina_control.test_error_obs_retrain import ShiftPlant, _cfg

HAVE_CSV = inverted_voltage_path(14795).is_file()
LO = np.asarray(ACTION_MIN, dtype=float)
HI = np.asarray(ACTION_MAX, dtype=float)


class TestPiecewiseEdges(unittest.TestCase):
    def test_action_edges_fill_the_nominal_box(self):
        bias = np.array([-35.83, 16.67, 0.0, 4.74, -178.12, -221.99])
        low = biased_volts(-np.ones(6), bias, LO, HI)
        high = biased_volts(np.ones(6), bias, LO, HI)
        np.testing.assert_allclose(low, LO)
        np.testing.assert_allclose(high, HI)
        self.assertAlmostEqual(float(low[0]), -1499.0)
        self.assertAlmostEqual(float(high[0]), 100.0)


class TestFixedSlopeMap(unittest.TestCase):
    def test_zero_action_is_bias(self):
        bias = np.array([-373.0, -16.5, 0.0, -2.7, -150.0, -78.1])
        np.testing.assert_allclose(fixed_slope_volts(np.zeros(6), bias, LO, HI), bias)

    def test_slope_is_half_box_whatever_the_bias(self):
        step = np.full(6, 0.01)
        expected = 0.01 * 0.5 * (HI - LO)
        for cs_bias in (-373.0, -36.0, 68.0):
            bias = np.array([cs_bias, 0.0, 0.0, 0.0, -150.0, -100.0])
            for sign in (1.0, -1.0):
                moved = fixed_slope_volts(sign * step, bias, LO, HI) - bias
                np.testing.assert_allclose(moved, sign * expected, atol=1e-9)

    def test_clipped_to_box(self):
        bias = np.array([68.0, 84.0, 0.0, 64.5, -181.9, -46.5])
        high = fixed_slope_volts(np.ones(6), bias, LO, HI)
        np.testing.assert_allclose(high, np.minimum(bias + fixed_slope(LO, HI), HI))
        self.assertAlmostEqual(high[0], HI[0])
        low = fixed_slope_volts(-np.ones(6), bias, LO, HI)
        np.testing.assert_allclose(low, np.maximum(bias - fixed_slope(LO, HI), LO))
        self.assertAlmostEqual(low[0], 68.0 - 799.5)

    def test_inverse_inside_reachable_range(self):
        bias = np.array([-225.8, 21.7, 0.0, -6.4, -142.0, -102.6])
        action = np.array([0.2, -0.7, 0.1, -0.2, 0.3, -0.6])
        volts = fixed_slope_volts(action, bias, LO, HI)
        np.testing.assert_allclose(fixed_slope_action(volts, bias, LO, HI), action, atol=1e-9)

    def test_matches_piecewise_where_box_and_bias_are_symmetric(self):
        bias = np.zeros(6)
        action = np.array([0.0, 0.5, -0.5, 0.25, -1.0, 1.0])
        for idx in (1, 2, 3, 4, 5):
            self.assertAlmostEqual(fixed_slope_volts(action, bias, LO, HI)[idx],
                                   biased_volts(action, bias, LO, HI)[idx])


class TestSimulatorMapChoice(unittest.TestCase):
    @unittest.skipUnless(HAVE_CSV, "DINA inverted_voltage csv 不在本机")
    def test_fixed_slope_map_sends_bias_plus_half_box(self):
        plant = ShiftPlant()
        sim = DinaSimulator("fixed", _cfg(plant, action_bias={
            "enabled": True, "missing": "error", "map": FIXED_SLOPE_MAP}))
        sim.reset()
        bias = start_bias_volts(ORIGIN_SHOT, ORIGIN_MS)
        sim.step(np.array([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(plant.last_action[0], bias[0] - 0.1 * 799.5)
        np.testing.assert_allclose(sim.zero_volt_policy_action()[[0, 1, 3, 4, 5]],
                                   np.clip(-bias / fixed_slope(LO, HI), -1, 1)[[0, 1, 3, 4, 5]],
                                   atol=1e-6)

    @unittest.skipUnless(HAVE_CSV, "DINA inverted_voltage csv 不在本机")
    def test_missing_map_key_keeps_piecewise(self):
        plant = ShiftPlant()
        sim = DinaSimulator("old", _cfg(plant, action_bias={"enabled": True}))
        self.assertEqual(sim.bias_map, PIECEWISE_MAP)
        sim.reset()
        bias = start_bias_volts(ORIGIN_SHOT, ORIGIN_MS)
        sim.step(np.array([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(plant.last_action[0], bias[0] - 0.1 * (bias[0] - LO[0]))


class TestConfigCarriesMap(unittest.TestCase):
    def test_new_config_uses_piecewise_and_fingerprint_sees_it(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import config_fingerprint

        cfg = get_config(start_docker=False)
        self.assertEqual(cfg.simulator.action_bias["map"], PIECEWISE_MAP)
        before = config_fingerprint(cfg)
        cfg.simulator.action_bias = {"enabled": True, "missing": "error", "map": FIXED_SLOPE_MAP}
        self.assertNotEqual(before, config_fingerprint(cfg))

    def test_old_run_meta_without_map_stays_piecewise(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import apply_run_meta

        cfg = get_config(start_docker=False)
        with tempfile.TemporaryDirectory() as tmp:
            meta = {"simulator": {"obs_version": "v3", "pf34_enabled": True,
                                  "action_bias": {"enabled": True, "missing": "error"}}}
            Path(tmp, "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            apply_run_meta(cfg, tmp)
        bias_cfg = dict(cfg.simulator.action_bias)
        self.assertTrue(bias_cfg["enabled"])
        self.assertEqual(str(bias_cfg.get("map") or PIECEWISE_MAP), PIECEWISE_MAP)


class TestPrivilegedCriticInit(unittest.TestCase):
    def test_privileged_columns_start_at_zero_and_value_ignores_them(self):
        try:
            import torch
            from tests.projects.exl_50u.dina_control.test_asymmetric_critic import _model
        except ImportError:
            self.skipTest("torch / ray 不可用")
        from projects.exl_50u.dina_control.asymmetric_critic import first_linear
        from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM, POLICY_DIM

        model = _model()
        weight = first_linear(model._critic[0]).weight
        self.assertTrue(torch.all(weight[:, POLICY_DIM:] == 0))
        self.assertGreater(float(weight[:, :POLICY_DIM].abs().sum()), 0.0)
        rng = np.random.default_rng(0)
        obs = torch.as_tensor(rng.normal(size=(4, OBS_WITH_CRITIC_DIM)), dtype=torch.float32)
        other = obs.clone()
        other[:, POLICY_DIM:] = torch.as_tensor(
            rng.uniform(-3, 3, size=(4, OBS_WITH_CRITIC_DIM - POLICY_DIM)), dtype=torch.float32)
        model({"obs_flat": obs, "obs": obs}, [], None)
        first = model.value_function().detach().clone()
        model({"obs_flat": other, "obs": other}, [], None)
        second = model.value_function().detach().clone()
        self.assertTrue(torch.equal(first, second))

    def test_privileged_columns_get_gradient_once_nonzero(self):
        try:
            import torch
            from tests.projects.exl_50u.dina_control.test_asymmetric_critic import _model
        except ImportError:
            self.skipTest("torch / ray 不可用")
        from projects.exl_50u.dina_control.asymmetric_critic import first_linear
        from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM, POLICY_DIM

        model = _model()
        obs = torch.ones(3, OBS_WITH_CRITIC_DIM)
        model({"obs_flat": obs, "obs": obs}, [], None)
        model.value_function().sum().backward()
        grad = first_linear(model._critic[0]).weight.grad
        self.assertGreater(float(grad[:, POLICY_DIM:].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
