"""Variant N switches. With every switch off, the numbers match the v7 path."""
import os
import unittest

import numpy as np

from projects.exl_50u.dina_control.obs_v4 import compose_v4
from projects.exl_50u.dina_control.obs_v7 import (
    OBS_V7_TOTAL, ErrorDerivative, ErrorIntegrator, active_v7_dims, compose_v7,
)
from projects.exl_50u.dina_control.rewards import BiasTracker, bias_penalty


def _clear():
    for name in ("DINA_INTEGRAL", "DINA_DERIVATIVE_OBS", "DINA_BIAS_RMIN"):
        os.environ.pop(name, None)


class TestSwitchesOff(unittest.TestCase):
    def tearDown(self):
        _clear()

    def test_widths_and_penalty_match_v7(self):
        _clear()
        self.assertEqual(OBS_V7_TOTAL, 89)
        self.assertEqual(active_v7_dims()["total"], 89)
        self.assertEqual(active_v7_dims()["body"], 88)
        self.assertEqual(bias_penalty([2.0, 2.0, 2.0], 1.0), 20.0)
        err = np.array([0.2, -0.1, 0.05, 0.0])
        rate = np.zeros(4)
        prev = np.zeros(6)
        coils = np.linspace(-0.2, 0.2, 11)
        base = compose_v4(err, rate, prev, coils)
        stacked = compose_v7(err, rate, prev, coils, np.array([0.1, -0.2, 0.3]))
        self.assertTrue(np.array_equal(stacked[:25], base))
        self.assertEqual(stacked.shape, (28,))

    def test_integral_off_holds_zero(self):
        os.environ["DINA_INTEGRAL"] = "off"
        integ = ErrorIntegrator()
        self.assertFalse(integ.enabled)
        got = integ.update(np.ones(4), np.zeros(4), np.zeros(6), np.zeros(11))
        self.assertTrue(np.allclose(got, 0.0))
        self.assertEqual(integ.kappa_value(), 0.0)

    def test_n0_is_integral_off_without_compensation(self):
        """N0 turns the integral off and leaves the derivative and Rmin bias off."""
        os.environ["DINA_INTEGRAL"] = "off"
        self.assertFalse(os.environ.get("DINA_DERIVATIVE_OBS"))
        self.assertFalse(os.environ.get("DINA_BIAS_RMIN"))
        dims = active_v7_dims()
        self.assertEqual(dims["total"], 89)
        self.assertEqual(dims["body"], 88)
        self.assertEqual(dims["bias"], 3)
        self.assertEqual(bias_penalty([2.0, 2.0, 2.0], 1.0), 20.0)
        tracker = BiasTracker([25.0, 0.02, 0.05, 0.1])
        self.assertEqual(tracker.m.shape, (3,))
        integ = ErrorIntegrator()
        for _ in range(5):
            integ.update(np.ones(4), np.zeros(4), np.zeros(6), np.ones(11))
        err = np.array([0.2, -0.1, 0.05, 0.0])
        stacked = compose_v7(err, np.zeros(4), np.zeros(6), np.linspace(-0.2, 0.2, 11), integ.value())
        self.assertTrue(np.allclose(stacked[25:28], 0.0))
        self.assertEqual(integ.kappa_value(), 0.0)


class TestDerivativeAndRmin(unittest.TestCase):
    def tearDown(self):
        _clear()

    def test_step_then_returns_near_zero(self):
        deriv = ErrorDerivative()
        quiet = np.zeros(4)
        step = np.array([1.0, 0.0, 0.0, 0.0])
        first = deriv.update(quiet)
        self.assertTrue(np.allclose(first, 0.0))
        peak = 0.0
        last = first
        for _ in range(40):
            last = deriv.update(step)
            peak = max(peak, float(last[0]))
        self.assertGreater(peak, 1.0)
        self.assertLess(abs(float(last[0])), 0.5)

    def test_four_channel_cap_is_28(self):
        self.assertEqual(bias_penalty([2, 2, 2, 2], 1.0), 28.0)
        os.environ["DINA_BIAS_RMIN"] = "on"
        os.environ["DINA_DERIVATIVE_OBS"] = "on"
        os.environ["DINA_INTEGRAL"] = "off"
        self.assertEqual(active_v7_dims()["total"], 90)
        self.assertEqual(active_v7_dims()["body"], 89)
        tracker = BiasTracker([25.0, 0.02, 0.05, 0.1])
        self.assertEqual(tracker.m.shape, (4,))
        # Hold a flat error long enough for the gate, then the means are finite.
        err = np.array([1.0, 0.5, -0.25, 0.1])
        rate = np.zeros(4)
        for _ in range(140):
            tracker.update(err, rate)
        self.assertEqual(tracker.gate, 1.0)
        self.assertEqual(tracker.m.shape, (4,))


if __name__ == "__main__":
    unittest.main()
