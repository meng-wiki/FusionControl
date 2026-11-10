#!/usr/bin/env python3
import unittest

import numpy as np

from projects.exl_50u.dina_control.offset_scan import (
    command_with_offset, training_plant_voltage, verify_offset_voltage,
)
from projects.exl_50u.dina_control.start_bias import START_OFFSET_V


class TestOffsetScanVoltage(unittest.TestCase):
    def test_three_required_cases(self):
        report = verify_offset_voltage()
        self.assertAlmostEqual(report["action0_offset0_v"][0], -35.83, delta=0.05)
        self.assertGreater(abs(report["action0_offset0_v"][0] - (-699.5)), 100.0)
        self.assertAlmostEqual(report["cs_saturated_v"], 100.0, places=4)
        self.assertAlmostEqual(report["cs_saturated_minus_150_v"], -50.0, places=3)

    def test_both_signs_match_the_training_formula(self):
        amp = np.asarray(START_OFFSET_V, dtype=float)
        action = np.array([0.4, -0.2, 0.1, 0.5, -0.8, 0.2])
        for scale in (0.6, 1.0):
            for sign in (1, -1):
                offset = amp * scale * sign
                plant, bias, simulator = command_with_offset(action, offset)
                self.assertTrue(simulator.bias_enabled)
                self.assertEqual(simulator.bias_map, "fixed_slope")
                np.testing.assert_allclose(
                    plant, training_plant_voltage(action, offset, bias), atol=1e-6)
                np.testing.assert_allclose(
                    simulator._physics["start_offset"], offset, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
