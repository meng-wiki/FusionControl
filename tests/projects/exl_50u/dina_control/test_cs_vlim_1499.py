#!/usr/bin/env python3
"""CS voltage box is ±1499 V. The P_ΔV CS scale stays 48.0 V."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.default_ray import (
    ACTION_MAX, ACTION_MIN, zero_volt_action,
)
from projects.exl_50u.dina_control.obs_v7 import load_integral
from projects.exl_50u.dina_control.start_bias import (
    EDGE_MARGIN, FIXED_SLOPE_MAP, bias_map_action, box_normalized, fixed_slope,
    fixed_slope_volts, inverted_voltage_path, start_bias_volts,
)
from projects.exl_50u.dina_control.voltage_step import voltage_step_scale
from projects.exl_50u.dina_control.cs1499_node import OPEN_LOOP, command_matches_old_box

HAVE_CSV = inverted_voltage_path(14488).is_file()
ORIGIN = np.array([-35.83, 16.67, 0.0, 4.74, -178.12, -221.99])


class TestCsVoltageBox(unittest.TestCase):
    def test_rails_zero_action_and_pause_volt(self):
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        self.assertEqual(float(lo[0]), -1499.0)
        self.assertEqual(float(hi[0]), 1499.0)
        self.assertEqual(float(fixed_slope(lo, hi)[0]), 1499.0)
        low = fixed_slope_volts(np.array([-1.0, 0, 0, 0, 0, 0]), ORIGIN, lo, hi)
        high = fixed_slope_volts(np.array([1.0, 0, 0, 0, 0, 0]), ORIGIN, lo, hi)
        self.assertAlmostEqual(float(low[0]), -1499.0, places=2)
        self.assertAlmostEqual(float(high[0]), 1463.17, places=2)
        self.assertEqual(zero_volt_action()[0], 0.0)
        np.testing.assert_allclose(fixed_slope_volts(np.zeros(6), ORIGIN, lo, hi), ORIGIN)

        pause = float(load_integral()["pause_volt"])
        self.assertEqual(pause, 0.98)
        width = float(hi[0] - lo[0])
        upper = float(lo[0] + (pause + 1.0) * 0.5 * width)
        lower = float(lo[0] + (-pause + 1.0) * 0.5 * width)
        self.assertAlmostEqual(upper, 1469.0, delta=0.05)
        self.assertAlmostEqual(lower, -1469.0, delta=0.05)

    def test_scale_stays_48_and_the_origin_numbers_match_the_table(self):
        scale = voltage_step_scale(ACTION_MIN, ACTION_MAX)
        np.testing.assert_allclose(scale, [48.0, 13.8, 10.3, 10.3, 20.9, 20.9])
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        pad = EDGE_MARGIN * (hi - lo)
        self.assertAlmostEqual(float(lo[0] + pad[0]), -1439.0, delta=0.05)
        self.assertAlmostEqual(float(hi[0] - pad[0]), 1439.0, delta=0.05)
        action = bias_map_action(FIXED_SLOPE_MAP, np.zeros(6), ORIGIN, lo, hi)
        self.assertAlmostEqual(float(action[0]), 0.024, delta=0.001)
        norm = box_normalized(ORIGIN, lo, hi)
        self.assertAlmostEqual(float(norm[0]), -0.024, delta=0.001)
        self.assertEqual(zero_volt_action()[0], 0.0)

    @unittest.skipUnless(HAVE_CSV, "DINA inverted_voltage csv 不在本机")
    def test_recorded_origin_is_minus_35_83(self):
        bias = start_bias_volts(14488, 700)
        self.assertAlmostEqual(float(bias[0]), -35.83, places=2)

    def test_open_loop_command_matches_the_old_box_every_millisecond(self):
        checked = command_matches_old_box(ORIGIN)
        expected = sum(int(end) - int(start) + 1 for _shot, start, _seeds, end, _stop in OPEN_LOOP)
        self.assertEqual(checked, expected)
        self.assertEqual(checked, 3948)

    def test_run_meta_records_the_box_and_rejects_a_mismatch(self):
        from projects.exl_50u.dina_control.profiles import (
            apply_run_meta, build_config, current_voltage_box,
        )

        keys = (
            "DINA_RESULTS_DIR", "DINA_PLANT_MODE", "DINA_NUM_PLANTS",
            "DINA_BUDGET_STEPS", "DINA_TRAIN_BATCH", "DINA_E1_FROM_ITERATION",
            "DINA_NUM_ITERS",
        )
        saved = {key: os.environ.get(key) for key in keys}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(
                    profile="smoke-surrogate", seed=0, run_tag="cs1499",
                    start_plants=False, record=True)
                meta_path = Path(cfg.run_dir) / "run_meta.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                box = current_voltage_box()
                self.assertEqual(meta["action_min"], box["action_min"])
                self.assertEqual(meta["action_max"], box["action_max"])
                self.assertEqual(meta["voltage_step_scale"], box["voltage_step_scale"])
                self.assertEqual(meta["action_max"][0], 1499.0)
                apply_run_meta(cfg, cfg.run_dir)

                meta["action_max"] = list(meta["action_max"])
                meta["action_max"][0] = 100.0
                meta_path.write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaises(ValueError) as mismatched:
                    apply_run_meta(cfg, cfg.run_dir)
                self.assertIn("action_max", str(mismatched.exception))

                for key in ("action_min", "action_max", "voltage_step_scale"):
                    meta.pop(key, None)
                meta_path.write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaises(ValueError) as missing:
                    apply_run_meta(cfg, cfg.run_dir)
                self.assertIn("缺少", str(missing.exception))
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
