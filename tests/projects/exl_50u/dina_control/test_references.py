#!/usr/bin/env python3
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.references import (
    SHOT_14079, ka500_target, ReferenceBook, experiment_csv_path,
)


class TestKa500Table(unittest.TestCase):
    def test_anchors(self):
        t750 = ka500_target(750.0)
        self.assertAlmostEqual(t750[0], 450.0)
        self.assertAlmostEqual(t750[1], 0.31)
        self.assertAlmostEqual(t750[2], 1.205)
        self.assertAlmostEqual(t750[3], 1.9)

        t800 = ka500_target(800.0)
        t900 = ka500_target(900.0)
        np.testing.assert_allclose(t800, [500.0, 0.31, 1.25, 1.9])
        np.testing.assert_allclose(t900, [500.0, 0.31, 1.25, 1.9])

        t1200 = ka500_target(1200.0)
        self.assertAlmostEqual(t1200[0], 375.0)
        self.assertAlmostEqual(t1200[1], 0.27)
        self.assertAlmostEqual(t1200[3], 1.5)

    def test_linear_between_700_and_750(self):
        mid = ka500_target(725.0)
        expected = 0.5 * (ka500_target(700.0) + ka500_target(750.0))
        np.testing.assert_allclose(mid, expected)


class Test14079Refs(unittest.TestCase):
    def test_finite_at_window(self):
        try:
            csv_path = experiment_csv_path(SHOT_14079)
        except FileNotFoundError:
            self.skipTest("14079.csv 不在本机")
        book = ReferenceBook(csv_14079=csv_path)
        for t in (700.0, 1200.0):
            ref = book.target(SHOT_14079, t)
            self.assertEqual(ref.shape, (4,))
            self.assertTrue(np.all(np.isfinite(ref)))
            self.assertGreater(ref[0], 50.0)
            self.assertGreater(ref[1], 0.1)
            self.assertGreater(ref[2], ref[1])
            self.assertGreater(ref[3], 1.0)
        plateau = book.target(SHOT_14079, 900.0)
        self.assertGreater(abs(plateau[0] - 500.0), 20.0)
        self.assertLess(abs(plateau[0] - 400.0), abs(plateau[0] - 500.0))


if __name__ == "__main__":
    unittest.main()
