#!/usr/bin/env python3
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.references import (
    EVAL_SHOT, SHOT_14079, TEST_SHOT, TRAIN_SHOTS, ka14795_target, ka20561_target,
    ka500_target, ReferenceBook, experiment_csv_path,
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


class Test14795Table(unittest.TestCase):
    def test_anchors_hold_flat_after_1100(self):
        np.testing.assert_allclose(ka14795_target(500.0), [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(ka14795_target(600.0), [260.0, 0.27, 1.03, 1.50])
        np.testing.assert_allclose(ka14795_target(700.0), [400.0, 0.27, 1.16, 1.50])
        np.testing.assert_allclose(ka14795_target(750.0), [450.0, 0.31, 1.205, 1.90])
        np.testing.assert_allclose(ka14795_target(800.0), [500.0, 0.31, 1.25, 1.90])
        flat = np.array([500.0, 0.31, 1.25, 1.90])
        for t in (1100.0, 1150.0, 1180.0, 1200.0):
            np.testing.assert_allclose(ka14795_target(t), flat)
        mid = ka14795_target(725.0)
        expected = 0.5 * (ka14795_target(700.0) + ka14795_target(750.0))
        np.testing.assert_allclose(mid, expected)

    def test_only_14795_leaves_the_training_table(self):
        book = ReferenceBook()
        flat = np.array([500.0, 0.31, 1.25, 1.90])
        np.testing.assert_allclose(book.target(EVAL_SHOT, 1200.0), flat)
        self.assertGreater(abs(book.target(EVAL_SHOT, 1200.0)[0] - ka500_target(1200.0)[0]), 100.0)
        for shot in TRAIN_SHOTS:
            np.testing.assert_allclose(book.target(shot, 1200.0), ka500_target(1200.0))
            self.assertAlmostEqual(float(book.target(shot, 1200.0)[0]), 375.0)
        np.testing.assert_allclose(book.target(TEST_SHOT, 1100.0), ka20561_target(1100.0))
        np.testing.assert_allclose(book.target(TEST_SHOT, 1150.0), ka20561_target(1150.0))
        for shot in TRAIN_SHOTS + (EVAL_SHOT,):
            np.testing.assert_allclose(book.target(shot, 800.0), ka500_target(800.0))


class Test20561Table(unittest.TestCase):
    def test_anchors_and_linear_fill(self):
        np.testing.assert_allclose(ka20561_target(500.0), [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(ka20561_target(600.0), [300.0, 0.27, 1.03, 1.90])
        np.testing.assert_allclose(ka20561_target(650.0), [400.0, 0.27, 1.16, 1.90])
        np.testing.assert_allclose(ka20561_target(680.0), [500.0, 0.31, 1.205, 1.90])
        np.testing.assert_allclose(ka20561_target(700.0), [500.0, 0.31, 1.25, 1.90])
        np.testing.assert_allclose(ka20561_target(1100.0), [500.0, 0.31, 1.25, 1.90])
        np.testing.assert_allclose(ka20561_target(1150.0), [500.0, 0.31, 1.25, 1.90])
        mid = ka20561_target(625.0)
        expected = 0.5 * (ka20561_target(600.0) + ka20561_target(650.0))
        np.testing.assert_allclose(mid, expected)
        np.testing.assert_allclose(mid, [350.0, 0.27, 1.095, 1.90])
        ramp = ka20561_target(665.0)
        np.testing.assert_allclose(ramp, [450.0, 0.29, 1.1825, 1.90])
        np.testing.assert_allclose(ka20561_target(900.0), [500.0, 0.31, 1.25, 1.90])

    def test_shot_20561_does_not_read_the_500ka_table(self):
        book = ReferenceBook()
        own = book.target(TEST_SHOT, 600.0)
        shared = ka500_target(600.0)
        np.testing.assert_allclose(own, ka20561_target(600.0))
        self.assertGreater(abs(own[0] - shared[0]), 20.0)
        for shot in TRAIN_SHOTS + (EVAL_SHOT,):
            np.testing.assert_allclose(book.target(shot, 800.0), ka500_target(800.0))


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
