#!/usr/bin/env python3
"""Full S0 smoke. Enable with RUN_SMOKE=1; it starts Ray and takes a few minutes."""
import os
import unittest


@unittest.skipUnless(os.environ.get("RUN_SMOKE"), "set RUN_SMOKE=1 to run the surrogate smoke")
class TestSmokeS0(unittest.TestCase):
    def test_s0_pipeline(self):
        from projects.exl_50u.dina_control.smoke_pipeline import main
        with self.assertRaises(SystemExit) as caught:
            main(["--tier", "s0", "--keep"])
        self.assertEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
