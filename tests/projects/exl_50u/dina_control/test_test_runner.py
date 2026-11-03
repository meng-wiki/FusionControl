#!/usr/bin/env python3
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.test_runner import run_test


class _FakePlant:
    def __init__(self):
        self.t = 700.0
        self.ip = 400000.0
        self.last_action = None

    def reset(self, shot=14079, **kwargs):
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
            "Ip": self.ip, "Rmin": 0.27, "Rmax": 1.16, "kappa": 1.5,
            "time_ms": self.t, "I_PF": [0.0] * 12, "failure": False,
        }

    def close(self):
        return None


class TestTestRunnerUnits(unittest.TestCase):
    def test_ip_is_physical_and_zero_action_is_zero_volts(self):
        plant = _FakePlant()
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DINA_ACTION_BIAS"] = "0"
            try:
                rows = run_test(
                    "", plant_mode="off", max_steps=5, eval_seed=0,
                    out_dir=tmp, engine=plant,
                )
            finally:
                os.environ.pop("DINA_ACTION_BIAS", None)
            ip = np.array([row["Ip"] for row in rows])
            err = np.array([row["Ip_err"] for row in rows])
            self.assertTrue(np.all((ip > 100.0) & (ip < 800.0)))
            self.assertTrue(np.all(np.abs(err) < 500.0))
            self.assertLess(abs(rows[0]["V_CS"]), 1.0)
            self.assertTrue((Path(tmp) / "summary.json").is_file())
            self.assertTrue((Path(tmp) / "episode.csv").is_file())


if __name__ == "__main__":
    unittest.main()
