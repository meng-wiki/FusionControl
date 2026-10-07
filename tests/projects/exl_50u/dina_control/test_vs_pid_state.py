#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

DINA_CORE = Path(__file__).resolve().parents[5] / "DINA" / "python" / "core"
sys.path.insert(0, str(DINA_CORE))

from controller import (  # noqa: E402
    ZeroController, VSPIDController, save_vs_pid_state, load_vs_pid_state,
)


class TestVsPidState(unittest.TestCase):
    def test_export_load_roundtrip(self):
        pid = VSPIDController(ZeroController(13), num_pf_coils=13)
        pid._last_t_ms = 700.0
        pid._last_error = 0.012
        pid._integral = 0.003
        pid._d_error_filt = -0.4
        pid._last_cmd = 27.5
        dumped = pid.export_state()
        other = VSPIDController(ZeroController(13), num_pf_coils=13)
        other.load_state(dumped)
        self.assertEqual(other._last_t_ms, 700.0)
        self.assertAlmostEqual(other._last_error, 0.012)
        self.assertAlmostEqual(other._integral, 0.003)
        self.assertAlmostEqual(other._d_error_filt, -0.4)
        self.assertAlmostEqual(other._last_cmd, 27.5)

    def test_resume_first_step_keeps_slew_memory(self):
        pid = VSPIDController(ZeroController(13), num_pf_coils=13)
        pid._last_t_ms = 699.0
        pid._last_error = -0.02
        pid._integral = 0.01
        pid._d_error_filt = 0.5
        pid._last_cmd = 80.0
        other = VSPIDController(ZeroController(13), num_pf_coils=13)
        other.load_state(pid.export_state())
        self.assertEqual(other.export_state(), pid.export_state())
        other.get_voltages(
            {"time_ms": 700.0, "zmag_m": 0.01}, {"z_ref_m": 0.0})
        self.assertGreater(other._last_cmd, 70.0)
        fresh = VSPIDController(ZeroController(13), num_pf_coils=13)
        fresh.get_voltages(
            {"time_ms": 700.0, "zmag_m": 0.01}, {"z_ref_m": 0.0})
        self.assertLess(abs(fresh._last_cmd), 20.0)
        self.assertNotAlmostEqual(other._last_cmd, fresh._last_cmd)

    def test_json_file_roundtrip(self):
        pid = VSPIDController(ZeroController(13), num_pf_coils=13)
        pid._last_t_ms = 699.0
        pid._last_error = -0.02
        pid._integral = 0.01
        pid._d_error_filt = 0.5
        pid._last_cmd = -8.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vs_pid_state.json"
            save_vs_pid_state(pid, path)
            payload = json.loads(path.read_text())
            self.assertIn("integral", payload)
            restored = VSPIDController(ZeroController(13), num_pf_coils=13)
            load_vs_pid_state(restored, path)
            self.assertEqual(restored.export_state(), pid.export_state())


if __name__ == "__main__":
    unittest.main()
