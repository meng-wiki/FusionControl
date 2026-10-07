#!/usr/bin/env python3
"""In-process plant session checks (no Docker / no libdina step)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

DINA_PYTHON = Path(__file__).resolve().parents[5] / "DINA" / "python"
sys.path.insert(0, str(DINA_PYTHON / "exl-50U"))
sys.path.insert(0, str(DINA_PYTHON / "core"))

import plant_server  # noqa: E402


class FakeDina:
    def __init__(self, *args, **kwargs):
        self.t = 700.0
        self.ip = 4.0e5
        self.masks = []

    def set_ramp_resume(self, flag):
        self.flag = flag

    def init(self):
        return None

    def step(self, tpl_target=0.0, tt_dw=0.0, pf_voltages=None,
             curr_drive_mask=None):
        self.masks.append(np.asarray(curr_drive_mask))
        self.t += 1.0
        return {
            "ip_A": self.ip,
            "xleft_m": 0.28,
            "xright_m": 1.17,
            "elong": 1.55,
            "rmag_m": 0.72,
            "zmag_m": 0.01,
            "time_ms": self.t,
            "pf_currents_A": np.zeros(12),
        }


class TestPlantSession(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: os.chdir(self._cwd))
        self.work = Path(self.tmp.name)

    def _prepare(self, shot=14488):
        (self.work / "vs_pid_state.json").write_text(json.dumps({
            "last_t_ms": 700.0,
            "last_error": 0.01,
            "integral": 0.002,
            "d_error_filt": -0.3,
            "last_cmd": 18.0,
        }))
        return self.work

    def test_reset_step_and_second_reset(self):
        session = plant_server.PlantSession(700, suppress_output=True)
        with mock.patch.object(plant_server, "prepare_run_dir",
                               side_effect=lambda *a, **k: self._prepare()), \
             mock.patch.object(plant_server, "_new_dina", FakeDina), \
             mock.patch.object(plant_server, "load_vs_pid_controller") as load_pid:
            from controller import ZeroController, VSPIDController
            pid = VSPIDController(ZeroController(13), num_pf_coils=13)
            pid.load_state({
                "last_t_ms": 700.0, "last_error": 0.01, "integral": 0.002,
                "d_error_filt": -0.3, "last_cmd": 18.0,
            })
            load_pid.return_value = pid
            obs = session.reset(14488)
        self.assertFalse(obs["failure"])
        self.assertAlmostEqual(obs["time_ms"], 701.0)
        self.assertGreater(obs["Ip"], 1e5)
        self.assertGreater(obs["Rmin"], 0.0)
        self.assertGreater(obs["Rmax"], obs["Rmin"])
        self.assertGreater(obs["kappa"], 1.0)
        self.assertEqual(len(session.dina.masks[0]), 13)
        np.testing.assert_allclose(session.dina.masks[0], 0.0)

        obs2 = session.step(np.zeros(11))
        self.assertAlmostEqual(obs2["time_ms"], 702.0)
        self.assertNotEqual(obs2["VS_V"], 999.0)

        with self.assertRaises(RuntimeError):
            session.reset(14795)

    def test_pid_state_loaded_not_zero(self):
        from controller import ZeroController, VSPIDController, load_vs_pid_state
        path = self.work / "vs_pid_state.json"
        src = VSPIDController(ZeroController(13), num_pf_coils=13)
        src._last_t_ms = 699.0
        src._last_error = -0.02
        src._integral = 0.01
        src._d_error_filt = 0.5
        src._last_cmd = 80.0
        path.write_text(json.dumps(src.export_state()))
        restored = VSPIDController(ZeroController(13), num_pf_coils=13)
        load_vs_pid_state(restored, path)
        self.assertEqual(restored.export_state(), src.export_state())
        restored.get_voltages(
            {"time_ms": 700.0, "zmag_m": 0.01}, {"z_ref_m": 0.0})
        # 8 V/ms slew keeps the command near the restored 80 V, not 0
        self.assertGreater(restored._last_cmd, 70.0)
        zero = VSPIDController(ZeroController(13), num_pf_coils=13)
        zero.get_voltages(
            {"time_ms": 700.0, "zmag_m": 0.01}, {"z_ref_m": 0.0})
        self.assertLess(abs(zero._last_cmd), 20.0)
        self.assertNotAlmostEqual(restored._last_cmd, zero._last_cmd)
