"""Round 11: three shots, four starts, linear schedule, heavier shape bias."""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import (
    offset_amp, progress, terminal_penalty,
)
from projects.exl_50u.dina_control.default_ray import lr_decay_start
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.references import cutoff_for_shot
from projects.exl_50u.dina_control.rewards import bias_penalty
from projects.exl_50u.dina_control.train_callback import consider_lr_decay

EXPECTED_BIAS = np.array([-35.83, 16.68, 0.0, 4.74, -178.12, -221.99])
SHOTS = (14488, 14793, 14794)
STARTS = (660, 700, 720, 740)


class _Plant:
    def reset(self, shot=14488, checkpoint_ms=700, **kwargs):
        return {"Ip": 400000.0, "Rmin": 0.85, "Rmax": 1.25, "kappa": 1.2,
                "time_ms": float(checkpoint_ms), "I_PF": [0.0] * 12, "failure": False}

    def step(self, action=None, **kwargs):
        return self.reset()


def _cfg(plant, **extra):
    cfg = {
        "engine": plant,
        "obs_version": "v7",
        "action_dim": 6,
        "train_shots": list(SHOTS),
        "base_max_steps": 200,
        "full_max_steps": 540,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "curriculum_mode": "linear_steps",
        "curriculum_level": 0.0,
        "start_ms_choices": list(STARTS),
        "physics_dr": {"enabled": True, "client": True, "vs_pid": True, "dina": True, "scale": 1.0},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "pf34_enabled": True,
        "ignore_curriculum_file": True,
        "seed": 1,
        "cutoff_ms": 1200.0,
    }
    cfg.update(extra)
    return cfg


class TestRound11Schedule(unittest.TestCase):
    def test_progress_offset_and_terminal(self):
        self.assertEqual(progress(0), 0.0)
        self.assertAlmostEqual(progress(140_000), 0.5)
        self.assertEqual(progress(280_000), 1.0)
        self.assertEqual(progress(400_000), 1.0)
        self.assertAlmostEqual(offset_amp(0.0), 0.25)
        self.assertAlmostEqual(offset_amp(0.5), 0.325)
        self.assertAlmostEqual(offset_amp(1.0), 0.40)
        self.assertAlmostEqual(terminal_penalty(0.0), -600.0)
        self.assertAlmostEqual(terminal_penalty(0.5), -1800.0)
        self.assertAlmostEqual(terminal_penalty(1.0), -3000.0)

    def test_horizons(self):
        for start in (660, 700, 720, 740):
            sim = DinaSimulator("h", _cfg(
                _Plant(), fixed_shot=14488, shot=14488, start_ms_override=start,
            ))
            sim.reset()
            self.assertEqual(sim.max_steps, 200)
            self.assertEqual(sim._episode_limit(), 200)
            self.assertEqual(int(sim.start_ms) + 200, {660: 860, 700: 900, 720: 920, 740: 940}[start])
        for start, room in ((660, 480), (700, 440), (720, 420), (740, 400)):
            sim = DinaSimulator("h20561", _cfg(
                _Plant(), fixed_shot=20561, shot=20561, start_ms_override=start,
                train_shots=[20561],
            ))
            sim.reset()
            self.assertEqual(sim.max_steps, 200)
            self.assertEqual(int(round(cutoff_for_shot(20561) - start)), room)

    def test_draws_and_fixed_origin(self):
        sim = DinaSimulator("draw", _cfg(_Plant(), seed=0))
        shots, starts = [], []
        for _ in range(20_000):
            _obs, info = sim.reset()
            shots.append(int(info["shot"]))
            starts.append(int(info["start_ms"]))
            np.testing.assert_allclose(sim.bias_volts, EXPECTED_BIAS, atol=0.01)
        for shot in SHOTS:
            share = shots.count(shot) / len(shots)
            self.assertAlmostEqual(share, 1.0 / 3.0, delta=0.01)
        expected = {660: 0.25, 700: 0.25, 720: 0.25, 740: 0.25}
        for start, target in expected.items():
            share = starts.count(start) / len(starts)
            self.assertAlmostEqual(share, target, delta=0.01)
        for shot in (14488, 14793, 14794, 14795, 20561):
            held = DinaSimulator("eval", _cfg(
                _Plant(), shot=shot, fixed_shot=shot, is_evaluation=True,
                train_shots=[shot],
            ))
            _obs, info = held.reset()
            np.testing.assert_allclose(info["start_offset"], np.zeros(6), atol=1e-8)
            np.testing.assert_allclose(held.bias_volts, EXPECTED_BIAS, atol=0.01)

    def test_learning_rate_gate(self):
        self.assertEqual(lr_decay_start(200_000), 260_000)
        self.assertEqual(lr_decay_start(275_000), 260_000)
        self.assertEqual(lr_decay_start(320_000), 260_000)
        self.assertIsNone(lr_decay_start(None))
        for window in ([0.2] * 20, [0.9] * 20, [0.9] * 3):
            locked, origin = consider_lr_decay(None, 260_000, window)
            self.assertEqual((locked, origin), (260_000, 260_000))
        locked, origin = consider_lr_decay(None, 259_999, [0.0] * 20)
        self.assertEqual((locked, origin), (None, None))
        locked, origin = consider_lr_decay(None, 275_000, [0.9] * 20)
        self.assertEqual((locked, origin), (275_000, 260_000))

    def test_bias_penalty_weights(self):
        self.assertEqual(bias_penalty((2, 2, 2), gate=1), 20.0)
        self.assertEqual(bias_penalty((0.5, 0.5, 0.5), gate=1), 5.0)
        self.assertEqual(bias_penalty((2, 2, 2), gate=0), 0.0)

    def test_run_meta_and_chinese_figures(self):
        from projects.exl_50u.dina_control.profiles import build_config
        from projects.exl_50u.dina_control.scheme_plots_zh import plot_zh

        saved = {key: os.environ.get(key) for key in (
            "DINA_RESULTS_DIR", "DINA_PLANT_MODE", "DINA_NUM_PLANTS", "DINA_SEED", "DINA_PF34",
        )}
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DINA_RESULTS_DIR"] = tmp
            try:
                cfg = build_config(
                    profile="smoke-surrogate", seed=0, run_tag="r11meta",
                    start_plants=False, record=True,
                )
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["train_shots"], [14488, 14793, 14794])
            self.assertEqual(meta["starts"], [660, 680, 700, 720, 740])
            self.assertEqual(meta["schedule"]["end_steps"], 280000)
            self.assertEqual(meta["schedule"]["offset_amp"], [0.25, 0.40])
            self.assertEqual(meta["schedule"]["terminal_penalty"], [-600.0, -3000.0])
            self.assertEqual(meta["bias_coeff"], [2.0, 4.0, 4.0])
            self.assertEqual(meta["start_weights"], {
                "660": 0.2, "680": 0.2, "700": 0.2, "720": 0.2, "740": 0.2,
            })
            self.assertEqual(meta["train_horizon_steps"], 200)
            self.assertEqual(meta["fast_horizon_steps"], 200)
            self.assertEqual(meta["bias_tau_ms"], 30.0)
            self.assertEqual(meta["lr_rule"]["origin"], "fixed 260000")
            self.assertEqual(meta["action_origin"]["shot"], 14488)
            self.assertEqual(meta["action_origin"]["ms"], 700)
            self.assertIn("260000", meta["lr_rule"]["origin"])
            run = Path(cfg.run_dir)
            with (run / "diag.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "return_mean", "percent_reward", "bias_pen_mean",
                    "entropy", "kl", "cur_kl_coeff", "vf_loss", "vf_explained_var",
                    "disrupt_rate", "coil_limit_rate", "plant_error_rate", "fail_rate",
                    "episode_len_mean", "full_horizon_frac", "reach_800_frac",
                    "offset_amp", "terminal_penalty", "lr", "lr_decay_start",
                    "bias_m_abs_kappa", "bias_m_abs_rmax",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 9600, "return_mean": 10, "percent_reward": 40,
                    "bias_pen_mean": 1, "entropy": -2, "kl": 0.01, "cur_kl_coeff": 0.2,
                    "vf_loss": 0.5, "vf_explained_var": 0.4, "disrupt_rate": 0.1,
                    "coil_limit_rate": 0.0, "plant_error_rate": 0.0, "fail_rate": 0.2,
                    "episode_len_mean": 400, "full_horizon_frac": 0.8, "reach_800_frac": 0.9,
                    "offset_amp": 0.27, "terminal_penalty": -680, "lr": 3e-4,
                    "lr_decay_start": "", "bias_m_abs_kappa": 0.4, "bias_m_abs_rmax": 0.5,
                })
            written = plot_zh(run)
            self.assertEqual(len(written), 11)
            for path in written:
                self.assertTrue(Path(path).is_file())
                self.assertGreater(Path(path).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
