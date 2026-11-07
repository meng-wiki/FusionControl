"""Round 10: L1 back to 1200 ms, lower offset scales, decay waits for survival."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import horizon_for, level_spec
from projects.exl_50u.dina_control.default_ray import LR_FAIL_GATE, LR_RULE, lr_decay_start, lr_for_step
from projects.exl_50u.dina_control.diagnostics import (
    _diag_row, commit_episode, fail_ms_p50, fail_times_from_result, new_fail_times, note_step,
)
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.start_bias import START_OFFSET_V
from projects.exl_50u.dina_control.supervise_20561 import _fail_span
from projects.exl_50u.dina_control.train_callback import consider_lr_decay

EXPECTED_BIAS = np.array([-35.83, 16.68, 0.0, 4.74, -178.12, -221.99])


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
        "train_shots": [14488],
        "base_max_steps": 200,
        "full_max_steps": 540,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "curriculum_mode": "gated",
        "curriculum_level": 0.0,
        "start_ms_choices": [700],
        "physics_dr": {"enabled": True, "client": True, "vs_pid": False, "dina": False, "scale": 1.0},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "pf34_enabled": True,
        "ignore_curriculum_file": True,
        "seed": 1,
        "cutoff_ms": 1200.0,
    }
    cfg.update(extra)
    return cfg


class TestRound10(unittest.TestCase):
    def test_horizons_are_200_500_500_500(self):
        self.assertEqual([horizon_for(level) for level in (0.0, 0.5, 0.75, 1.0)], [200, 500, 500, 500])
        self.assertEqual(level_spec(0.5)["horizon_end_ms"], 1200)
        self.assertEqual(
            [level_spec(level)["start_offset_amp"] for level in (0.0, 0.5, 0.75, 1.0)],
            [0.25, 0.5, 0.75, 1.0],
        )
        for level, steps in ((0.0, 200), (0.5, 500), (0.75, 500), (1.0, 500)):
            sim = DinaSimulator("h", _cfg(_Plant(), curriculum_level=level))
            sim.reset()
            self.assertEqual(sim.max_steps, steps)

    def test_offset_half_widths_and_eval_stays_zero(self):
        limits = {
            0.0: (37.5, 18.75),
            0.5: (75.0, None),
            0.75: (112.5, None),
            1.0: (150.0, None),
        }
        for level, (cap, mean) in limits.items():
            sim = DinaSimulator(f"off{level}", _cfg(_Plant(), curriculum_level=level))
            draws = np.stack([sim._sample_start_offset() for _ in range(20_000)])
            self.assertLessEqual(float(np.max(np.abs(draws[:, 0]))), cap)
            self.assertGreater(float(np.max(np.abs(draws[:, 0]))), cap * 0.95)
            if mean is not None:
                self.assertAlmostEqual(float(np.mean(np.abs(draws[:, 0]))), mean, delta=0.5)
            np.testing.assert_allclose(draws[:, 2], 0.0)
        for shot in (14488, 14795, 20561):
            sim = DinaSimulator("bias", _cfg(
                _Plant(), shot=shot, fixed_shot=shot, is_evaluation=True,
                physics_dr={"enabled": False},
            ))
            _obs, info = sim.reset()
            np.testing.assert_allclose(info["start_offset"], np.zeros(6), atol=1e-8)
            np.testing.assert_allclose(sim.bias_volts, EXPECTED_BIAS, atol=0.01)
        np.testing.assert_allclose(START_OFFSET_V, (150.0, 60.0, 0.0, 20.0, 40.0, 100.0))

    def test_decay_waits_for_the_fail_gate(self):
        self.assertEqual(LR_FAIL_GATE, 0.30)
        self.assertEqual(LR_RULE["fail_gate"], 0.30)
        self.assertEqual(lr_decay_start(100_000, None, 170_000), 170_000)
        self.assertEqual(lr_decay_start(100_000, None, 130_000), 140_000)
        self.assertEqual(lr_decay_start(100_000, 150_000), 150_000)
        self.assertIsNone(lr_decay_start(100_000, None, None))
        self.assertAlmostEqual(lr_for_step(500_000, None), 3e-4)

        early, early_d = consider_lr_decay(100_000, None, None, 130_000, 0.75, [0.2] * 20)
        self.assertIsNone(early)
        self.assertIsNone(early_d)
        locked, origin = consider_lr_decay(100_000, None, None, 140_000, 0.75, [0.2] * 20)
        self.assertEqual((locked, origin), (140_000, 140_000))
        late, late_d = consider_lr_decay(100_000, None, None, 170_000, 0.75, [0.30] * 20)
        self.assertEqual((late, late_d), (170_000, 170_000))
        held, held_d = consider_lr_decay(100_000, None, 140_000, 200_000, 0.75, [0.90] * 20)
        self.assertEqual((held, held_d), (140_000, 140_000))
        sick, sick_d = consider_lr_decay(100_000, None, None, 187_840, 0.75, [0.78] * 20)
        self.assertIsNone(sick)
        self.assertIsNone(sick_d)
        self.assertAlmostEqual(lr_for_step(187_840, sick_d), 3e-4)
        short, short_d = consider_lr_decay(100_000, None, None, 170_000, 0.75, [0.1] * 19)
        self.assertIsNone(short)
        self.assertIsNone(short_d)
        by_l2, by_l2_d = consider_lr_decay(100_000, 150_000, None, 150_000, 1.0, [0.78] * 20)
        self.assertIsNone(by_l2)
        self.assertEqual(by_l2_d, 150_000)

    def test_diag_records_the_gate_and_failure_median(self):
        self.assertEqual(new_fail_times([900.0, 910.0], [900.0, 910.0, 1150.0]), [1150.0])
        self.assertEqual(new_fail_times([], [1000.0]), [1000.0])
        groups = [[1000.0, 1100.0] for _ in range(10)] + [[1200.0, 1300.0] for _ in range(10)]
        self.assertAlmostEqual(fail_ms_p50(groups), 1150.0)
        self.assertTrue(np.isnan(fail_ms_p50([[] for _ in range(20)])))
        result = {"env_runners": {"hist_stats": {"diag_fail_ms": [1050.0, 1060.0]}}}
        self.assertEqual(fail_times_from_result(result), [1050.0, 1060.0])
        row = _diag_row({"dina": {"lr_decay_gate_fail": 0.25, "fail_ms_p50": 1104.0}}, 3, [])
        self.assertAlmostEqual(row["lr_decay_gate_fail"], 0.25)
        self.assertAlmostEqual(row["fail_ms_p50"], 1104.0)

        class Episode:
            def __init__(self):
                self.user_data = {}
                self.custom_metrics = {}
                self.hist_data = {}
                self.length = 40
                self.info = {
                    "failure": True, "failure_reason": "disruption",
                    "time_ms": 1111.0, "start_ms": 700,
                }

            def last_info_for(self):
                return self.info

        episode = Episode()
        note_step(episode)
        commit_episode(episode)
        self.assertEqual(episode.hist_data["diag_fail_ms"], [1111.0])

    def test_fail_span_reports_both_ends(self):
        self.assertEqual(_fail_span([
            {"survive_full": 1}, {"survive_full": 1},
        ]), "活满 2/2")
        self.assertIn("1058", _fail_span([
            {"survive_full": 0, "disrupt_ms": 1058},
            {"survive_full": 0, "disrupt_ms": 1071},
        ]))
        self.assertIn("1071", _fail_span([
            {"survive_full": 0, "disrupt_ms": 1058},
            {"survive_full": 0, "disrupt_ms": 1071},
        ]))

    def test_run_meta_records_round10_marks(self):
        from projects.exl_50u.dina_control.profiles import build_config

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DINA_RESULTS_DIR"] = tmp
            try:
                cfg = build_config(
                    profile="smoke-surrogate", seed=0, run_tag="r10meta",
                    start_plants=False, record=True,
                )
            finally:
                os.environ.pop("DINA_RESULTS_DIR", None)
            meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["start_offset"]["level_scale"], {
            "L0": 0.25, "L1": 0.5, "L1.5": 0.75, "L2": 1.0,
        })
        self.assertEqual(meta["curriculum"]["L1"]["horizon_end_ms"], 1200)
        self.assertEqual(meta["lr_rule"]["fail_gate"], 0.30)
        self.assertIn("fail<=0.30", meta["lr_rule"]["origin"])


if __name__ == "__main__":
    unittest.main()
