"""Round 12: heavier 660 sampling, fixed learning-rate origin, diagnostic ē."""
import csv
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import START_WEIGHTS, start_weights_for
from projects.exl_50u.dina_control.default_ray import lr_decay_start, lr_for_step
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.eval_watcher import ebar_by_start, subgroup_ebar
from projects.exl_50u.dina_control.evaluate_suite import FAST_STARTS, TEST_20561
from projects.exl_50u.dina_control.train_callback import consider_lr_decay

R11_EVAL = Path(
    "/home/nkuai/data/workarea/dina-20561-r11-results/DINA_RAY/"
    "p20561r11_s0_fa7357c3/eval_node"
)


class _Plant:
    def reset(self, shot=14488, checkpoint_ms=700, **kwargs):
        return {"Ip": 400000.0, "Rmin": 0.85, "Rmax": 1.25, "kappa": 1.2,
                "time_ms": float(checkpoint_ms), "I_PF": [0.0] * 12, "failure": False}

    def step(self, action=None, **kwargs):
        return self.reset()


def _cfg(**extra):
    cfg = {
        "engine": _Plant(),
        "obs_version": "v7",
        "action_dim": 6,
        "train_shots": [14488, 14793, 14794],
        "base_max_steps": 200,
        "full_max_steps": 540,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "curriculum_mode": "linear_steps",
        "curriculum_level": 0.0,
        "start_ms_choices": [660, 700, 720, 740],
        "physics_dr": {"enabled": False},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "pf34_enabled": True,
        "ignore_curriculum_file": True,
        "seed": 0,
        "cutoff_ms": 1200.0,
    }
    cfg.update(extra)
    return cfg


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class TestRound12(unittest.TestCase):
    def test_training_start_weights(self):
        self.assertEqual(START_WEIGHTS, {660: 0.40, 700: 0.20, 720: 0.20, 740: 0.20})
        narrowed = start_weights_for([660, 700])
        self.assertAlmostEqual(float(narrowed[0]), 0.40 / 0.60)
        self.assertAlmostEqual(float(narrowed[1]), 0.20 / 0.60)
        sim = DinaSimulator("draw", _cfg())
        shots, starts = [], []
        for _ in range(20_000):
            _obs, info = sim.reset()
            shots.append(int(info["shot"]))
            starts.append(int(info["start_ms"]))
        for shot in (14488, 14793, 14794):
            self.assertAlmostEqual(shots.count(shot) / len(shots), 1.0 / 3.0, delta=0.01)
        for start, weight in START_WEIGHTS.items():
            self.assertAlmostEqual(starts.count(start) / len(starts), weight, delta=0.01)
        held = DinaSimulator("eval", _cfg(
            shot=14795, fixed_shot=14795, is_evaluation=True,
            train_shots=[14795], start_ms_override=720,
        ))
        _obs, info = held.reset()
        self.assertEqual(int(info["start_ms"]), 720)
        for start, _seed in FAST_STARTS:
            pinned = DinaSimulator("fast", _cfg(
                shot=14795, fixed_shot=14795, is_evaluation=True,
                train_shots=[14795], start_ms_override=start,
            ))
            _obs, info = pinned.reset()
            self.assertEqual(int(info["start_ms"]), int(start))

    def test_learning_rate_is_fixed(self):
        for step in (200_000, 275_000, 320_000):
            self.assertEqual(lr_decay_start(step), 260_000)
        self.assertIsNone(lr_decay_start(None))
        for window in ([0.1] * 20, [0.9] * 20, [0.5] * 3):
            locked, origin = consider_lr_decay(None, 260_000, window)
            self.assertEqual((locked, origin), (260_000, 260_000))
        before, before_d = consider_lr_decay(None, 259_000, [0.0] * 20)
        self.assertIsNone(before)
        self.assertIsNone(before_d)
        self.assertAlmostEqual(lr_for_step(260_000, 260_000), 3e-4)
        self.assertAlmostEqual(lr_for_step(320_000, 260_000), 2e-4)
        self.assertAlmostEqual(lr_for_step(380_000, 260_000), 1e-4)
        self.assertAlmostEqual(lr_for_step(600_000, 260_000), 3e-5)

    def test_subgroup_ebar_matches_round11(self):
        early = _rows(R11_EVAL / "checkpoint_000047" / "val.csv")
        late = _rows(R11_EVAL / "checkpoint_000071" / "val.csv")
        self.assertAlmostEqual(subgroup_ebar(early, (700, 720, 740)), 0.02225, delta=2e-5)
        self.assertAlmostEqual(subgroup_ebar(early, (700, 740)), 0.02240, delta=2e-5)
        self.assertAlmostEqual(subgroup_ebar(late, (700, 720, 740)), 0.02224, delta=2e-5)
        self.assertAlmostEqual(subgroup_ebar(late, (700, 740)), 0.02255, delta=2e-5)
        early_by = ebar_by_start(early)
        self.assertAlmostEqual(early_by[660], 0.02762, delta=2e-5)
        self.assertNotIn(660, ebar_by_start(late))
        self.assertEqual(TEST_20561, ((700, 302, "T3"), (740, 304, "T3")))

    def test_subgroup_is_empty_when_a_start_dies(self):
        rows = [
            {"start_ms": 700, "survive_full": 1, "e_bar": 0.02},
            {"start_ms": 720, "survive_full": 0, "e_bar": "nan"},
            {"start_ms": 740, "survive_full": 1, "e_bar": 0.03},
        ]
        self.assertEqual(subgroup_ebar(rows, (700, 720, 740)), "")
        self.assertAlmostEqual(subgroup_ebar(rows, (700, 740)), 0.025)
        self.assertTrue(np.isnan(float("nan")))


if __name__ == "__main__":
    unittest.main()
