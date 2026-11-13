"""Paper protocol: five training starts and a 5/5 fast-eval gate."""
import os
import unittest

import numpy as np

from projects.exl_50u.dina_control.curriculum import ALL_STARTS, START_WEIGHTS
from projects.exl_50u.dina_control.default_ray import _start_ms_from_env
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.evaluate_suite import FAST_STARTS, fast_eval_specs
from projects.exl_50u.dina_control.selection import note_fast_eval, select_candidates
from projects.exl_50u.dina_control.train import _build_parser


class _Plant:
    def reset(self, shot=14488, checkpoint_ms=700, **kwargs):
        return {
            "Ip": 400000.0, "Rmin": 0.85, "Rmax": 1.25, "kappa": 1.2,
            "time_ms": float(checkpoint_ms), "I_PF": [0.0] * 12, "failure": False,
        }

    def step(self, action=None, **kwargs):
        return self.reset()


def _cfg():
    return {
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
        "start_ms_choices": list(ALL_STARTS),
        "physics_dr": {"enabled": False},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "pf34_enabled": True,
        "ignore_curriculum_file": True,
        "seed": 0,
        "cutoff_ms": 1200.0,
    }


class TestPaperFiveStarts(unittest.TestCase):
    def test_defaults_list_the_five_starts(self):
        self.assertEqual(ALL_STARTS, (660, 680, 700, 720, 740))
        self.assertEqual(START_WEIGHTS, {660: 0.20, 680: 0.20, 700: 0.20, 720: 0.20, 740: 0.20})
        saved = os.environ.pop("DINA_START_MS", None)
        try:
            self.assertEqual(_start_ms_from_env(), [660, 680, 700, 720, 740])
        finally:
            if saved is not None:
                os.environ["DINA_START_MS"] = saved
        self.assertEqual(_build_parser().get_default("start_ms"), "660,680,700,720,740")

    def test_training_reset_draws_each_start_near_one_fifth(self):
        sim = DinaSimulator("paper-draw", _cfg())
        starts = []
        for _ in range(20_000):
            _obs, info = sim.reset()
            starts.append(int(info["start_ms"]))
        for start in ALL_STARTS:
            share = starts.count(start) / len(starts)
            self.assertAlmostEqual(share, 0.20, delta=0.015)

    def test_fast_eval_pairs_five_starts_with_the_paper_seeds(self):
        specs = fast_eval_specs()
        paired = [(int(spec["start_ms"]), int(spec["eval_seeds"][0])) for spec in specs]
        self.assertEqual(paired, list(FAST_STARTS))
        self.assertEqual(paired, [(660, 101), (680, 105), (700, 102), (720, 103), (740, 104)])
        self.assertTrue(all(int(spec["max_steps"]) == 200 for spec in specs))
        self.assertTrue(all(spec["apply_noise"] for spec in specs))

    def test_best_refreshes_only_when_five_of_five_survive(self):
        missed = note_fast_eval(None, env_steps=19_200, iteration=20, e4=0.01, n_alive=4)
        self.assertIsNone(missed["best_e4"])
        explicit = note_fast_eval(
            None, env_steps=19_200, iteration=20, e4=0.01, n_alive=4, n_total=5)
        self.assertIsNone(explicit["best_e4"])
        full = note_fast_eval(explicit, env_steps=19_200, iteration=20, e4=0.02, n_alive=5)
        self.assertAlmostEqual(full["best_e4"], 0.02)
        held = note_fast_eval(full, env_steps=38_400, iteration=40, e4=0.01, n_alive=4)
        self.assertAlmostEqual(held["best_e4"], 0.02)
        self.assertEqual(held["best_iteration"], 20)

    def test_missing_n_total_counts_as_five_when_picking(self):
        rows = [{
            "checkpoint": "/ckpt/partial", "iteration": 400, "e4": 0.01,
            "n_alive": 4, "p_dv": 1.0,
        }]
        rows.extend({
            "checkpoint": f"/ckpt/full{index}",
            "iteration": 420 + 20 * index,
            "e4": 0.03 + 0.01 * index,
            "n_alive": 5,
            "p_dv": 1.0,
        } for index in range(4))
        chosen = [row["checkpoint"] for row in select_candidates(rows) if row["source"] == "core"]
        self.assertEqual(chosen, [f"/ckpt/full{index}" for index in range(4)])
        self.assertNotIn("/ckpt/partial", chosen)


if __name__ == "__main__":
    unittest.main()
