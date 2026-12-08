#!/usr/bin/env python3
import csv
import tempfile
import unittest
from pathlib import Path


class TestPlotTrainingCurves(unittest.TestCase):
    def test_writes_curve_pngs(self):
        from projects.exl_50u.dina_control.plot_diagnostics import plot_training_curves

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "checkpoints" / "tune" / "trial-0"
            trial.mkdir(parents=True)
            csv_path = trial / "progress.csv"
            fields = [
                "training_iteration",
                "env_runners/episode_return_mean",
                "env_runners/episode_return_max",
                "env_runners/episode_return_min",
                "env_runners/episode_len_mean",
                "info/learner/default_policy/learner_stats/vf_explained_var",
                "info/learner/default_policy/learner_stats/entropy",
                "info/learner/default_policy/learner_stats/kl",
                "num_env_steps_sampled_throughput_per_sec",
            ]
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "training_iteration": 1,
                    "env_runners/episode_return_mean": 400,
                    "env_runners/episode_return_max": 800,
                    "env_runners/episode_return_min": 100,
                    "env_runners/episode_len_mean": 50,
                    "info/learner/default_policy/learner_stats/vf_explained_var": 0.0,
                    "info/learner/default_policy/learner_stats/entropy": 9.0,
                    "info/learner/default_policy/learner_stats/kl": 0.01,
                    "num_env_steps_sampled_throughput_per_sec": 14.0,
                })
            paths = plot_training_curves(root)
            self.assertEqual(len(paths), 6)
            for path in paths:
                self.assertTrue(Path(path).is_file())
                self.assertGreater(Path(path).stat().st_size, 1000)

    def test_best_eval_beats_best_and_latest(self):
        from projects.exl_50u.dina_control.plot_diagnostics import resolve_policy_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("best_eval", "best", "latest"):
                (root / name / "policies").mkdir(parents=True)
            chosen = resolve_policy_path(root, {
                "best": str(root / "best"),
                "latest": str(root / "latest"),
            })
            self.assertEqual(Path(chosen).name, "best_eval")
            (root / "best_eval").rename(root / "best_eval_off")
            chosen = resolve_policy_path(root, {
                "best": str(root / "best"),
                "latest": str(root / "latest"),
            })
            self.assertEqual(Path(chosen).name, "best")
