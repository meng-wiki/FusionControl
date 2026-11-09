"""Round 14 fast-eval diagnostics that do not stop. The live softplus bad is 0.050."""
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.eval_watcher import apply_fast_eval
from projects.exl_50u.dina_control.evaluate_suite import summarize_episode
from projects.exl_50u.dina_control.selection import note_fast_eval

R13_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r13-results/DINA_RAY/"
    "p20561r13_s0_94af775a/eval_node/val_history.csv"
)


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _episode_row(index, rmax, ipf):
    return {
        "time_ms": 660.0 + index,
        "Ip": 500.0,
        "Ip_ref": 500.0,
        "Rmin": 0.30,
        "Rmin_ref": 0.30,
        "Rmax": rmax,
        "Rmax_ref": 1.25,
        "kappa": 1.80,
        "kappa_ref": 1.80,
        "failure": False,
        "reward": 0.5,
        "I_PF3": ipf,
    }


class TestRound14(unittest.TestCase):
    def test_ramp_bias_and_pf3_slope(self):
        rows = [_episode_row(index, 1.25 + 0.050, 10.0 * index) for index in range(60)]
        out = summarize_episode(rows, max_steps=len(rows))
        self.assertAlmostEqual(out["bias_rmax_ramp_mm"], -50.0, places=6)
        self.assertAlmostEqual(out["bias_rmin_ramp_mm"], 0.0, places=6)
        self.assertAlmostEqual(out["mae_rmax_mm_first20"], 50.0, places=6)
        self.assertAlmostEqual(out["pf3_slope_A_per_ms"], 10.0, places=6)
        self.assertTrue(np.isnan(out["pf3_ratio_end"]))
        long = [_episode_row(index, 1.25, 6000.0) for index in range(200)]
        reached = summarize_episode(long, max_steps=200)
        self.assertAlmostEqual(reached["pf3_ratio_end"], 0.5, places=6)
        self.assertAlmostEqual(reached["pf3_slope_A_per_ms"], 0.0, places=6)

    def test_diagnostics_do_not_move_e1_e3_or_best(self):
        bare = note_fast_eval(None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4)
        rich = apply_fast_eval(
            None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4,
            bias_rmin_ramp_mm=-22.0, bias_rmax_ramp_mm=-50.0,
            mae_rmax_mm_first20=12.0, pf3_ratio_end=0.88, pf3_slope_A_per_ms=15.0,
        )
        self.assertEqual(rich["e1_streak"], bare["e1_streak"])
        self.assertEqual(rich["e3_streak"], bare["e3_streak"])
        self.assertEqual(rich["best_e4"], bare["best_e4"])
        bare2 = note_fast_eval(bare, env_steps=307_200, iteration=320, e4=0.0401, n_alive=4)
        rich2 = apply_fast_eval(
            rich, env_steps=307_200, iteration=320, e4=0.0401, n_alive=4,
            bias_rmax_ramp_mm=-80.0, pf3_ratio_end=1.2, pf3_slope_A_per_ms=40.0,
        )
        self.assertEqual(rich2["e1_streak"], bare2["e1_streak"])
        self.assertEqual(rich2["e3_streak"], bare2["e3_streak"])
        self.assertEqual(rich2["best_e4"], bare2["best_e4"])
        self.assertEqual(rich2["rule"], bare2["rule"])

    def test_r13_history_still_stops_on_e1_at_iteration_320(self):
        self.assertTrue(R13_HISTORY.is_file(), R13_HISTORY)
        state = None
        seen = None
        with R13_HISTORY.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                state = note_fast_eval(
                    state,
                    env_steps=int(float(row["env_steps"])),
                    iteration=int(float(row["iteration"])),
                    e4=_float(row.get("e4")),
                    n_alive=int(float(row.get("n_alive") or 0)),
                    n_total=int(float(row.get("n_total") or 4)),
                )
                if int(float(row["iteration"])) == 320:
                    seen = dict(state)
        self.assertIsNotNone(seen)
        self.assertEqual(seen["rule"], "E1")
        self.assertEqual(seen["e1_streak"], 6)
        self.assertEqual(seen["e3_streak"], 0)
        self.assertAlmostEqual(seen["best_e4"], 0.0347, places=4)
        self.assertEqual(seen["best_iteration"], 140)

    def test_run_meta_records_softplus_bad(self):
        """run_meta reads SOFTPLUS. r15 put the narrow bad back to 0.050."""
        from projects.exl_50u.dina_control.profiles import build_config

        saved = {key: os.environ.get(key) for key in (
            "DINA_RESULTS_DIR", "DINA_PLANT_MODE", "DINA_NUM_PLANTS", "DINA_SEED", "DINA_PF34",
        )}
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["DINA_RESULTS_DIR"] = tmp
            try:
                cfg = build_config(
                    profile="smoke-surrogate", seed=0, run_tag="r14meta",
                    start_plants=False, record=True,
                )
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["softplus_bad"], 0.050)

    def test_pf3_figure_and_missing_r13_curve(self):
        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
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
                    "env_steps": 19200, "return_mean": 10, "percent_reward": 40,
                    "bias_pen_mean": 1, "entropy": -2, "kl": 0.01, "cur_kl_coeff": 0.2,
                    "vf_loss": 0.5, "vf_explained_var": 0.4, "disrupt_rate": 0.1,
                    "coil_limit_rate": 0.0, "plant_error_rate": 0.0, "fail_rate": 0.2,
                    "episode_len_mean": 180, "full_horizon_frac": 0.8, "reach_800_frac": 0.9,
                    "offset_amp": 0.27, "terminal_penalty": -680, "lr": 3e-4,
                    "lr_decay_start": "", "bias_m_abs_kappa": 0.4, "bias_m_abs_rmax": 0.5,
                })
            (run / "eval_node").mkdir()
            with (run / "eval_node" / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "iteration", "n_alive", "n_total", "e4",
                    "rel_ip", "rel_rmin", "rel_rmax", "rel_kappa",
                    "bias_ip_flat_kA", "bias_rmin_flat_mm", "bias_rmax_flat_mm", "bias_kappa_flat",
                    "bias_rmin_ramp_mm", "bias_rmax_ramp_mm", "pf3_ratio_end", "pf3_slope_A_per_ms",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 19200, "iteration": 20, "n_alive": 4, "n_total": 4, "e4": 0.04,
                    "rel_ip": 0.02, "rel_rmin": 0.03, "rel_rmax": 0.05, "rel_kappa": 0.02,
                    "bias_ip_flat_kA": -1, "bias_rmin_flat_mm": -5, "bias_rmax_flat_mm": -8,
                    "bias_kappa_flat": 0.01, "bias_rmin_ramp_mm": 2, "bias_rmax_ramp_mm": -20,
                    "pf3_ratio_end": 0.4, "pf3_slope_A_per_ms": 3,
                })
            with (run / "eval_node" / "val_history_ext1200.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "iteration", "start_ms", "alive_1200", "death_ms", "fail_kind",
                    "pf3_ratio_end",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 19200, "iteration": 20, "start_ms": 700,
                    "alive_1200": 0, "death_ms": 980, "fail_kind": "线圈超限:PF3",
                    "pf3_ratio_end": 0.7,
                })
            old = plots.R13_VAL_HISTORY
            plots.R13_VAL_HISTORY = Path(tmp) / "missing-r13.csv"
            try:
                written = plots.plot_zh(run)
            finally:
                plots.R13_VAL_HISTORY = old
            names = {Path(path).name for path in written}
            self.assertIn("12_pf3.png", names)
            self.assertIn("10_flat_bias.png", names)
            self.assertIn("07_rel_error_val.png", names)
            for path in written:
                self.assertGreater(Path(path).stat().st_size, 1000)

    def test_round14_watch_alerts_without_stop(self):
        from projects.exl_50u.dina_control.supervise_20561 import _round14

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            node = run / "eval_node"
            folder = node / "checkpoint_000003"
            folder.mkdir(parents=True)
            history = [{
                "checkpoint": str(folder),
                "iteration": 220,
                "env_steps": 211200,
                "n_alive": 4,
                "rel_ip": 0.02,
                "rel_rmin": 0.060,
                "rel_rmax": 0.070,
                "rel_kappa": 0.04,
                "bias_rmin_flat_mm": -22,
                "pf3_ratio_end": 0.66,
                "pf3_slope_A_per_ms": 8,
            }]
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerow(history[0])
            with (folder / "val.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["mae_rmax_mm_ramp"])
                writer.writeheader()
                writer.writerow({"mae_rmax_mm_ramp": 88})
                writer.writerow({"mae_rmax_mm_ramp": 90})
            with (node / "val_history_ext1200.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "iteration", "start_ms", "alive_1200", "death_ms", "fail_kind",
                ])
                writer.writeheader()
                writer.writerow({
                    "iteration": 220, "start_ms": 700, "alive_1200": 0,
                    "death_ms": 1010, "fail_kind": "线圈超限:PF3",
                })
            text = _round14({}, run)
            self.assertIn("Rmin", text)
            self.assertIn("Rmax", text)
            self.assertIn("平顶 Rmin", text)
            self.assertIn("爬升段 Rmax", text)
            self.assertIn("PF3", text)
            self.assertIn("1200 ms", text)
            self.assertFalse((run / "STOP").exists())


if __name__ == "__main__":
    unittest.main()
