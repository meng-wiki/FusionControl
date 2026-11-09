"""Round 15: narrow softplus bad back to 0.050, and diagnostics that do not stop."""
import csv
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.eval_watcher import HISTORY_FIELDS, apply_fast_eval
from projects.exl_50u.dina_control.evaluate_suite import _pf3_ratio_end, summarize_episode
from projects.exl_50u.dina_control.selection import note_fast_eval

R14_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r14-results/DINA_RAY/"
    "p20561r14_s0_d37bea12/eval_node/val_history.csv"
)


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _episode_row(index, rmax, ipf, ip=500.0):
    return {
        "time_ms": 660.0 + index,
        "start_ms": 660,
        "Ip": ip,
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


class TestRound15(unittest.TestCase):
    def test_pf3_ratio_end_uses_the_last_row_of_a_finished_short_log(self):
        rows = [_episode_row(index, 1.25, 6000.0) for index in range(198)]
        self.assertAlmostEqual(_pf3_ratio_end(rows, survived_to_end=True), 0.5, places=6)
        finished = summarize_episode(rows, max_steps=200, cutoff_ms=rows[-1]["time_ms"])
        self.assertEqual(finished["survive_full"], 1)
        self.assertAlmostEqual(finished["pf3_ratio_end"], 0.5, places=6)
        dead = [_episode_row(index, 1.25, 6000.0) for index in range(80)]
        dead[-1]["failure"] = True
        self.assertTrue(np.isnan(_pf3_ratio_end(dead)))
        died = summarize_episode(dead, max_steps=200)
        self.assertTrue(np.isnan(died["pf3_ratio_end"]))
        long = [_episode_row(index, 1.25, 6000.0 if index < 200 else 12000.0) for index in range(400)]
        rolled = summarize_episode(long, max_steps=400, cutoff_ms=1200.0)
        self.assertAlmostEqual(rolled["pf3_ratio_end"], 0.5, places=6)

    def test_start_mismatch_and_signed_ramp_ip(self):
        rows = [_episode_row(index, 1.40, 0.0, ip=480.0) for index in range(30)]
        rows[10]["Rmax"] = 1.25
        rows[10]["Ip"] = 500.0
        out = summarize_episode(rows, max_steps=len(rows))
        self.assertAlmostEqual(out["rmax_err0_mm"], -150.0, places=3)
        self.assertAlmostEqual(out["ip_err0_kA"], 20.0, places=3)
        self.assertAlmostEqual(out["bias_ip_ramp_kA"], 20.0 * 29.0 / 30.0, places=3)

    def test_new_diagnostics_do_not_move_e1_e3_or_best(self):
        bare = note_fast_eval(None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4)
        rich = apply_fast_eval(
            None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4,
            rmax_err0_mm=-143.0, ip_err0_kA=30.0, bias_ip_ramp_kA=20.0,
        )
        self.assertEqual(rich["e1_streak"], bare["e1_streak"])
        self.assertEqual(rich["e3_streak"], bare["e3_streak"])
        self.assertEqual(rich["best_e4"], bare["best_e4"])
        self.assertIn("rmax_err0_mm", HISTORY_FIELDS)
        self.assertIn("ip_err0_kA", HISTORY_FIELDS)
        self.assertIn("bias_ip_ramp_kA", HISTORY_FIELDS)
        for start in (660, 700, 720, 740):
            self.assertIn(f"rmax_err0_{start}", HISTORY_FIELDS)
            self.assertIn(f"ip_err0_{start}", HISTORY_FIELDS)
            self.assertIn(f"bias_ip_ramp_{start}", HISTORY_FIELDS)

    def test_r14_history_still_stops_on_e1_at_iteration_320(self):
        self.assertTrue(R14_HISTORY.is_file(), R14_HISTORY)
        state = None
        seen = None
        with R14_HISTORY.open(encoding="utf-8") as handle:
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
        self.assertAlmostEqual(seen["best_e4"], 0.0397, places=4)
        self.assertEqual(seen["best_iteration"], 140)

    def test_start_mismatch_figure_and_round15_watch(self):
        import tempfile

        from projects.exl_50u.dina_control import scheme_plots_zh as plots
        from projects.exl_50u.dina_control.supervise_20561 import _round15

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
            node = run / "eval_node"
            node.mkdir()
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "iteration", "n_alive", "n_total", "e4",
                    "rel_ip", "rel_rmin", "rel_rmax", "rel_kappa",
                    "bias_ip_flat_kA", "bias_ip_ramp_kA", "cs_v_mean_ramp",
                    "rmax_err0_660", "rmax_err0_700", "rmax_err0_720", "rmax_err0_740",
                    "mae_rmax_mm_first20_660", "mae_rmax_mm_first20_700",
                    "mae_rmax_mm_first20_720", "mae_rmax_mm_first20_740",
                    "bias_rmax_ramp_660", "bias_rmax_ramp_700",
                    "bias_rmax_ramp_720", "bias_rmax_ramp_740",
                    "rmax_err0_mm", "ip_err0_kA", "pf3_ratio_end", "pf3_slope_A_per_ms",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 115200, "iteration": 120, "n_alive": 2, "n_total": 4,
                    "e4": "", "rel_ip": 0.08, "rel_rmin": 0.02, "rel_rmax": 0.06,
                    "rel_kappa": 0.03, "bias_ip_flat_kA": 32, "bias_ip_ramp_kA": 18,
                    "cs_v_mean_ramp": -290,
                    "rmax_err0_660": -200, "rmax_err0_700": -140,
                    "rmax_err0_720": -110, "rmax_err0_740": -108,
                    "mae_rmax_mm_first20_660": 160, "mae_rmax_mm_first20_700": 100,
                    "mae_rmax_mm_first20_720": 110, "mae_rmax_mm_first20_740": 100,
                    "bias_rmax_ramp_660": -90, "bias_rmax_ramp_700": -90,
                    "bias_rmax_ramp_720": -95, "bias_rmax_ramp_740": -88,
                    "rmax_err0_mm": -140, "ip_err0_kA": 25,
                    "pf3_ratio_end": 0.6, "pf3_slope_A_per_ms": -20,
                })
            old13, old14 = plots.R13_VAL_HISTORY, plots.R14_VAL_HISTORY
            plots.R13_VAL_HISTORY = Path(tmp) / "missing-r13.csv"
            plots.R14_VAL_HISTORY = Path(tmp) / "missing-r14.csv"
            try:
                written = plots.plot_zh(run)
            finally:
                plots.R13_VAL_HISTORY = old13
                plots.R14_VAL_HISTORY = old14
            names = {Path(path).name for path in written}
            self.assertIn("13_start_mismatch.png", names)
            self.assertIn("01_reward.png", names)
            self.assertIn("10_flat_bias.png", names)
            for path in written:
                self.assertGreater(Path(path).stat().st_size, 1000)
            text = _round15({"best_e4": 0.040, "start_gap": 0.04, "diag_rows": []}, run)
            self.assertIn("不是 4/4", text)
            self.assertIn("CS", text)
            self.assertIn("best ē4", text)
            self.assertIn("起点失配", text)
            self.assertIn("PF3", text)
            self.assertFalse((run / "STOP").exists())
            quiet = _round15({"best_e4": 0.034, "start_gap": 0.04, "diag_rows": []}, None)
            self.assertNotIn("超出", quiet)


if __name__ == "__main__":
    unittest.main()
