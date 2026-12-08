"""Round 16: offset scale caps at 0.40, plus flat R0 / a and PF3 time-to-limit."""
import csv
import json
import math
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import (
    OFFSET_AMP, SCHEDULE_END_STEPS, TERMINAL, offset_amp, progress, terminal_penalty,
)
from projects.exl_50u.dina_control.eval_watcher import HISTORY_FIELDS, apply_fast_eval
from projects.exl_50u.dina_control.evaluate_suite import summarize_episode
from projects.exl_50u.dina_control.rewards import SOFTPLUS
from projects.exl_50u.dina_control.selection import note_fast_eval
from projects.exl_50u.dina_control.start_bias import START_OFFSET_V

R15_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r15-results/DINA_RAY/"
    "p20561r15_s0_1b052802/eval_node/val_history.csv"
)
R15_META = Path(
    "/home/nkuai/data/workarea/dina-20561-r15-results/DINA_RAY/"
    "p20561r15_s0_1b052802/run_meta.json"
)


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def _row(index, *, rmin, rmax, ipf, failure=False):
    time_ms = 741.0 + index
    return {
        "time_ms": time_ms,
        "start_ms": 740,
        "Ip": 500.0,
        "Ip_ref": 500.0,
        "Rmin": rmin,
        "Rmin_ref": 0.30,
        "Rmax": rmax,
        "Rmax_ref": 1.25,
        "kappa": 1.80,
        "kappa_ref": 1.80,
        "failure": failure,
        "reward": 0.5,
        "I_PF3": ipf,
    }


class TestRound16(unittest.TestCase):
    def test_offset_caps_at_0_40_and_terminal_is_unchanged(self):
        self.assertEqual(OFFSET_AMP, (0.25, 0.40))
        self.assertEqual(TERMINAL, (-600.0, -3000.0))
        self.assertEqual(SCHEDULE_END_STEPS, 280_000)
        self.assertAlmostEqual(offset_amp(progress(0)), 0.25)
        self.assertAlmostEqual(offset_amp(progress(140_000)), 0.325)
        self.assertAlmostEqual(offset_amp(progress(280_000)), 0.40)
        self.assertAlmostEqual(offset_amp(progress(400_000)), 0.40)
        self.assertAlmostEqual(terminal_penalty(progress(0)), -600.0)
        self.assertAlmostEqual(terminal_penalty(progress(280_000)), -3000.0)
        np.testing.assert_allclose(START_OFFSET_V, (150.0, 60.0, 0.0, 20.0, 40.0, 100.0))
        self.assertEqual(SOFTPLUS[0]["bad"], 0.050)

    def test_flat_center_radius_and_pf3_ttl(self):
        rows = []
        for index in range(200):
            time_ms = 741.0 + index
            flat = time_ms >= 800.0
            ipf = -8400.0 + (-30.0) * (time_ms - 940.0)
            rows.append(_row(
                index,
                rmin=0.32 if flat else 0.30,
                rmax=1.31 if flat else 1.25,
                ipf=ipf,
            ))
        out = summarize_episode(rows, max_steps=200, cutoff_ms=940.0)
        self.assertEqual(out["survive_full"], 1)
        self.assertAlmostEqual(out["bias_rmin_flat_mm"], -20.0, places=3)
        self.assertAlmostEqual(out["bias_rmax_flat_mm"], -60.0, places=3)
        self.assertAlmostEqual(out["bias_r0_flat_mm"], -40.0, places=3)
        self.assertAlmostEqual(out["bias_a_flat_mm"], -20.0, places=3)
        self.assertAlmostEqual(out["pf3_ratio_end"], 0.7, places=4)
        self.assertAlmostEqual(out["pf3_slope_A_per_ms"], -30.0, places=4)
        self.assertAlmostEqual(out["pf3_ttl_ms"], 1060.0, places=3)

        dead = [_row(index, rmin=0.30, rmax=1.25, ipf=-8400.0) for index in range(80)]
        dead[-1]["failure"] = True
        died = summarize_episode(dead, max_steps=200)
        self.assertTrue(math.isnan(died["pf3_ttl_ms"]))

        held = [dict(row, I_PF3=-8400.0) for row in rows]
        flat_slope = summarize_episode(held, max_steps=200, cutoff_ms=940.0)
        self.assertAlmostEqual(flat_slope["pf3_slope_A_per_ms"], 0.0, places=6)
        self.assertTrue(math.isnan(flat_slope["pf3_ttl_ms"]))

    def test_new_diagnostics_do_not_move_e1_e3_or_best(self):
        bare = note_fast_eval(None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4)
        rich = apply_fast_eval(
            None, env_steps=211_200, iteration=220, e4=0.04, n_alive=4,
            bias_r0_flat_mm=-40.0, bias_a_flat_mm=-20.0, pf3_ttl_ms=1060.0,
        )
        self.assertEqual(rich["e1_streak"], bare["e1_streak"])
        self.assertEqual(rich["e3_streak"], bare["e3_streak"])
        self.assertEqual(rich["best_e4"], bare["best_e4"])
        for key in ("bias_r0_flat_mm", "bias_a_flat_mm", "pf3_ttl_ms"):
            self.assertIn(key, HISTORY_FIELDS)
        for start in (660, 700, 720, 740):
            self.assertIn(f"bias_r0_flat_{start}", HISTORY_FIELDS)
            self.assertIn(f"bias_a_flat_{start}", HISTORY_FIELDS)
            self.assertIn(f"pf3_ttl_{start}", HISTORY_FIELDS)

    def test_r15_history_still_stops_on_e1_at_iteration_320(self):
        self.assertTrue(R15_HISTORY.is_file(), R15_HISTORY)
        state = None
        seen = None
        with R15_HISTORY.open(encoding="utf-8") as handle:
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
        self.assertAlmostEqual(seen["best_e4"], 0.034699, places=6)
        self.assertEqual(seen["best_iteration"], 140)

    def test_run_meta_matches_r15_except_the_offset_cap(self):
        self.assertTrue(R15_META.is_file(), R15_META)
        previous = json.loads(R15_META.read_text(encoding="utf-8"))
        self.assertEqual(previous["schedule"]["end_steps"], 280000)
        self.assertEqual(previous["schedule"]["terminal_penalty"], [-600.0, -3000.0])
        self.assertEqual(previous["schedule"]["offset_amp"], [0.25, 1.0])
        self.assertEqual(previous["softplus_bad"], 0.05)
        self.assertEqual(previous["bias_coeff"], [2.0, 4.0, 4.0])
        self.assertEqual(previous["train_horizon_steps"], 200)
        self.assertEqual(previous["seed"], 0)
        self.assertEqual(previous["train_shots"], [14488, 14793, 14794])
        self.assertEqual(previous["eval_shot"], 14795)
        self.assertEqual(previous["starts"], [660, 700, 720, 740])
        self.assertEqual(previous["lr_rule"]["origin"], "fixed 260000")
        self.assertEqual(previous["start_offset"]["amp_v"], [150.0, 60.0, 0.0, 20.0, 40.0, 100.0])
        self.assertEqual([float(value) for value in OFFSET_AMP], [0.25, 0.40])
        self.assertEqual([float(value) for value in TERMINAL], previous["schedule"]["terminal_penalty"])

    def test_round16_watch_records_pf3_and_does_not_stop(self):
        import tempfile

        from projects.exl_50u.dina_control.supervise_20561 import _round16

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            node = run / "eval_node"
            node.mkdir()
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "iteration", "n_alive", "bias_r0_flat_mm", "bias_a_flat_mm",
                    "bias_ip_flat_kA", "bias_rmax_ramp_mm", "rmax_err0_mm", "ip_err0_kA",
                    "pf3_ratio_end", "pf3_slope_A_per_ms", "pf3_ttl_ms",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 153600, "iteration": 160, "n_alive": 4,
                    "bias_r0_flat_mm": -33, "bias_a_flat_mm": -9,
                    "bias_ip_flat_kA": -4, "bias_rmax_ramp_mm": -86,
                    "rmax_err0_mm": -130, "ip_err0_kA": 42,
                    "pf3_ratio_end": 0.75, "pf3_slope_A_per_ms": -40, "pf3_ttl_ms": 1015,
                })
            with (node / "val_history_ext1200.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "iteration", "start_ms", "alive_1200", "death_ms", "fail_kind",
                ])
                writer.writeheader()
                writer.writerow({
                    "iteration": 160, "start_ms": 700, "alive_1200": 0,
                    "death_ms": 965, "fail_kind": "线圈超限:PF3",
                })
            text = _round16({"best_e4": 0.0347}, run)
            self.assertIn("第 16 轮监督", text)
            self.assertIn("超出", text)
            self.assertIn("平顶 R0", text)
            self.assertIn("记录", text)
            self.assertIn("线圈超限:PF3", text)
            self.assertIn("外推", text)
            self.assertFalse((run / "STOP").exists())
            quiet = _round16({"best_e4": 0.0340}, None)
            self.assertNotIn("超出", quiet)
            self.assertIn("有改进", quiet)


if __name__ == "__main__":
    unittest.main()
