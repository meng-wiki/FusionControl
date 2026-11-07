"""Round 9: one action origin, start-voltage offset, and a 350-step L1."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.critic_obs import (
    ACT_BIAS_SCALE_V, CRITIC_DIM, compose_critic, critic_offset,
)
from projects.exl_50u.dina_control.curriculum import horizon_for, level_spec
from projects.exl_50u.dina_control.diagnostics import commit_episode, note_step
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.evaluate_suite import EPISODE_FIELDS, write_episodes
from projects.exl_50u.dina_control.obs_v7 import OBS_V7_DIM, OBS_V7_TOTAL
from projects.exl_50u.dina_control.start_bias import ORIGIN_MS, ORIGIN_SHOT, START_OFFSET_V


EXPECTED_BIAS = np.array([-35.83, 16.68, 0.0, 4.74, -178.12, -221.99])


class _Plant:
    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.n = 0
        self.t = 700.0

    def reset(self, shot=14488, checkpoint_ms=700, **kwargs):
        self.n = 0
        self.t = float(checkpoint_ms)
        return self._obs(False)

    def step(self, action=None, **kwargs):
        self.n += 1
        self.t += 1.0
        return self._obs(self.fail_after is not None and self.n >= self.fail_after)

    def _obs(self, failure):
        return {
            "Ip": 400000.0, "Rmin": 0.85, "Rmax": 1.25, "kappa": 1.2,
            "time_ms": self.t, "I_PF": [0.0] * 12, "failure": bool(failure),
        }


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


class TestRound9(unittest.TestCase):
    def test_constants_and_horizons(self):
        self.assertEqual(ORIGIN_SHOT, 14488)
        self.assertEqual(ORIGIN_MS, 700)
        np.testing.assert_allclose(START_OFFSET_V, (150.0, 60.0, 0.0, 20.0, 40.0, 100.0))
        self.assertEqual([level_spec(level)["start_offset_amp"] for level in (0.0, 0.5, 0.75, 1.0)],
                         [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(horizon_for(0.0), 200)
        self.assertEqual(horizon_for(0.5), 500)
        self.assertEqual(horizon_for(0.75), 500)
        self.assertEqual(horizon_for(1.0), 500)
        self.assertEqual(level_spec(0.5)["horizon_end_ms"], 1200)
        self.assertEqual(level_spec(1.0)["horizon_end_ms"], 1200)
        for level, steps in ((0.0, 200), (0.5, 500), (0.75, 500), (1.0, 500)):
            sim = DinaSimulator("h", _cfg(_Plant(), curriculum_level=level))
            sim.reset()
            self.assertEqual(sim.max_steps, steps)

    def test_every_shot_uses_the_14488_origin(self):
        for shot in (14488, 14795, 20561):
            sim = DinaSimulator("bias", _cfg(
                _Plant(), shot=shot, fixed_shot=shot, is_evaluation=True,
                physics_dr={"enabled": False},
            ))
            _obs, info = sim.reset()
            self.assertEqual(info["shot"], shot)
            self.assertEqual(info["origin_shot"], 14488)
            np.testing.assert_allclose(sim.bias_volts, EXPECTED_BIAS, atol=0.01)

    def test_offset_distribution_and_eval_is_zero(self):
        sim = DinaSimulator("draw", _cfg(_Plant(), curriculum_level=0.0))
        draws = np.stack([sim._sample_start_offset() for _ in range(20_000)])
        self.assertLessEqual(float(np.max(np.abs(draws[:, 0]))), 37.5)
        self.assertAlmostEqual(float(np.mean(np.abs(draws[:, 0]))), 18.75, delta=0.5)
        np.testing.assert_allclose(draws[:, 2], 0.0)
        wide = DinaSimulator("wide", _cfg(_Plant(), curriculum_level=0.75))
        high = np.stack([wide._sample_start_offset() for _ in range(20_000)])
        self.assertLessEqual(float(np.max(np.abs(high[:, 0]))), 112.5)
        self.assertGreater(float(np.max(np.abs(high[:, 0]))), 75.0)
        np.testing.assert_allclose(high[:, 2], 0.0)
        quiet = DinaSimulator("quiet", _cfg(
            _Plant(), is_evaluation=True, physics_dr={"enabled": False},
        ))
        _obs, info = quiet.reset()
        np.testing.assert_allclose(info["start_offset"], np.zeros(6))

    def test_replay_repeats_the_offset(self):
        sim = DinaSimulator("replay", _cfg(
            _Plant(fail_after=5),
            curriculum_level=0.75,
            early_replay={"enabled": True, "prob": 1.0, "max_size": 8, "max_tries": 2},
        ))
        _obs, first = sim.reset(seed=3)
        delta = np.asarray(first["start_offset"], dtype=float)
        self.assertGreater(float(np.max(np.abs(delta))), 0.0)
        for _ in range(10):
            _obs, _reward, terminated, truncated, _info = sim.step(np.zeros(6))
            if terminated or truncated:
                break
        _obs, second = sim.reset()
        self.assertTrue(second["replayed"])
        np.testing.assert_allclose(second["start_offset"], delta)

    def test_policy_reset_ignores_the_offset(self):
        def observe(offset):
            sim = DinaSimulator("obs", _cfg(_Plant(), curriculum_level=0.75))
            sim._sample_physics = lambda: {
                "gain": np.ones(6), "bias": np.zeros(6), "act_delay": 0,
                "meas_bias": np.zeros(4), "noise_mult": 1.0,
                "vs_pid_scale": None, "variant": None,
            }
            sim._sample_start_offset = lambda: np.asarray(offset, dtype=float)
            obs, info = sim.reset(seed=5)
            return obs, info

        quiet, _info0 = observe(np.zeros(6))
        shifted, info1 = observe(np.asarray(START_OFFSET_V, dtype=float))
        self.assertEqual(quiet.shape, (OBS_V7_TOTAL,))
        self.assertEqual(OBS_V7_TOTAL, 88)
        self.assertEqual(OBS_V7_DIM, 28)
        np.testing.assert_allclose(quiet[:OBS_V7_DIM], shifted[:OBS_V7_DIM])
        self.assertFalse(np.allclose(quiet, shifted))
        np.testing.assert_allclose(info1["start_offset"], START_OFFSET_V)

    def test_critic_bias_block_includes_the_offset(self):
        np.testing.assert_allclose(ACT_BIAS_SCALE_V, (150.0, 60.0, 5.0, 20.0, 40.0, 100.0))
        block = compose_critic(
            np.zeros(11), np.zeros(11), np.zeros(4),
            700.0, 0, 350, 0.75,
            {"bias": np.zeros(6), "start_offset": np.asarray(START_OFFSET_V, dtype=float)},
            np.zeros(6), np.zeros(6), np.ones(6),
            ipf_scale=np.ones(11), err_scale=np.ones(4),
        )
        self.assertEqual(block.size, CRITIC_DIM)
        lo, hi = critic_offset("act_bias")
        np.testing.assert_allclose(block[lo:hi], (1.0, 1.0, 0.0, 1.0, 1.0, 1.0))

    def test_diag_splits_offset_and_csv_records_origin(self):
        class _Episode:
            def __init__(self, offset, dead):
                self.user_data = {}
                self.custom_metrics = {}
                self.length = 20
                self.info = {
                    "start_offset": list(offset),
                    "failure": bool(dead),
                    "failure_reason": "disruption" if dead else "",
                    "time_ms": 750.0,
                }

            def last_info_for(self):
                return self.info

        high = _Episode([80.0, 10.0, 0.0, 0.0, 0.0, 0.0], True)
        note_step(high)
        commit_episode(high)
        self.assertEqual(high.custom_metrics["diag_off_hi_n"], 1.0)
        self.assertEqual(high.custom_metrics["diag_off_hi_dead"], 1.0)
        self.assertEqual(high.custom_metrics["diag_off_lo_n"], 0.0)
        low = _Episode([10.0, 4.0, 0.0, 0.0, 0.0, 0.0], False)
        note_step(low)
        commit_episode(low)
        self.assertEqual(low.custom_metrics["diag_off_lo_n"], 1.0)
        self.assertEqual(low.custom_metrics["diag_off_lo_dead"], 0.0)
        self.assertAlmostEqual(low.custom_metrics["diag_off_abs_cs"], 10.0)
        self.assertAlmostEqual(low.custom_metrics["diag_off_abs_pf12"], 4.0)
        self.assertIn("origin_shot", EPISODE_FIELDS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.csv"
            write_episodes(path, [{"origin_shot": 14488, "shot": 14795, "survive_ramp": 1}])
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
        self.assertEqual(rows[0]["origin_shot"], "14488")

    def test_control_group_does_not_count_toward_early_stop(self):
        from projects.exl_50u.dina_control.eval_watcher import Watcher

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "checkpoint_catalog.json").write_text(json.dumps({
                "checkpoint_000003": {"iteration": 20, "env_steps": 19200},
            }), encoding="utf-8")
            ckpt = run / "checkpoint_000003"
            (ckpt / "policies" / "default_policy").mkdir(parents=True)

            def alive_rows(*_args, **_kwargs):
                return [{
                    "survive_full": 1, "e_bar": 0.02, "start_ms": 700, "cs_v_mean_ramp": -250.0,
                    "p_dv_mean": 0.2, "rel_ip": 0.01, "rel_rmin": 0.01, "rel_rmax": 0.01,
                    "rel_kappa": 0.01, "plant_error": 0, "origin_shot": 14488, "shot": 14795,
                    "fail_segment": "",
                } for _ in range(4)]

            def dead_rows(*_args, **_kwargs):
                return [{
                    "survive_full": 0, "e_bar": float("nan"), "start_ms": 700,
                    "cs_v_mean_ramp": -400.0, "p_dv_mean": 0.2, "plant_error": 0,
                    "origin_shot": 14488, "shot": 14488, "fail_segment": "爬升",
                    "disrupt_ms": 740.0, "survive_ramp": 0,
                } for _ in range(4)]

            watcher = Watcher(object(), run, ["127.0.0.1:1"], run_suite=alive_rows)
            import projects.exl_50u.dina_control.evaluate_suite as suite
            original = suite.run_jobs
            suite.run_jobs = dead_rows
            try:
                summary = watcher.evaluate(ckpt, {"iteration": 20, "env_steps": 19200})
            finally:
                suite.run_jobs = original
            self.assertEqual(summary["n_alive"], 4)
            self.assertEqual(watcher.fast_state.get("e3_streak"), 0)
            control = list(csv.DictReader((run / "eval_node" / "val_history_train_shot.csv").open()))
            self.assertEqual(control[0]["n_alive"], "0")
            self.assertEqual(control[0]["iteration"], "20")
            history = list(csv.DictReader((run / "eval_node" / "val_history.csv").open()))
            self.assertEqual(history[0]["n_alive"], "4")

    def test_section6_reads_the_new_fast_eval_numbers(self):
        from projects.exl_50u.dina_control.supervise_20561 import _section6

        with tempfile.TemporaryDirectory() as tmp:
            node = Path(tmp) / "eval_node"
            node.mkdir()
            path = node / "val_history.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=(
                    "iteration", "env_steps", "n_alive", "n_total", "n_fail_ramp", "cs_v_mean_ramp",
                ))
                writer.writeheader()
                writer.writerow({
                    "iteration": 80, "env_steps": 76800, "n_alive": 0, "n_total": 4,
                    "n_fail_ramp": 4, "cs_v_mean_ramp": -400,
                })
            text = _section6({
                "diag_rows": [], "steps_f": 80000.0, "best_e4": float("nan"), "origin_note": "",
            }, Path(tmp))
        self.assertIn("爬升段失败", text)
        self.assertIn("CS 平均", text)


if __name__ == "__main__":
    unittest.main()
