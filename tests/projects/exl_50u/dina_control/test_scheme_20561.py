#!/usr/bin/env python3
"""20561 scheme: observation, coil limit, voltage penalty, reward and best pick."""
import math
import unittest

import numpy as np

from projects.exl_50u.dina_control.coil_limits import coil_limit_name, coil_penalty
from projects.exl_50u.dina_control.default_ray import ACTION_MAX, ACTION_MIN
from projects.exl_50u.dina_control.diagnostics import checkpoint_name
from projects.exl_50u.dina_control.obs_v4 import OBS_V4_DIM, OBS_V4_TOTAL, coil_observation, compose_v4
from projects.exl_50u.dina_control.rewards import (
    SURVIVAL_BONUS, combine_step_reward, terminal_penalty_for,
)
from projects.exl_50u.dina_control.selection import choose_best, note_fast_eval, select_candidates
from projects.exl_50u.dina_control.train_callback import LOG_STD_MIN
from projects.exl_50u.dina_control.voltage_step import voltage_step_penalty, voltage_step_scale


class TestSchemeNumbers(unittest.TestCase):
    def test_log_std_floor_is_ln_0_08(self):
        self.assertAlmostEqual(LOG_STD_MIN, math.log(0.08), places=12)
        self.assertAlmostEqual(LOG_STD_MIN, -2.526, delta=0.001)

    def test_voltage_scales_and_full_box_penalty(self):
        scale = voltage_step_scale(ACTION_MIN, ACTION_MAX)
        np.testing.assert_allclose(scale, [48.0, 13.8, 10.3, 10.3, 20.9, 20.9])
        previous = np.array(ACTION_MIN, dtype=float)
        full = np.array(ACTION_MAX, dtype=float)
        # CS alone, from the low rail to the high rail, is one full box.
        only_cs = previous.copy()
        only_cs[0] = ACTION_MAX[0]
        penalty, _ratio = voltage_step_penalty(only_cs, previous, scale)
        self.assertAlmostEqual(penalty, 13.1, delta=0.05)
        slow = previous.copy()
        slow[0] = previous[0] + 10.0
        small, _ratio = voltage_step_penalty(slow, previous, scale)
        self.assertAlmostEqual(small, 0.0087, delta=0.001)
        capped, _ratio = voltage_step_penalty(full, previous, scale)
        self.assertEqual(capped, 20.0)

    def test_coil_penalty_and_name(self):
        amps = np.zeros(11)
        amps[0] = 0.95 * 30000.0
        self.assertAlmostEqual(coil_penalty(amps), 2.5, places=6)
        amps[0] = 30000.0
        self.assertEqual(coil_limit_name(amps), "CS")
        self.assertAlmostEqual(coil_penalty(amps), 10.0, places=6)
        amps[7] = -12000.0
        self.assertEqual(coil_limit_name(amps), "CS")

    def test_reward_floor_then_survival_bonus(self):
        self.assertEqual(SURVIVAL_BONUS, 25.0)
        # Floor first: 10 - 30 - 50 = -70 -> -20, then +25.
        self.assertEqual(combine_step_reward(10.0, 30.0, 50.0), 5.0)
        self.assertAlmostEqual(combine_step_reward(47.0, 2.0, 0.1), 69.9)

    def test_coil_observation_keeps_sign(self):
        amps = np.zeros(11)
        amps[0] = 10000.0
        amps[7] = -9800.0
        obs = coil_observation(amps, noise_std=0.0)
        self.assertGreater(obs[0], 0.0)
        self.assertLess(obs[7], 0.0)
        self.assertAlmostEqual(float(obs[0]), 10000.0 / 30000.0, places=5)
        self.assertAlmostEqual(float(obs[7]), -9800.0 / 12000.0, places=5)
        self.assertEqual(compose_v4(np.zeros(4), np.zeros(4), np.zeros(6), obs).shape, (OBS_V4_DIM,))

    def test_checkpoint_names_match_ray(self):
        self.assertEqual(checkpoint_name(320, 10, False), "checkpoint_000031")
        self.assertEqual(checkpoint_name(20, 5, False), "checkpoint_000003")
        self.assertEqual(checkpoint_name(625, 5, False), "checkpoint_000124")
        self.assertEqual(checkpoint_name(217, 5, True), "checkpoint_000043")

    def test_early_stop_rules(self):
        state = note_fast_eval(None, env_steps=19200, iteration=20, e4=0.02, n_alive=4)
        self.assertEqual(state["rule"], "")
        self.assertAlmostEqual(state["best_e4"], 0.02)
        for iteration in range(220, 340, 20):
            state = note_fast_eval(
                state, env_steps=iteration * 960, iteration=iteration, e4=0.02, n_alive=4)
        self.assertEqual(state["rule"], "E1")
        broken = note_fast_eval(None, env_steps=200000, iteration=220, e4=0.05, n_alive=2)
        broken = note_fast_eval(broken, env_steps=220000, iteration=240, e4=0.05, n_alive=1)
        self.assertEqual(broken["rule"], "E3")

    def test_candidate_cap_and_tie(self):
        rows = []
        for index, e4 in enumerate((0.03, 0.021, 0.020, 0.025, 0.04)):
            rows.append({
                "checkpoint": f"/ckpt/{index}",
                "iteration": 400 + 20 * index,
                "env_steps": (400 + 20 * index) * 960,
                "e4": e4,
                "n_alive": 4,
                "n_total": 4,
                "p_dv": 1.0,
            })
        catalog = {405: "/ckpt/neighbor"}
        # rank-1 among these is iteration 440 (e4 0.020). Neighbors are not in catalog
        # except a made-up 405, so the core four are the whole set if neighbors miss.
        chosen = select_candidates(rows, catalog)
        self.assertLessEqual(len(chosen), 8)
        self.assertEqual(chosen[0]["checkpoint"], "/ckpt/2")
        scored = [
            {"checkpoint": "/a", "iteration": 400, "env_steps": 4000, "e12": 0.0200,
             "table_alive": 9, "table_total": 9, "p_dv": 1.5},
            {"checkpoint": "/b", "iteration": 420, "env_steps": 3000, "e12": 0.0201,
             "table_alive": 9, "table_total": 9, "p_dv": 1.5},
            {"checkpoint": "/c", "iteration": 440, "env_steps": 1000, "e12": 0.0300,
             "table_alive": 9, "table_total": 9, "p_dv": 1.5},
            {"checkpoint": "/d", "iteration": 460, "env_steps": 100, "e12": 0.0100,
             "table_alive": 8, "table_total": 9, "p_dv": 1.0},
        ]
        best = choose_best(scored)
        self.assertEqual(best["checkpoint"], "/b")


class _Plant:
    def __init__(self, ipf):
        self.t = 700.0
        self.ipf = list(ipf)
        self.last = None

    def reset(self, shot=14795, checkpoint_ms=700, **kwargs):
        self.t = float(checkpoint_ms)
        return self._obs()

    def step(self, action=None, **kwargs):
        self.last = None if action is None else np.asarray(action, dtype=float).ravel()
        self.t += 1.0
        return self._obs()

    def _obs(self):
        from projects.exl_50u.dina_control.references import ka500_target
        target = ka500_target(self.t)
        return {
            "Ip": float(target[0]) * 1000.0, "Rmin": float(target[1]),
            "Rmax": float(target[2]), "kappa": float(target[3]),
            "time_ms": self.t, "I_PF": list(self.ipf), "failure": False,
        }


def _cfg(plant, **extra):
    cfg = {
        "engine": plant,
        "obs_version": "v4",
        "action_dim": 6,
        "action_bias": {"enabled": False},
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "fixed_shot": 14795,
        "train_shots": [14795],
        "max_steps": 5,
        "base_max_steps": 5,
        "full_max_steps": 5,
        "physics_dr": {"enabled": False},
        "ignore_curriculum_file": True,
        "curriculum_mode": "fixed",
        "reward_scale": 0.01,
        "action_operators": [{
            "name": "rescale",
            "params": {
                "min_value": list(ACTION_MIN),
                "max_value": list(ACTION_MAX),
                "forward_mode": False,
            },
        }],
    }
    cfg.update(extra)
    return cfg


class TestV4Simulator(unittest.TestCase):
    def test_observation_and_voltage_penalty(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        ipf = [10000.0, 0, 0, 0, 0, 0, 0, -9800.0, 0, 0, 0, 0]
        sim = DinaSimulator("v4", _cfg(_Plant(ipf)))
        obs, _info = sim.reset()
        self.assertEqual(obs.shape, (OBS_V4_TOTAL,))
        self.assertEqual(OBS_V4_TOTAL, 80)
        self.assertGreater(float(obs[14]), 0.0)
        self.assertLess(float(obs[21]), 0.0)
        _obs, reward, terminated, _truncated, info = sim.step(np.ones(6, dtype=np.float32))
        self.assertFalse(terminated)
        self.assertGreater(float(info["p_dv"]), 4.0)
        self.assertLess(reward, 1.3)
        self.assertGreater(reward, 0.2)

    def test_coil_limit_terminates(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        ipf = [0.0] * 12
        ipf[7] = -12000.0
        sim = DinaSimulator("limit", _cfg(_Plant(ipf)))
        sim.reset()
        _obs, reward, terminated, truncated, info = sim.step(np.zeros(6, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure_reason"], "coil_limit:PF7")
        self.assertAlmostEqual(reward, -30.0)


class TestRound2(unittest.TestCase):
    def test_terminal_schedule_four_levels(self):
        self.assertEqual(terminal_penalty_for(0.0), -600.0)
        self.assertEqual(terminal_penalty_for(0.5), -1800.0)
        self.assertEqual(terminal_penalty_for(0.75), -2400.0)
        self.assertEqual(terminal_penalty_for(1.0), -3000.0)

    def test_nan_policy_obs_is_finite(self):
        coils = np.full(11, np.nan)
        coils[0] = np.inf
        coils[1] = -np.inf
        obs = compose_v4(
            [np.nan, np.inf, -np.inf, 1.0],
            [np.nan, 0.0, 0.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0],
            coils,
        )
        self.assertEqual(obs.shape, (OBS_V4_DIM,))
        self.assertTrue(np.isfinite(obs).all())
        self.assertEqual(float(obs[0]), 0.0)
        self.assertAlmostEqual(float(obs[14]), 1.2)
        self.assertAlmostEqual(float(obs[15]), -1.2)
        self.assertEqual(float(obs[16]), 0.0)

    def test_l2_horizon_stops_at_1200_ms(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        def run(start):
            sim = DinaSimulator("cut", _cfg(
                _Plant([0.0] * 12),
                curriculum_mode="gated",
                curriculum_level=1.0,
                level_table=True,
                base_max_steps=200,
                full_max_steps=540,
                max_steps=200,
                start_ms_override=start,
                cutoff_ms=1200.0,
                terminal_schedule=[-600.0, -3000.0],
                is_evaluation=False,
            ))
            self.assertEqual(sim.max_steps, 540)
            self.assertAlmostEqual(sim.reward_fn.terminal_reward, -3000.0)
            sim.reset()
            steps, info, truncated = 0, {}, False
            while not truncated:
                _obs, _reward, terminated, truncated, info = sim.step(np.zeros(6))
                steps += 1
                self.assertFalse(terminated)
                self.assertLess(steps, 600)
            return steps, info

        steps, info = run(660)
        self.assertEqual(steps, 540)
        self.assertAlmostEqual(info["time_ms"], 1200.0)
        steps, info = run(740)
        self.assertEqual(steps, 460)
        self.assertAlmostEqual(info["time_ms"], 1200.0)

    def test_nonfinite_plant_ends_as_disruption_and_replays(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        class NanPlant(_Plant):
            def step(self, action=None, **kwargs):
                obs = super().step(action)
                obs["Ip"] = float("nan")
                obs["I_PF"][3] = float("inf")
                return obs

        sim = DinaSimulator("nan", _cfg(
            NanPlant([0.0] * 12),
            curriculum_mode="gated",
            curriculum_level=0.75,
            base_max_steps=200,
            full_max_steps=540,
            max_steps=200,
            terminal_schedule=[-600.0, -3000.0],
            fixed_shot=None,
            early_replay={"enabled": True, "prob": 1.0, "max_size": 32, "max_tries": 2},
            reward_scale=0.005,
            is_evaluation=False,
        ))
        obs, info0 = sim.reset()
        self.assertTrue(np.isfinite(obs).all())
        self.assertFalse(info0["replayed"])
        self.assertAlmostEqual(sim.reward_fn.terminal_reward, -2400.0)
        obs, reward, terminated, truncated, info = sim.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["failure_reason"], "nonfinite")
        self.assertTrue(np.isfinite(obs).all())
        self.assertAlmostEqual(reward, -2400.0 * 0.005)
        _obs, info1 = sim.reset()
        self.assertTrue(info1["replayed"])


class TestRound3Diagnostics(unittest.TestCase):
    def test_flat_relative_error_is_split_by_start(self):
        from projects.exl_50u.dina_control.diagnostics import _diag_row, note_step

        class Ep:
            def __init__(self, info):
                self.user_data = {}
                self.custom_metrics = {}
                self.length = 10
                self.info = info

            def last_info_for(self):
                return self.info

        flat = {
            "phase": "flat", "start_ms": 720, "failure": False,
            "rel_err": [0.01, -0.02, 0.03, -0.04],
        }
        ep = Ep(flat)
        note_step(ep)
        note_step(ep)
        self.assertAlmostEqual(ep.user_data["diag_relflat_720_3"], 0.08)
        self.assertAlmostEqual(ep.user_data["diag_relflat_720_n"], 2.0)
        ramp = Ep({"phase": "ramp", "start_ms": 720, "failure": False,
                   "rel_err": [0.5, 0.5, 0.5, 0.5]})
        note_step(ramp)
        self.assertNotIn("diag_relflat_720_n", ramp.user_data)
        result = {"env_runners": {"custom_metrics": {
            "diag_relflat_720_3_mean": 0.08,
            "diag_relflat_720_n_mean": 2.0,
        }}, "info": {"learner": {"default_policy": {"model": {
            "smooth_temporal_penalty": 0.058,
            "smooth_temporal_raw": 0.091,
            "smooth_temporal_active_frac": 0.4,
        }}}}}
        row = _diag_row(result, 1, [])
        self.assertAlmostEqual(row["rel_flat_720_kappa"], 0.04)
        self.assertAlmostEqual(row["smooth_temporal_penalty"], 0.058)
        self.assertAlmostEqual(row["smooth_temporal_raw"], 0.091)
        self.assertAlmostEqual(row["smooth_temporal_active_frac"], 0.4)

    def test_fast_summary_reports_kappa_flat_by_start(self):
        from projects.exl_50u.dina_control.eval_watcher import _fast_summary

        def row(start, kappa, alive=1):
            return {
                "survive_full": alive, "e_bar": 0.04, "start_ms": start,
                "mae_kappa_flat": kappa, "rel_ip": 0.03, "rel_rmin": 0.03,
                "rel_rmax": 0.03, "rel_kappa": 0.04, "p_dv_mean": 1.2,
                "mae_ip_kA": 1.0, "mae_rmin_mm": 1.0, "mae_rmax_mm": 1.0, "mae_kappa": 0.05,
                "dv_mean": "1.7,0.2,0.2,0.2,0.2,0.2" if start != 660 else "0.4,0.1,0.1,0.1,0.1,0.1",
            }

        summary = _fast_summary([row(720, 0.112), row(660, 0.051), row(680, 0.2, alive=0)])
        self.assertAlmostEqual(summary["kappa_flat_720"], 0.112)
        self.assertAlmostEqual(summary["kappa_flat_660"], 0.051)
        self.assertTrue(math.isnan(summary["kappa_flat_680"]))
        self.assertTrue(math.isnan(summary["kappa_flat_740"]))
        self.assertAlmostEqual(summary["cs_x_720"], 1.7)
        self.assertAlmostEqual(summary["cs_x_660"], 0.4)
        self.assertAlmostEqual(summary["cs_x_680"], 1.7)
        self.assertTrue(math.isnan(summary["cs_x_740"]))


class TestRound5(unittest.TestCase):
    def test_integral_ramps_clips_and_unwinds(self):
        from projects.exl_50u.dina_control.obs_v5 import ErrorIntegrator, compose_v5

        integ = ErrorIntegrator()
        error = np.array([1.0, 1.0, 1.0])
        quiet = np.zeros(3)
        prev = np.zeros(6)
        coil = np.zeros(11)
        for _ in range(100):
            integ.update(error, quiet, prev, coil)
        np.testing.assert_allclose(integ.value(), [1.0, 1.0, 1.0], atol=1e-8)
        for _ in range(100):
            integ.update(error, quiet, prev, coil)
        np.testing.assert_allclose(integ.value(), [2.0, 2.0, 2.0], atol=1e-8)
        for _ in range(100):
            integ.update(error, quiet, prev, coil)
        np.testing.assert_allclose(integ.value(), [3.0, 3.0, 3.0], atol=1e-8)
        integ.update(-error, quiet, prev, coil)
        self.assertLess(float(integ.value()[0]), 3.0)
        np.testing.assert_allclose(integ.value(), [2.99, 2.99, 2.99], atol=1e-8)
        stacked = compose_v5(np.ones(4), np.zeros(4), np.zeros(6), np.zeros(11), integ.value())
        self.assertEqual(stacked.shape, (28,))
        np.testing.assert_allclose(stacked[25:28], integ.value(), atol=1e-6)

    def test_pause_conditions_stop_only_the_matching_channels(self):
        from projects.exl_50u.dina_control.obs_v5 import ErrorIntegrator

        error = np.array([1.0, 1.0, 1.0])
        prev = np.zeros(6)
        coil = np.zeros(11)

        dref = ErrorIntegrator()
        dref.update(error, np.array([0.6, 0.0, 0.0]), prev, coil)
        np.testing.assert_allclose(dref.value(), [0.0, 0.01, 0.01], atol=1e-8)

        big = ErrorIntegrator()
        big.update(np.array([1.0, 4.1, 1.0]), np.zeros(3), prev, coil)
        np.testing.assert_allclose(big.value(), [0.01, 0.0, 0.01], atol=1e-8)

        rail = ErrorIntegrator()
        rail.update(error, np.zeros(3), np.array([0.98, 0, 0, 0, 0, 0]), coil)
        np.testing.assert_allclose(rail.value(), [0.0, 0.0, 0.0], atol=1e-8)

        cs = ErrorIntegrator()
        cs_coil = np.zeros(11)
        cs_coil[0] = 0.90
        cs.update(error, np.zeros(3), prev, cs_coil)
        np.testing.assert_allclose(cs.value(), [0.0, 0.01, 0.01], atol=1e-8)

        pf7 = ErrorIntegrator()
        pf_coil = np.zeros(11)
        pf_coil[7] = 0.90
        pf7.update(error, np.zeros(3), prev, pf_coil)
        np.testing.assert_allclose(pf7.value(), [0.01, 0.0, 0.0], atol=1e-8)

    def test_reset_clears_and_old_meta_stays_25(self):
        from projects.exl_50u.dina_control.obs_v4 import OBS_V4_DIM, OBS_V4_TOTAL
        from projects.exl_50u.dina_control.obs_v5 import (
            OBS_V5_TOTAL, ErrorIntegrator, resolved_obs_version,
        )

        integ = ErrorIntegrator()
        integ.update(np.ones(3), np.zeros(3), np.zeros(6), np.zeros(11))
        self.assertGreater(float(integ.value()[0]), 0.0)
        integ.reset()
        np.testing.assert_allclose(integ.value(), [0.0, 0.0, 0.0])
        self.assertEqual(resolved_obs_version({"obs_version": "v4"}), "v4")
        self.assertEqual(resolved_obs_version({"obs_version": "v5"}), "v4")
        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v5",
                "integral": {"channels": ["ip", "rmin", "rmax"], "tau_ms": 100},
            }),
            "v5",
        )
        self.assertEqual(OBS_V4_DIM, 25)
        self.assertEqual(OBS_V4_TOTAL, 80)
        self.assertEqual(OBS_V5_TOTAL, 83)

    def test_l15_horizon_and_force_cap(self):
        from projects.exl_50u.dina_control.curriculum import (
            FORCE_AFTER_STEPS, GatedState, gated_next_level, horizon_for,
        )
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        self.assertEqual(horizon_for(0.75, start_ms=660), 540)
        self.assertEqual(horizon_for(0.75, start_ms=740), 460)
        self.assertEqual(FORCE_AFTER_STEPS, 60_000)
        held = GatedState()
        self.assertEqual(gated_next_level(held, 60_000, 0.5, 0.5, 0.5, 0.26), 0.0)
        self.assertEqual(held.forced, 0)
        promoted = GatedState()
        self.assertEqual(gated_next_level(promoted, 60_000, 0.5, 0.5, 0.5, 0.24), 0.5)
        self.assertEqual(promoted.forced, 1)

        def run(start):
            sim = DinaSimulator("l15", _cfg(
                _Plant([0.0] * 12),
                obs_version="v5",
                curriculum_mode="gated",
                curriculum_level=0.75,
                level_table=True,
                base_max_steps=200,
                full_max_steps=540,
                max_steps=200,
                start_ms_override=start,
                cutoff_ms=1200.0,
                is_evaluation=False,
            ))
            sim.reset()
            self.assertEqual(sim.start_ms, start)
            self.assertEqual(sim.max_steps, 1200 - start)
            steps = 0
            info = {}
            truncated = False
            while not truncated:
                _obs, _reward, terminated, truncated, info = sim.step(np.zeros(6))
                steps += 1
                self.assertFalse(terminated)
                self.assertLess(steps, 600)
            return steps, info

        steps, info = run(660)
        self.assertEqual(steps, 540)
        self.assertAlmostEqual(info["time_ms"], 1200.0)
        self.assertEqual(len(info["z_int"]), 3)
        steps, info = run(740)
        self.assertEqual(steps, 460)
        self.assertAlmostEqual(info["time_ms"], 1200.0)

    def test_signed_flat_bias_and_plant_error_is_not_a_disruption(self):
        from projects.exl_50u.dina_control.diagnostics import commit_episode, note_step
        from projects.exl_50u.dina_control.evaluate_suite import summarize_episode

        rows = []
        for t in range(800, 901):
            rows.append({
                "time_ms": t, "Ip": 480.0, "Ip_ref": 500.0,
                "Rmin": 0.30, "Rmin_ref": 0.31, "Rmax": 1.20, "Rmax_ref": 1.25,
                "kappa": 1.9, "kappa_ref": 1.9, "failure": False, "reward": 0.5,
                "start_ms": 700,
            })
        rows[-1]["z_ip"] = 1.5
        rows[-1]["z_rmin"] = -0.2
        rows[-1]["z_rmax"] = 0.4
        out = summarize_episode(rows, max_steps=len(rows))
        self.assertAlmostEqual(out["bias_ip_flat_kA"], 20.0)
        self.assertAlmostEqual(out["bias_rmin_flat_mm"], 10.0)
        self.assertAlmostEqual(out["bias_rmax_flat_mm"], 50.0)
        self.assertAlmostEqual(out["z_ip"], 1.5)
        self.assertEqual(out["plant_error"], 0)

        class Ep:
            def __init__(self, info):
                self.user_data = {}
                self.custom_metrics = {}
                self.length = 1
                self.info = info

            def last_info_for(self):
                return self.info

        ep = Ep({"failure": True, "failure_reason": "plant_error", "start_ms": 740})
        note_step(ep)
        commit_episode(ep)
        self.assertEqual(ep.custom_metrics["diag_plant_error"], 1.0)
        self.assertEqual(ep.custom_metrics["diag_disrupt"], 0.0)
        self.assertEqual(ep.custom_metrics["diag_dead"], 1.0)


class TestRound6(unittest.TestCase):
    def test_kappa_integral_ramps_and_clips_at_five(self):
        from projects.exl_50u.dina_control.obs_v6 import ErrorIntegrator, compose_v6

        integ = ErrorIntegrator()
        error = np.array([0.0, 0.0, 0.0, 1.0])
        quiet = np.zeros(4)
        for _ in range(100):
            integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 1.0, 0.0], atol=1e-8)
        for _ in range(400):
            integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 5.0, 0.0], atol=1e-6)
        integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 5.0, 0.0], atol=1e-6)
        stacked = compose_v6(np.ones(4), np.zeros(4), np.zeros(6), np.zeros(11), [9, 9, 9])
        np.testing.assert_allclose(stacked[25:28], [5.0, 5.0, 5.0], atol=1e-6)

    def test_kappa_dref_and_pf7_pause_only_their_channels(self):
        from projects.exl_50u.dina_control.obs_v6 import ErrorIntegrator

        error = np.array([1.0, 0.0, 1.0, 1.0])
        moving = ErrorIntegrator()
        moving.update(error, np.array([0.0, 0.0, 0.0, 0.6]), np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(moving.value(), [0.01, 0.0, 0.01], atol=1e-8)

        pf7 = ErrorIntegrator()
        coil = np.zeros(11)
        coil[7] = 0.90
        pf7.update(error, np.zeros(4), np.zeros(6), coil)
        np.testing.assert_allclose(pf7.value(), [0.01, 0.0, 0.0], atol=1e-8)

    def test_r5_meta_still_resolves_to_v5(self):
        from projects.exl_50u.dina_control.obs_v5 import OBS_V5_TOTAL, resolved_obs_version
        from projects.exl_50u.dina_control.obs_v6 import OBS_V6_TOTAL

        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v5",
                "integral": {"channels": ["ip", "rmin", "rmax"], "clip": 3.0},
            }),
            "v5",
        )
        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v6",
                "integral": {"channels": ["ip", "kappa", "rmax"], "clip": 5.0},
            }),
            "v6",
        )
        self.assertEqual(resolved_obs_version({"obs_version": "v6"}), "v4")
        self.assertEqual(OBS_V5_TOTAL, 83)
        self.assertEqual(OBS_V6_TOTAL, 86)

    def test_bias_tracker_and_floor(self):
        from projects.exl_50u.dina_control.rewards import combine_step_reward

        # The -20 floor is still applied before the +25 survival bonus.
        self.assertEqual(combine_step_reward(50.0, 0.0, 0.0, bias=30.0), 45.0)
        self.assertEqual(combine_step_reward(10.0, 0.0, 0.0, bias=40.0), 5.0)


class TestRound7(unittest.TestCase):
    def test_rmin_integral_ramps_clips_and_pf7_pauses_shape_only(self):
        from projects.exl_50u.dina_control.obs_v5 import ErrorIntegrator as V5
        from projects.exl_50u.dina_control.obs_v7 import ErrorIntegrator, compose_v7

        self.assertEqual(V5().clip, 3.0)
        integ = ErrorIntegrator()
        error = np.array([0.0, 1.0, 0.0, 0.0])
        quiet = np.zeros(4)
        for _ in range(100):
            integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 1.0, 0.0], atol=1e-8)
        for _ in range(400):
            integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 5.0, 0.0], atol=1e-6)
        integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.0, 5.0, 0.0], atol=1e-6)
        stacked = compose_v7(np.ones(4), np.zeros(4), np.zeros(6), np.zeros(11), [9, 9, 9])
        np.testing.assert_allclose(stacked[25:28], [5.0, 5.0, 5.0], atol=1e-6)

        pf7 = ErrorIntegrator()
        coil = np.zeros(11)
        coil[7] = 0.90
        pf7.update(np.ones(4), quiet, np.zeros(6), coil)
        np.testing.assert_allclose(pf7.value(), [0.01, 0.0, 0.0], atol=1e-8)

    def test_run_meta_resolves_v5_v6_and_v7(self):
        from projects.exl_50u.dina_control.obs_v5 import resolved_obs_version
        from projects.exl_50u.dina_control.obs_v7 import OBS_V7_TOTAL

        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v5",
                "integral": {"channels": ["ip", "rmin", "rmax"], "clip": 3.0},
            }),
            "v5",
        )
        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v6",
                "integral": {"channels": ["ip", "kappa", "rmax"], "clip": 5.0},
            }),
            "v6",
        )
        self.assertEqual(
            resolved_obs_version({
                "obs_version": "v7",
                "integral": {"channels": ["ip", "rmin", "rmax"], "clip": 5.0},
            }),
            "v7",
        )
        self.assertEqual(resolved_obs_version({"obs_version": "v7"}), "v4")
        self.assertEqual(OBS_V7_TOTAL, 88)

    def test_bias_gate_opens_only_on_a_real_flat_top(self):
        from projects.exl_50u.dina_control.rewards import BiasTracker, bias_penalty

        scale = [25.0, 0.020, 0.050, 0.1]
        error = np.array([25.0, 0.0, 0.0, 0.0])
        moving = np.array([1.0, 1.0, 1.0, 1.0])
        flat = np.zeros(4)

        early = BiasTracker(scale)
        for _ in range(99):
            mean, penalty = early.update(error, flat)
        self.assertEqual(early.elapsed_ms, 99.0)
        self.assertEqual(early.gate, 0.0)
        self.assertEqual(penalty, 0.0)
        np.testing.assert_allclose(mean, 0.0)

        held = BiasTracker(scale)
        for _ in range(100):
            held.update(error, moving)
        for _ in range(29):
            mean, penalty = held.update(error, flat)
        self.assertEqual(held.flat_ms, 29.0)
        self.assertEqual(held.gate, 0.0)
        self.assertEqual(penalty, 0.0)
        np.testing.assert_allclose(mean, 0.0)
        held.update(error, flat)
        self.assertEqual(held.flat_ms, 30.0)
        self.assertEqual(held.gate, 1.0)
        for _ in range(99):
            mean, penalty = held.update(error, flat)
        expected = 1.0 - (0.99 ** 100)
        self.assertAlmostEqual(float(mean[0]), expected, places=6)
        self.assertAlmostEqual(penalty, 2.0 * expected, delta=0.02)
        self.assertAlmostEqual(penalty, 1.26, delta=0.02)
        held.update(error, moving)
        self.assertEqual(held.gate, 0.0)
        self.assertEqual(held.last_b, 0.0)
        np.testing.assert_allclose(held.m, 0.0)
        self.assertEqual(bias_penalty([2.0, 2.0, 2.0], 1.0), 12.0)
        self.assertEqual(bias_penalty([5.0, 5.0, 5.0], 1.0), 12.0)
        self.assertEqual(bias_penalty([2.0, 2.0, 2.0], 0.0), 0.0)

    def test_learning_rate_waits_for_l2(self):
        from projects.exl_50u.dina_control.default_ray import lr_for_step

        self.assertAlmostEqual(lr_for_step(400_000, None), 3e-4)
        self.assertAlmostEqual(lr_for_step(310_000, 250_000), 2e-4)
        self.assertAlmostEqual(lr_for_step(370_000, 250_000), 1e-4)
        self.assertAlmostEqual(lr_for_step(600_000, 250_000), 3e-5)
        self.assertAlmostEqual(lr_for_step(600_000, 500_000), 1.333333e-4, places=6)


if __name__ == "__main__":
    unittest.main()
