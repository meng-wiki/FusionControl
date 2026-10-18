#!/usr/bin/env python3
"""Error-observation retrain (plan error-obs-retrain-plan.md): obs v3, start bias,
two-phase targets, gated curriculum, 1200 ms cutoff, PF3/PF4, phase-split eval,
stage gates, multi-node endpoints and the eval-node watcher."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control import references as refs
from projects.exl_50u.dina_control.curriculum import (
    CHECK_EVERY_STEPS, FORCE_AFTER_STEPS, GatedState, gated_next_level, level_spec,
)
from projects.exl_50u.dina_control.default_ray import ACTION_MAX, ACTION_MIN, dina_root
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM
from projects.exl_50u.dina_control.obs_v3 import OBS_V3_DIM, ErrorObservation, load_v3_scales
from projects.exl_50u.dina_control.start_bias import (
    biased_action, biased_volts, box_normalized, inverted_voltage_path, pair_bias,
    raw_row, start_bias_volts,
)

HAVE_CSV = inverted_voltage_path(14795).is_file()


class ShiftPlant:
    """Plant whose state is the target plus a fixed error, so obs can be compared."""

    def __init__(self, offset=(0.0, 0.0, 0.0, 0.0), ipf_scale=1.0, t0=700.0, fail_at=None):
        self.offset = np.asarray(offset, dtype=float)
        self.ipf_scale = float(ipf_scale)
        self.t = float(t0)
        self.t0 = float(t0)
        self.fail_at = fail_at
        self.target_fn = refs.ka500_target
        self.last_action = None
        self.last_reset_kwargs = {}

    def reset(self, shot=14795, checkpoint_ms=700, **kwargs):
        self.t = float(checkpoint_ms)
        self.last_reset_kwargs = dict(kwargs, shot=shot, checkpoint_ms=checkpoint_ms)
        return self._obs()

    def step(self, action=None, **kwargs):
        self.last_action = np.asarray(action, dtype=float).ravel()
        self.t += 1.0
        return self._obs()

    def _obs(self):
        target = self.target_fn(self.t)
        state = target + self.offset
        failure = self.fail_at is not None and self.t >= self.fail_at
        return {
            "Ip": float(state[0]) * 1000.0, "Rmin": float(state[1]),
            "Rmax": float(state[2]), "kappa": float(state[3]),
            "time_ms": self.t, "I_PF": (np.arange(12) * 1000.0 * self.ipf_scale).tolist(),
            "failure": bool(failure),
        }


def _cfg(engine, **extra):
    cfg = {
        "engine": engine, "obs_version": "v3", "action_dim": 6,
        "shot": 14795, "fixed_shot": 14795, "train_shots": [14795],
        "max_steps": 500, "apply_obs_noise": False, "apply_obs_delay": False,
        "target_mode": "table", "start_ms_override": 700,
        "action_bias": {"enabled": False}, "pf34_enabled": True,
        "ignore_curriculum_file": True, "seed": 0,
    }
    cfg.update(extra)
    return cfg


class TestObsV3(unittest.TestCase):
    def test_dimension_and_blocks(self):
        sim = DinaSimulator("v3", _cfg(ShiftPlant()))
        obs, _ = sim.reset()
        self.assertEqual(sim.observation_dim, OBS_WITH_CRITIC_DIM)
        self.assertEqual(obs.shape, (OBS_WITH_CRITIC_DIM,))
        self.assertEqual(OBS_V3_DIM, 25)
        self.assertEqual(obs[:OBS_V3_DIM].shape, (OBS_V3_DIM,))

    def test_no_target_leak_same_error_same_obs(self):
        """Same error, different target and plant state -> identical observation."""
        offset = (-20.0, 0.004, -0.02, 0.05)
        sims = []
        for target_fn in (refs.ka500_target, refs.ka400_14079_target):
            plant = ShiftPlant(offset=offset)
            plant.target_fn = target_fn
            shot = 14795 if target_fn is refs.ka500_target else refs.TEST_SHOT
            sims.append((DinaSimulator("leak", _cfg(plant, shot=shot, fixed_shot=shot,
                                                    train_shots=[shot], target_mode="fixed")),
                         target_fn))
        obs_a, _ = sims[0][0].reset()
        obs_b, _ = sims[1][0].reset()
        # e, previous voltage, coils and the critic agree. dref follows the target rate.
        np.testing.assert_allclose(obs_a[:4], obs_b[:4], atol=1e-6)
        np.testing.assert_allclose(obs_a[8:], obs_b[8:], atol=1e-6)
        for _ in range(10):
            obs_a = sims[0][0].step(np.zeros(6))[0]
            obs_b = sims[1][0].step(np.zeros(6))[0]
        np.testing.assert_allclose(obs_a[:4], obs_b[:4], atol=1e-5)
        np.testing.assert_allclose(obs_a[8:14], obs_b[8:14], atol=1e-5)

    def test_coil_current_enters_policy_obs(self):
        obs = []
        for scale in (1.0, 50.0):
            sim = DinaSimulator("ipf", _cfg(ShiftPlant(offset=(5, 0, 0, 0), ipf_scale=scale)))
            sim.reset()
            obs.append(sim.step(np.zeros(6))[0])
        np.testing.assert_allclose(obs[0][:14], obs[1][:14])
        self.assertFalse(np.allclose(obs[0][14:20], obs[1][14:20]))
        self.assertFalse(np.allclose(obs[0][OBS_V3_DIM:], obs[1][OBS_V3_DIM:]))

    def test_error_scale_integral_and_difference(self):
        scales = load_v3_scales()
        eo = ErrorObservation(scales)
        eo.reset([25.0, 0.0, 0.0, 0.0])
        first = eo.blocks(np.zeros(4), np.zeros(6))
        self.assertAlmostEqual(first["e"][0], 1.0)
        self.assertAlmostEqual(first["e_int"][0], 0.0)
        self.assertAlmostEqual(first["e_diff"][0], 0.0)
        for _ in range(int(scales["tau_int_ms"])):
            eo.update([25.0, 0.0, 0.0, 0.0])
        later = eo.blocks(np.zeros(4), np.zeros(6))
        # Default is the conditional integrator: 100 ms of a one-scale error is 1.
        self.assertEqual(scales["int_mode"], "conditional")
        steps = int(scales["tau_int_ms"])
        self.assertAlmostEqual(later["e_int"][0], steps / float(scales["tau_int_ms"]), places=5)
        eo.update([50.0, 0, 0, 0])
        self.assertAlmostEqual(eo.blocks(np.zeros(4), np.zeros(6))["e_diff"][0], 1.0)
        clipped = eo.blocks(np.array([10.0, 0, 0, 0]), np.zeros(6))
        self.assertEqual(clipped["dref"][0], scales["clip"])


def _closed_form(error, steps, dt=1.0, t_i=50.0, tau_leak=1000.0):
    """Closed form of I <- I*(1-dt/tau_leak) + (dt/T_I)*e, before the state clip."""
    decay = 1.0 - dt / tau_leak
    gain = dt / t_i
    return (gain / (1.0 - decay)) * error * (1.0 - decay ** steps)


class TestTrueIntegral(unittest.TestCase):
    """Conditional integral is packed. The leaky mode remains only for old metas."""

    def _integral(self, error, steps=0):
        scales = load_v3_scales()
        eo = ErrorObservation(scales)
        eo.reset(error)
        for _ in range(steps):
            eo.update(error, volt_norm=np.zeros(6))
        return eo

    def test_constant_error_at_50_and_200_ms(self):
        error = [25.0, 0.02, -0.05, 0.1]
        scale = np.asarray(load_v3_scales()["err_scale"], dtype=float)
        for steps, expect_ip in ((50, 0.5), (200, 2.0)):
            eo = self._integral(error, steps)
            got = eo.blocks(np.zeros(4), np.zeros(6))["e_int"]
            np.testing.assert_allclose(got, expect_ip * np.sign(error), rtol=0, atol=1e-6)
            np.testing.assert_allclose(eo._int, expect_ip * np.sign(error) * scale, atol=1e-6)
            self.assertAlmostEqual(got[0], expect_ip, places=6)
        packed = eo.compose(np.zeros(4), np.zeros(6))
        self.assertEqual(packed.shape, (25,))
        np.testing.assert_allclose(packed[0:4], eo.blocks(np.zeros(4), np.zeros(6))["e"], atol=1e-6)
        np.testing.assert_allclose(packed[4:8], 0.0, atol=1e-6)
        np.testing.assert_allclose(packed[20:24], eo.blocks(np.zeros(4), np.zeros(6))["e_int"], atol=1e-6)

    def test_state_is_clipped_and_can_unwind(self):
        scales = load_v3_scales()
        limit = float(scales["int_clip"]) * float(scales["err_scale"][0])
        eo = ErrorObservation(scales)
        eo.reset([0.0, 0, 0, 0])
        # An error past 2 scales is paused, so a huge step does not move the state.
        eo.update([1.0e6, 0, 0, 0], volt_norm=np.zeros(6))
        self.assertEqual(eo._int[0], 0.0)
        for _ in range(400):
            eo.update([50.0, 0, 0, 0], volt_norm=np.zeros(6))
        self.assertAlmostEqual(eo._int[0], limit)
        self.assertEqual(eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0], float(scales["int_clip"]))
        eo.update([-25.0, 0, 0, 0], volt_norm=np.zeros(6))
        self.assertAlmostEqual(eo._int[0], limit - 0.25)
        self.assertLess(eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0], float(scales["int_clip"]))

    def test_leaky_mode_is_not_the_policy_default(self):
        scales = dict(load_v3_scales())
        scales["int_mode"] = "integral"
        scales["tau_int_ms"] = 50.0
        scales["tau_leak_ms"] = 1000.0
        eo = ErrorObservation(scales)
        eo.reset([25.0, 0, 0, 0])
        for _ in range(50):
            eo.update([25.0, 0, 0, 0])
        self.assertAlmostEqual(eo._int[0], _closed_form(25.0, 50), places=6)

    def test_reset_clears_integral_state(self):
        eo = self._integral([25.0, 0, 0, 0], 200)
        self.assertGreater(abs(eo._int[0]), 1.0)
        eo.reset([25.0, 0, 0, 0])
        np.testing.assert_array_equal(eo._int, np.zeros(4))
        self.assertEqual(eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0], 0.0)
        eo.update([25.0, 0, 0, 0], volt_norm=np.zeros(6))
        self.assertAlmostEqual(eo._int[0], 0.25)

    def test_missing_int_mode_stays_lowpass(self):
        scales = load_v3_scales()
        scales.pop("int_mode", None)
        scales.pop("tau_leak_ms", None)
        scales["tau_int_ms"] = 50.0
        eo = ErrorObservation(scales)
        self.assertEqual(eo.int_mode, "lowpass")
        eo.reset([25.0, 0, 0, 0])
        for _ in range(50):
            eo.update([25.0, 0, 0, 0])
        got = eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0]
        self.assertAlmostEqual(got, 1.0 - 0.98 ** 50, places=5)
        self.assertGreater(got, 0.6)
        self.assertLess(got, 0.7)

    def test_config_fingerprint_run_meta_and_old_eval(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import (
            apply_run_meta, config_fingerprint, write_run_meta,
        )

        cfg = get_config(start_docker=False)
        self.assertEqual(cfg.simulator.int_mode, "conditional")
        self.assertEqual(float(cfg.simulator.tau_int_ms), 100.0)
        integral_hash = config_fingerprint(cfg)
        cfg.simulator.int_mode = "lowpass"
        self.assertNotEqual(integral_hash, config_fingerprint(cfg))
        cfg.simulator.int_mode = "conditional"
        with tempfile.TemporaryDirectory() as tmp:
            write_run_meta(cfg, Path(tmp), 0, "integral")
            meta = json.loads((Path(tmp) / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["int_mode"], "conditional")
            self.assertEqual(float(meta["tau_int_ms"]), 100.0)
            self.assertEqual(meta["simulator"]["int_mode"], "conditional")
            self.assertEqual(float(meta["simulator"]["tau_int_ms"]), 100.0)
            self.assertEqual(meta["cfghash"], integral_hash)
            old = {"simulator": {"obs_version": "v3", "pf34_enabled": True,
                                 "action_bias": {"enabled": False}}}
            (Path(tmp) / "run_meta.json").write_text(json.dumps(old), encoding="utf-8")
            apply_run_meta(cfg, tmp)
        self.assertEqual(str(cfg.simulator.int_mode), "lowpass")
        plant = ShiftPlant(offset=(-25.0, 0.0, 0.0, 0.0))
        sim_cfg = cfg.simulator.to_dict()
        sim_cfg.update(_cfg(plant, int_mode="lowpass", tau_int_ms=50.0,
                            action_bias={"enabled": False}))
        sim = DinaSimulator("oldmeta", sim_cfg)
        self.assertEqual(sim._err_obs.int_mode, "lowpass")
        sim.reset()
        obs = None
        for _ in range(50):
            obs = sim.step(np.zeros(6))[0]
        got = sim._err_obs.blocks(np.zeros(4), np.zeros(6))["e_int"][0]
        self.assertAlmostEqual(float(got), 1.0 - 0.98 ** 50, places=4)
        self.assertEqual(int(obs.shape[0]), OBS_WITH_CRITIC_DIM)


class TestStartBias(unittest.TestCase):
    def test_piecewise_map_hits_bias_and_box(self):
        lo, hi = np.asarray(ACTION_MIN, float), np.asarray(ACTION_MAX, float)
        bias = np.array([-200.0, 20.0, 0.0, 5.0, -150.0, -100.0])
        np.testing.assert_allclose(biased_volts(np.zeros(6), bias, lo, hi), bias)
        np.testing.assert_allclose(biased_volts(np.ones(6), bias, lo, hi), hi)
        np.testing.assert_allclose(biased_volts(-np.ones(6), bias, lo, hi), lo)
        action = np.array([0.3, -0.7, 0.1, -0.2, 0.9, -0.95])
        np.testing.assert_allclose(
            biased_action(biased_volts(action, bias, lo, hi), bias, lo, hi), action, atol=1e-9)
        np.testing.assert_allclose(box_normalized(lo, lo, hi), -np.ones(6))

    def test_pair_mapping(self):
        row = {"V_CS": -100.0, "V_PS1": 10.0, "V_PS2": 20.0, "V_PS3": 99.0, "V_PS4": 99.0,
               "V_PS5": 1.0, "V_PS6": 3.0, "V_PS7": -5.0, "V_PS8": -7.0,
               "V_PS9": 2.0, "V_PS10": 4.0}
        np.testing.assert_allclose(pair_bias(row), [-100.0, 15.0, 0.0, 2.0, -6.0, 3.0])

    @unittest.skipUnless(HAVE_CSV, "DINA inverted_voltage csv 不在本机")
    def test_exact_start_row_from_dina_file(self):
        row = raw_row(14795, 700)
        self.assertEqual(float(row["t_dina_ms"]), 700.0)
        bias = start_bias_volts(14795, 700)
        self.assertAlmostEqual(bias[0], row["V_CS"], places=6)
        self.assertAlmostEqual(bias[1], 0.5 * (row["V_PS1"] + row["V_PS2"]), places=6)
        self.assertEqual(bias[2], 0.0)
        # 14488 at 740 ms has V_CS = +133 V, above the CS box: clipped inside it.
        high = start_bias_volts(14488, 740)
        self.assertLess(high[0], ACTION_MAX[0])
        self.assertTrue(inverted_voltage_path(refs.TEST_SHOT).is_file())

    @unittest.skipUnless(HAVE_CSV, "DINA inverted_voltage csv 不在本机")
    def test_zero_action_applies_bias_and_prev_action_reports_total(self):
        plant = ShiftPlant()
        sim = DinaSimulator("bias", _cfg(plant, action_bias={"enabled": True}))
        obs, info = sim.reset()
        bias = start_bias_volts(14795, 700)
        np.testing.assert_allclose(info["action_bias_v"], bias)
        np.testing.assert_allclose(obs[8:14], box_normalized(bias, ACTION_MIN, ACTION_MAX), atol=1e-6)
        sim.step(np.zeros(6))
        sent = plant.last_action
        self.assertAlmostEqual(sent[0], bias[0])
        self.assertAlmostEqual(sent[1], bias[1])
        self.assertAlmostEqual(sent[2], bias[1])
        self.assertAlmostEqual(sent[3], 0.0)

    def test_policy_mean_starts_at_zero_with_bias(self):
        try:
            from projects.exl_50u.dina_control.train_callback import mean_init_target
        except ImportError:
            self.skipTest("ray 不可用")
        self.assertEqual(mean_init_target({"action_bias": {"enabled": True}, "action_dim": 6}),
                         [0.0] * 6)
        zero_v = [0.875, 0, 0, 0, 0, 0]
        self.assertEqual(mean_init_target({"action_bias": {"enabled": False},
                                           "zero_volt_action": zero_v}), zero_v)


class TestTwoPhaseTargets(unittest.TestCase):
    def test_ip_reaches_800_value_at_800_ms_under_rate_cap(self):
        rng = np.random.default_rng(3)
        sampler = refs.TwoPhaseSampler({"mode_probs": {"two_phase": 1.0}}, rng)
        for _ in range(200):
            t0 = float(rng.choice([660, 680, 700, 720, 740]))
            anchor = (float(rng.uniform(280, 420)), 0.27, 1.29, 1.5)
            params = sampler.sample(14488, t0, anchor, level_spec(1.0))
            times = np.arange(t0, 1200.0 + 1e-9, 1.0)
            ip = np.array([refs.two_phase_target(params, t)[0] for t in times])
            self.assertAlmostEqual(refs.two_phase_target(params, 800.0)[0], params.ip_800_kA, places=6)
            ramp = ip[times <= 800.0]
            self.assertLessEqual(float(np.max(np.abs(np.diff(ramp)))), 1.5 + 1e-6)
            self.assertLessEqual(float(np.max(np.abs(np.diff(ip)))), 1.5 + 1e-6)
            shape = refs.two_phase_target(params, 800.0)[1:]
            for value, key in zip(shape, ("Rmin", "Rmax", "kappa")):
                lo, hi = refs.SHAPE_RANGES[key]
                self.assertGreaterEqual(value, lo - 1e-9)
                self.assertLessEqual(value, hi + 1e-9)

    def test_unreachable_flat_catches_up_after_800(self):
        params = refs.build_two_phase(740.0, (350.0, 0.27, 1.29, 1.5), 550.0, refs.SHAPE_NOMINAL)
        self.assertTrue(params.catch_up)
        self.assertAlmostEqual(params.ip_800_kA, 350.0 + 1.5 * 60.0)
        self.assertAlmostEqual(refs.two_phase_target(params, 1200.0)[0], 550.0)
        self.assertLess(refs.two_phase_target(params, 850.0)[0], 550.0)

    def test_flat_phase_changes(self):
        params = refs.build_two_phase(
            700.0, (350.0, 0.27, 1.29, 1.5), 450.0, (0.30, 1.27, 1.70),
            ip_change=(900.0, 400.0, 1.0), shape_change=(1000.0, 40.0, (0.28, 1.22, 1.55)))
        self.assertAlmostEqual(refs.two_phase_target(params, 899.0)[0], 450.0)
        self.assertAlmostEqual(refs.two_phase_target(params, 925.0)[0], 425.0)
        self.assertAlmostEqual(refs.two_phase_target(params, 1100.0)[0], 400.0)
        np.testing.assert_allclose(refs.two_phase_target(params, 1100.0)[1:], (0.28, 1.22, 1.55))

    def test_sim_two_phase_mode_uses_level_table(self):
        plant = ShiftPlant()
        sim = DinaSimulator("tp", _cfg(plant, target_mode="two_phase_only", is_evaluation=False,
                                       start_ms_override=None, curriculum_mode="gated",
                                       max_steps=None, base_max_steps=200, full_max_steps=400,
                                       start_ms_choices=[660, 680, 700, 720, 740]))
        sim.config.pop("start_ms_override")
        self.assertEqual(sim.max_steps, 200)
        starts = {sim.reset()[1]["start_ms"] for _ in range(20)}
        self.assertTrue(starts.issubset({660, 680, 700, 720, 740}) and len(starts) > 2)
        self.assertEqual(sim._params_dict()["mode"], "two_phase")
        sim.set_curriculum_level(1.0)
        self.assertEqual(sim.max_steps, 540)
        starts = {sim.reset()[1]["start_ms"] for _ in range(40)}
        self.assertTrue(starts.issubset({660, 680, 700, 720, 740}) and len(starts) > 2)


class TestTestShotTable(unittest.TestCase):
    def test_14079_table(self):
        np.testing.assert_allclose(refs.ka400_14079_target(700.0), [300, 0.27, 1.16, 1.5])
        np.testing.assert_allclose(refs.ka400_14079_target(750.0), [350, 0.31, 1.205, 1.7])
        np.testing.assert_allclose(refs.ka400_14079_target(1200.0), [400, 0.27, 1.25, 1.7])
        self.assertEqual(refs.ka400_14079_target(749.0)[3] < 1.7, True)
        for t in (750.0, 800.0, 1000.0, 1199.0):
            self.assertAlmostEqual(refs.ka400_14079_target(t)[3], 1.7)
        book = refs.ReferenceBook()
        np.testing.assert_allclose(book.target(refs.TEST_SHOT, 900.0), [400, 0.31, 1.25, 1.7])

    def test_phase_boundary(self):
        self.assertEqual(refs.phase_of(799.0), "ramp")
        self.assertEqual(refs.phase_of(800.0), "flat")


class TestCutoffAndPf34(unittest.TestCase):
    def test_episode_truncates_at_1200_ms(self):
        plant = ShiftPlant()
        sim = DinaSimulator("cut", _cfg(plant, start_ms_override=740, max_steps=1000))
        sim.reset()
        steps, info, trunc = 0, {}, False
        while not trunc:
            _, _, term, trunc, info = sim.step(np.zeros(6))
            steps += 1
            self.assertFalse(term)
        self.assertEqual(steps, 460)
        self.assertAlmostEqual(info["time_ms"], 1200.0)
        self.assertEqual(info["phase"], "flat")

    def test_pf34_limit_and_resistance_reach_the_plant(self):
        self.assertEqual(ACTION_MIN[2], -172.0)
        self.assertEqual(ACTION_MAX[2], 172.0)
        plant = ShiftPlant()
        sim = DinaSimulator("pf34", _cfg(plant, pf34_res_ohm=0.00277, action_operators=[{
            "name": "rescale", "params": {"min_value": list(ACTION_MIN),
                                          "max_value": list(ACTION_MAX), "forward_mode": False}}]))
        sim.reset()
        self.assertTrue(plant.last_reset_kwargs["pf34_connect"])
        self.assertAlmostEqual(plant.last_reset_kwargs["pf34_res_ohm"], 0.00277)
        sim.step(np.array([0, 0, 1.0, 0, 0, 0]))
        self.assertAlmostEqual(plant.last_action[3], 172.0)
        self.assertAlmostEqual(plant.last_action[4], 172.0)


class TestGatedCurriculum(unittest.TestCase):
    def test_three_passing_checks_promote(self):
        state = GatedState()
        for _ in range(2):
            self.assertEqual(gated_next_level(state, CHECK_EVERY_STEPS, 0.05, 0.05, 0.05), 0.0)
        self.assertEqual(gated_next_level(state, CHECK_EVERY_STEPS, 0.05, 0.05, 0.05), 0.5)
        self.assertEqual(state.forced, 0)

    def test_failed_check_resets_and_force_after_240k(self):
        state = GatedState()
        gated_next_level(state, CHECK_EVERY_STEPS, 0.05, 0.05, 0.05)
        gated_next_level(state, CHECK_EVERY_STEPS, 0.20, 0.05, 0.05)
        self.assertEqual(state.passes, 0)
        steps = CHECK_EVERY_STEPS
        level = 0.0
        while level == 0.0:
            level = gated_next_level(state, steps, 0.5, 0.5, 0.5)
        self.assertEqual(level, 0.5)
        self.assertEqual(state.forced, 1)
        self.assertGreaterEqual(state.history[-1]["steps_at_previous_level"], FORCE_AFTER_STEPS)

    def test_level_table(self):
        self.assertEqual(level_spec(0.0)["horizon"], 200)
        for level in (0.0, 0.5, 1.0):
            self.assertEqual(level_spec(level)["start_ms"], (660, 680, 700, 720, 740))
        self.assertEqual(level_spec(1.0)["horizon"], 540)
        self.assertIn("dina", level_spec(1.0)["physics"])
        for spec in (level_spec(0.0), level_spec(0.5), level_spec(1.0)):
            self.assertGreater(min(spec["start_ms"]) + spec["horizon"], 800)

    def test_gated_state_round_trip(self):
        try:
            from projects.exl_50u.dina_control.train_callback import (
                gated_state_payload, restore_gated_state,
            )
        except ImportError:
            self.skipTest("ray 不可用")
        state = GatedState(level=0.5, passes=2, steps_at_level=12000, forced=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curriculum.json"
            path.write_text(json.dumps({"level": 0.5, **gated_state_payload(state)}))
            back = GatedState()
            self.assertTrue(restore_gated_state(back, str(path)))
        self.assertEqual((back.level, back.passes, back.forced), (0.5, 2, 1))


def _row(t, ip, ip_ref, failure=False, start=700, shape=(0.31, 1.25, 1.9), ref=(0.31, 1.25, 1.9)):
    return {"time_ms": t, "Ip": ip, "Ip_ref": ip_ref, "Rmin": shape[0], "Rmin_ref": ref[0],
            "Rmax": shape[1], "Rmax_ref": ref[1], "kappa": shape[2], "kappa_ref": ref[2],
            "failure": failure, "reward": 0.5, "start_ms": start}


class TestPhaseSplitEval(unittest.TestCase):
    def test_summary_splits_ramp_and_flat(self):
        from projects.exl_50u.dina_control.evaluate_suite import summarize_episode
        rows = [_row(t, 400.0 * 1.10 if t < 800 else 500.0 * 1.02, 400.0 if t < 800 else 500.0,
                     shape=(0.32, 1.25, 1.9))
                for t in range(701, 1201)]
        out = summarize_episode(rows, max_steps=500)
        self.assertAlmostEqual(out["mae_ip_rel_ramp"], 0.10)
        self.assertAlmostEqual(out["mae_ip_rel_flat"], 0.02)
        self.assertAlmostEqual(out["mae_rmin_mm_ramp"], 10.0)
        self.assertEqual(out["survive_full"], 1)
        self.assertEqual(out["survive_ramp"], 1.0)
        self.assertAlmostEqual(out["ip_800_900"], 510.0)
        self.assertAlmostEqual(out["max_ip_rel_780_840"], 0.10)

    def test_disruption_counts_only_earlier_steps(self):
        from projects.exl_50u.dina_control.evaluate_suite import summarize_episode
        rows = [_row(t, 400.0, 400.0) for t in range(701, 760)]
        rows.append(_row(760, 100.0, 400.0, failure=True))
        out = summarize_episode(rows, max_steps=500)
        self.assertEqual(out["survive_full"], 0)
        self.assertEqual(out["survive_ramp"], 0.0)
        self.assertEqual(out["disrupt_phase"], "ramp")
        self.assertAlmostEqual(out["mae_ip_rel_ramp"], 0.0)
        self.assertTrue(np.isnan(out["mae_ip_rel_flat"]))

    def test_suites(self):
        from projects.exl_50u.dina_control.evaluate_suite import GRID_SHAPES, _suite_for
        grid = _suite_for("grid")
        self.assertEqual(len(grid), 5 * 3 * 5)
        self.assertTrue(all(spec["max_steps"] == 1200 - spec["start_ms"] for spec in grid))
        for shape in GRID_SHAPES:
            for value, key in zip(shape, ("Rmin", "Rmax", "kappa")):
                lo, hi = refs.SHAPE_RANGES[key]
                self.assertTrue(lo <= value <= hi)
        test = _suite_for("test")
        self.assertTrue(all(spec["shot"] == refs.TEST_SHOT and spec["max_steps"] == 500
                            for spec in test))
        self.assertEqual({spec["apply_noise"] for spec in test}, {False, True})
        val = _suite_for("val")
        self.assertTrue(any(spec["target_mode"] == "two_phase" for spec in val))
        self.assertTrue(any(spec["target_mode"] == "table" for spec in val))

    def test_grid_episode_rolls_on_shift_plant(self):
        from projects.exl_50u.dina_control import evaluate_suite as ev
        spec = ev._two_phase_spec(14795, 550.0, ev.GRID_SHAPES[1], 740)

        class Cfg:
            simulator = _cfg(None, action_bias={"enabled": False})
        sim_cfg = ev._sim_config(Cfg, spec, 0, spec["max_steps"])
        sim_cfg["engine"] = ShiftPlant(offset=(-5, 0, 0, 0))
        sim = DinaSimulator("grid", sim_cfg)
        rows = ev._roll_episode(sim, lambda obs: np.zeros(6), spec["max_steps"])
        self.assertEqual(len(rows), 460)
        self.assertTrue(rows[0]["catch_up"])
        out = ev.summarize_episode(rows, max_steps=spec["max_steps"])
        self.assertEqual(out["survive_full"], 1)
        self.assertGreater(out["steps_flat"], 0)


class TestStageGates(unittest.TestCase):
    def _progress(self, err_ramp, err_flat, early=0.0):
        import pandas as pd
        steps = np.arange(6000, 900001, 6000)
        return pd.DataFrame({
            "num_env_steps_sampled_lifetime": steps,
            "dina/early_frac": early,
            "dina/err_ip_ramp_two_phase": np.linspace(err_ramp + 0.01, err_ramp, steps.size),
            "dina/err_ip_flat_two_phase": np.full(steps.size, err_flat),
            "env_runners/episode_len_mean": 180.0,
            "dina/cs_v_mean": -300.0,
        })

    def _episodes(self, mae_ramp=0.05, mae_flat=0.03, survive=1.0, ip=470.0):
        import pandas as pd
        rows = [{"split": "val", "target_mode": "table", "shot": 14795, "apply_noise": False,
                 "survive_full": 1, "ip_800_900": ip, "mae_ip_rel_ramp": mae_ramp,
                 "mae_ip_rel_flat": mae_flat}]
        for i in range(75):
            rows.append({"split": "grid", "target_mode": "two_phase", "shot": 14795,
                         "survive_ramp": 1.0, "survive_full": survive if i else 1.0,
                         "mae_ip_rel_ramp": mae_ramp, "mae_ip_rel_flat": mae_flat,
                         "mae_rmin_mm_ramp": 8.0, "mae_rmax_mm_ramp": 30.0, "mae_kappa_ramp": 0.05,
                         "mae_rmin_mm_flat": 6.0, "mae_rmax_mm_flat": 25.0, "mae_kappa_flat": 0.04})
        return pd.DataFrame(rows)

    def test_a900k_passes_and_fails_on_flat_error(self):
        from projects.exl_50u.dina_control.stage_gate import phase_gate_ok
        ok, detail = phase_gate_ok(self._progress(0.06, 0.05), self._episodes(), "a900k")
        self.assertTrue(ok, detail["checks"])
        ok, detail = phase_gate_ok(self._progress(0.06, 0.09), self._episodes(), "a900k")
        self.assertFalse(ok)
        self.assertFalse(detail["checks"]["train_err_flat"])
        ok, detail = phase_gate_ok(self._progress(0.06, 0.05), self._episodes(mae_flat=0.07), "a900k")
        self.assertFalse(detail["checks"]["grid_mae_flat"])

    def test_b_is_stricter(self):
        from projects.exl_50u.dina_control.stage_gate import b_seeds_ok, phase_gate_ok
        ok, detail = phase_gate_ok(self._progress(0.06, 0.05), self._episodes(), "b")
        self.assertFalse(ok)
        self.assertFalse(detail["checks"]["table_ip_800_900"])
        self.assertTrue(b_seeds_ok([True, True, True, True, False])[0])
        self.assertFalse(b_seeds_ok([True, True, True, False, False])[0])

    def test_a240k(self):
        from projects.exl_50u.dina_control.stage_gate import a240k_ok
        ok, _ = a240k_ok(self._progress(0.1, 0.1), self._episodes(ip=360.0))
        self.assertTrue(ok)
        ok, detail = a240k_ok(self._progress(0.1, 0.1), self._episodes(ip=300.0))
        self.assertFalse(detail["checks"]["table_ip_800_900"])


class TestMultinode(unittest.TestCase):
    def test_parse_endpoints_and_registry(self):
        from projects.exl_50u.dina_control.multinode import parse_endpoints, write_registry
        self.assertEqual(parse_endpoints("a:5560-5562,b:6000"),
                         [("a", 5560), ("a", 5561), ("a", 5562), ("b", 6000)])
        with tempfile.TemporaryDirectory() as tmp:
            write_registry(Path(tmp), "cn1", [5560, 5561])
            write_registry(Path(tmp), "cn2", [5560])
            self.assertEqual(parse_endpoints(f"@{tmp}"),
                             [("cn1", 5560), ("cn1", 5561), ("cn2", 5560)])

    def test_worker_to_endpoint_mapping(self):
        try:
            from fusion_control.trainer.trainer_rl_ray import assign_engine_port, ray_forward_env
        except ImportError:
            self.skipTest("ray 不可用")
        endpoints = [("cn1", 5560), ("cn2", 5560), ("cn2", 5561)]
        seen = []
        for worker in (1, 2, 3, 4):
            engine = {"port": 0, "host": "127.0.0.1"}
            assign_engine_port(engine, {"worker_index": worker}, socket_enabled=True,
                               port_key="port", base_port=5560, evaluation_port=None,
                               num_env_runners=3, endpoints=endpoints)
            seen.append((engine["host"], engine["port"]))
        self.assertEqual(seen, endpoints + endpoints[:1])
        engine = {"port": 0}
        assign_engine_port(engine, {"worker_index": 0, "is_evaluation": True}, socket_enabled=True,
                           port_key="port", base_port=5560, evaluation_port=5570,
                           num_env_runners=3, endpoints=endpoints,
                           evaluation_endpoint=("cn9", 5570))
        self.assertEqual((engine["host"], engine["port"]), ("cn9", 5570))
        self.assertEqual(ray_forward_env({"DINA_RUN_DIR": "/x", "HOME": "/h"}), {"DINA_RUN_DIR": "/x"})


class TestPlantHygiene(unittest.TestCase):
    def test_results_dir_env(self):
        from projects.exl_50u.dina_control.default_ray import results_root
        os.environ["DINA_RESULTS_DIR"] = "/tmp/dina_results_test"
        try:
            self.assertEqual(results_root(), Path("/tmp/dina_results_test"))
        finally:
            del os.environ["DINA_RESULTS_DIR"]
        self.assertEqual(results_root().name, "results")

    def test_leftover_listener_is_killed(self):
        from projects.exl_50u.dina_control.default_ray import free_ports, port_in_use
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        code = ("import socket,time;s=socket.socket();"
                "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);"
                f"s.bind(('0.0.0.0',{port}));s.listen();time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", code])
        try:
            deadline = time.time() + 10
            while not port_in_use(port) and time.time() < deadline:
                time.sleep(0.1)
            self.assertTrue(port_in_use(port))
            self.assertEqual(free_ports([port], timeout=6.0), [])
            proc.wait(timeout=5)
            self.assertFalse(port_in_use(port))
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_plant_root_copy_must_match_dina(self):
        from projects.exl_50u.dina_control.default_ray import (
            PLANT_ROOT_SOURCES, check_plant_root, plant_root_mismatches,
        )
        dina = dina_root()
        if not (dina / PLANT_ROOT_SOURCES[0]).is_file():
            self.skipTest("DINA 仓库不在本机")
        with tempfile.TemporaryDirectory() as tmp:
            for rel in PLANT_ROOT_SOURCES:
                dest = Path(tmp) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if (dina / rel).is_file():
                    dest.write_bytes((dina / rel).read_bytes())
            self.assertEqual(plant_root_mismatches(Path(tmp)), [])
            (Path(tmp) / PLANT_ROOT_SOURCES[0]).write_text("# stale copy\n")
            self.assertEqual(len(plant_root_mismatches(Path(tmp))), 1)
            os.environ["DINA_PLANT_ROOT"] = tmp
            try:
                with self.assertRaises(RuntimeError):
                    check_plant_root()
            finally:
                del os.environ["DINA_PLANT_ROOT"]

    def test_bundled_docker_context_matches_dina(self):
        from projects.exl_50u.dina_control.default_ray import plant_root_mismatches
        context = (Path(__file__).resolve().parents[4] / "projects" / "exl_50u" / "envs"
                   / "DINAmodel" / "docker" / "context")
        if not (dina_root() / "python" / "core" / "dina_core.py").is_file() or not context.is_dir():
            self.skipTest("DINA 仓库或 docker/context 不在本机")
        self.assertEqual(plant_root_mismatches(context), [])


class TestEvalWatcher(unittest.TestCase):
    def test_watcher_evaluates_new_checkpoints_and_tracks_best(self):
        from projects.exl_50u.dina_control.eval_watcher import Watcher
        calls = []

        def fake_suite(cfg, checkpoint, split="val", ports=None):
            calls.append((Path(checkpoint).name, split, tuple(ports or ())))
            err = 0.10 if checkpoint.endswith("10") else 0.05
            return [{"split": split, "target_mode": "table", "apply_noise": False,
                     "survive_full": 1, "survive_ramp": 1.0, "ip_800_900": 480.0,
                     "mae_ip_rel_ramp": err, "mae_ip_rel_flat": err}]

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("checkpoint_000010", "checkpoint_000020"):
                (run / "trial" / name / "policies" / "default_policy").mkdir(parents=True)
                time.sleep(0.01)
            watcher = Watcher(None, run, [("cn9", 5560)], grid_every=2, run_suite=fake_suite)
            watcher.run(once=True, latest_only=False)
            best = json.loads((run / "eval_node" / "best.json").read_text())
            self.assertTrue(best["checkpoint"].endswith("checkpoint_000020"))
            self.assertIn(("checkpoint_000020", "grid", (("cn9", 5560),)), calls)
            self.assertTrue((run / "eval_node" / "val_history.csv").is_file())
            self.assertEqual(watcher.pending(), [])

    def test_iteration_comes_from_algorithm_state_not_directory_index(self):
        import pickle

        from projects.exl_50u.dina_control.eval_watcher import _env_steps, _iteration_of
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint_000020"
            ckpt.mkdir()
            self.assertEqual(_iteration_of(ckpt), 20)
            with (ckpt / "algorithm_state.pkl").open("wb") as handle:
                pickle.dump({"training_iteration": 210,
                             "counters": {"num_env_steps_sampled": 201600}}, handle)
            self.assertEqual(_iteration_of(ckpt), 210)
            self.assertEqual(_env_steps(ckpt), 201600.0)


class TestEvalSweep(unittest.TestCase):
    def test_sweep_runs_every_episode_once_resumes_and_ranks(self):
        from unittest import mock

        from projects.exl_50u.dina_control import eval_sweep
        from projects.exl_50u.dina_control import evaluate_suite as ev
        calls = []

        def fake_episode(cfg, spec, seed, endpoint, action_fn, split, max_steps=None):
            calls.append((action_fn(None), split, spec.get("start_ms"), endpoint))
            err = 0.05 if action_fn(None).endswith("20") else 0.08
            return {"split": split, "target_mode": spec.get("target_mode"),
                    "apply_noise": bool(spec.get("apply_noise")), "survive_full": 1,
                    "survive_ramp": 1.0, "mae_ip_rel_ramp": err, "mae_ip_rel_flat": err,
                    "ip_800_900": 500.0}

        class Cfg:
            observation_dim = 73
            eval_shot = refs.EVAL_SHOT

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("checkpoint_000010", "checkpoint_000020"):
                (run / "trial" / name / "policies" / "default_policy").mkdir(parents=True)
                time.sleep(0.01)
            ckpts = eval_sweep.resolve_checkpoints(run, "all", include_latest=False)
            out = run / "sweep"
            with mock.patch.object(ev, "run_episode", fake_episode), \
                    mock.patch.object(ev, "_action_fn", lambda key, dim: (lambda _o: key)):
                eval_sweep.sweep(Cfg, ckpts, ["table14795_clean", "grid"],
                                 [("h", 1), ("h", 2), ("h", 3)], out, log=lambda _m: None)
                self.assertEqual(len(calls), 2 * (1 + 75))
                self.assertEqual({c[3] for c in calls}, {("h", 1), ("h", 2), ("h", 3)})
                summaries = eval_sweep.sweep(Cfg, ckpts, ["table14795_clean", "grid"],
                                             [("h", 1)], out, log=lambda _m: None)
            self.assertEqual(len(calls), 2 * 76)
            self.assertEqual([s["checkpoint"] for s in summaries],
                             ["checkpoint_000020", "checkpoint_000010"])
            self.assertEqual(summaries[0]["episodes"], 76)
            best = json.loads((out / "best.json").read_text())
            self.assertEqual(best["checkpoint"], "checkpoint_000020")
            self.assertEqual(eval_sweep._ranked(out)[0], "checkpoint_000020")
            self.assertTrue((out / "checkpoint_000020" / "grid.csv").is_file())


if __name__ == "__main__":
    unittest.main()
