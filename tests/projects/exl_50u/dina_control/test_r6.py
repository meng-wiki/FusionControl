#!/usr/bin/env python3
"""r6 decisions that r7 keeps, plus the r7 observation, reward and ranking."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.obs_v3 import (
    BLOCKS_V3, OBS_V3_DIM, current_limit_factor, pair_coil_obs,
)
from projects.exl_50u.dina_control.rewards import REWARD_WEIGHTS, SOFTPLUS, compute_tracking_reward
from projects.exl_50u.dina_control.train_callback import early_fraction_from_result

_sibling = Path(__file__).with_name("test_error_obs_retrain.py")
_spec = importlib.util.spec_from_file_location("test_error_obs_retrain_for_r6", _sibling)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ShiftPlant = _mod.ShiftPlant
_cfg = _mod._cfg


def _meas(values):
    return {"Ip": values[0], "Rmin": values[1], "Rmax": values[2], "kappa": values[3]}


class TestR6Observation(unittest.TestCase):
    def test_policy_block_order_is_24(self):
        self.assertEqual(OBS_V3_DIM, 24)
        self.assertEqual(BLOCKS_V3, ("e", "dref", "prev_action", "coil", "e_int"))

    def test_pair_keeps_sign_of_larger_absolute_current(self):
        coils = np.zeros(11)
        coils[0] = -25000.0
        coils[1] = 1000.0
        coils[2] = -9000.0
        coils[7] = 6000.0
        coils[8] = -15000.0
        got = pair_coil_obs(coils)
        np.testing.assert_allclose(got[0], -25000.0 / 30000.0)
        np.testing.assert_allclose(got[1], -9000.0 / 14000.0)
        np.testing.assert_allclose(got[4], -1.2)
        quiet = pair_coil_obs(np.zeros(11))
        np.testing.assert_allclose(quiet, 0.0)
        missing = pair_coil_obs(np.full(11, np.nan))
        np.testing.assert_allclose(missing, 0.0)
        factor, over = current_limit_factor(np.full(11, np.nan))
        self.assertEqual(factor, 1.0)
        self.assertFalse(over)

    def test_limit_factor_is_linear_between_90_and_100(self):
        under = np.zeros(11)
        under[0] = 0.9 * 30000.0
        factor, over = current_limit_factor(under)
        self.assertEqual(factor, 1.0)
        self.assertFalse(over)
        mid = np.zeros(11)
        mid[3] = 0.95 * 12000.0
        factor, over = current_limit_factor(mid)
        self.assertAlmostEqual(factor, 0.5)
        self.assertFalse(over)
        exact = np.zeros(11)
        exact[1] = -14000.0
        factor, over = current_limit_factor(exact)
        self.assertEqual(factor, 0.0)
        self.assertFalse(over)
        over_coils = np.zeros(11)
        over_coils[5] = 12000.0 + 1.0
        factor, over = current_limit_factor(over_coils)
        self.assertEqual(factor, 0.0)
        self.assertTrue(over)


class TestR6Overlimit(unittest.TestCase):
    def test_overlimit_ends_with_disruption_penalty_and_early_replay(self):
        plant = ShiftPlant(ipf_scale=50.0)
        sim = DinaSimulator("ol", _cfg(
            plant, shot=None, fixed_shot=None, is_evaluation=False,
            early_replay={"enabled": True, "prob": 1.0, "max_tries": 2, "max_size": 4},
            terminal_schedule=[-200.0, -1000.0], curriculum_level=0.0,
        ))
        sim.reset()
        self.assertIsNotNone(sim._episode_cond)
        _obs, reward, terminated, truncated, info = sim.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["current_overlimit"])
        self.assertFalse(info["failure"])
        self.assertAlmostEqual(reward, -200.0)
        self.assertEqual(len(sim._replay_buf), 1)
        frac = early_fraction_from_result({
            "env_runners": {"hist_stats": {"episode_lengths": [1, 200]}},
        })
        self.assertAlmostEqual(frac, 0.5)

    def test_eval_overlimit_keeps_the_full_penalty(self):
        plant = ShiftPlant(ipf_scale=50.0)
        sim = DinaSimulator("ol-eval", _cfg(
            plant, is_evaluation=True, terminal_schedule=[-200.0, -1000.0],
            curriculum_level=0.0,
        ))
        sim.reset()
        _obs, reward, terminated, _trunc, info = sim.step(np.zeros(6))
        self.assertTrue(terminated)
        self.assertTrue(info["current_overlimit"])
        self.assertAlmostEqual(reward, -1000.0)


class TestR6RewardTable(unittest.TestCase):
    def test_weights_and_asymmetric_kappa(self):
        self.assertEqual(REWARD_WEIGHTS, (1.5, 1.0, 1.0, 1.0))
        self.assertEqual(SOFTPLUS[3]["bad_high"], 0.05)
        self.assertEqual(SOFTPLUS[3]["bad_low"], 0.10)
        self.assertEqual(SOFTPLUS[2]["good"], 0.01)
        self.assertEqual(SOFTPLUS[2]["bad"], 0.05)
        self.assertEqual(SOFTPLUS[2]["wide_bad"], 0.12)
        self.assertTrue(SOFTPLUS[2]["absolute"])

    def test_kappa_high_side_is_stricter_and_rmax_is_metres(self):
        from projects.exl_50u.dina_control.rewards import channel_score
        perfect = [500.0, 0.31, 1.25, 1.9]
        self.assertAlmostEqual(compute_tracking_reward(_meas(perfect), perfect), 100.0)
        high = channel_score(0.05, SOFTPLUS[3])
        low = channel_score(-0.10, SOFTPLUS[3])
        self.assertAlmostEqual(high, 0.1, places=6)
        self.assertAlmostEqual(low, 0.1, places=6)
        # +5% is already at the high-side bad mark; -5% is only halfway to 10%.
        self.assertLess(channel_score(0.05, SOFTPLUS[3]), channel_score(-0.05, SOFTPLUS[3]))
        self.assertAlmostEqual(channel_score(0.01, SOFTPLUS[2]), 1.0, places=6)
        self.assertLess(channel_score(0.05, SOFTPLUS[2]), 0.5)
        self.assertGreater(channel_score(0.01, SOFTPLUS[2]), channel_score(0.12, SOFTPLUS[2]))


class TestR6Selection(unittest.TestCase):
    def test_one_episode_survival_gap_is_a_tie(self):
        from projects.exl_50u.dina_control.r6_select import rank_records

        low_surv = {"checkpoint": "a", "survived": 10, "mean_step_score": 80.0, "volt_du_rms": 0.2}
        high_surv = {"checkpoint": "b", "survived": 11, "mean_step_score": 70.0, "volt_du_rms": 0.1}
        far = {"checkpoint": "c", "survived": 8, "mean_step_score": 99.0, "volt_du_rms": 0.0}
        ranked = rank_records([high_surv, far, low_surv], k=1)
        self.assertEqual([row["checkpoint"] for row in ranked], ["a", "b", "c"])

    def test_survival_bands_are_transitive(self):
        from projects.exl_50u.dina_control.r6_select import rank_records

        records = [
            {"checkpoint": "a", "survived": 9, "mean_step_score": 50.0, "volt_du_rms": 0.2},
            {"checkpoint": "b", "survived": 8, "mean_step_score": 60.0, "volt_du_rms": 0.2},
            {"checkpoint": "c", "survived": 7, "mean_step_score": 70.0, "volt_du_rms": 0.2},
        ]
        semi = [row["checkpoint"] for row in rank_records(records, k=1)]
        final = [row["checkpoint"] for row in rank_records(records, k=3)]
        self.assertEqual(semi, ["b", "a", "c"])
        self.assertEqual(final, ["c", "b", "a"])


class TestR6TemporalRamp(unittest.TestCase):
    def test_coeff_is_zero_then_full_at_iteration_50(self):
        from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered
        from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM, POLICY_DIM
        import gymnasium as gym
        from projects.exl_50u.dina_control import asymmetric_critic as mod

        ensure_registered()
        obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_WITH_CRITIC_DIM,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        config = {
            "fcnet_hiddens": [64, 64], "fcnet_activation": "tanh",
            "vf_share_layers": False, "free_log_std": True,
            "custom_model_config": {
                "policy_dim": POLICY_DIM,
                "temporal": {"lambda": 0.5, "warmup_iters": 50},
            },
        }
        model = mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "r6")
        model.completed_iters = 0
        self.assertEqual(model.temporal_coeff_now(), 0.0)
        model.completed_iters = 49
        self.assertAlmostEqual(model.temporal_coeff_now(), 0.5)
        model.completed_iters = 80
        self.assertAlmostEqual(model.temporal_coeff_now(), 0.5)


class TestR6ShotFigures(unittest.TestCase):
    def test_error_figure_and_flat_stats(self):
        import tempfile

        from projects.exl_50u.dina_control.r6_shot_test import episode_stats, plot_channels, _ERROR_CHANNELS

        rows = []
        for time_ms, ip, kappa in ((700.0, 400.0, 1.50), (790.0, 450.0, 1.70),
                                   (900.0, 400.0, 1.68), (1100.0, 402.0, 1.72)):
            rows.append({
                "time_ms": time_ms, "Ip": ip, "Ip_ref": 400.0,
                "Rmin": 0.30, "Rmin_ref": 0.31, "Rmax": 1.20, "Rmax_ref": 1.25,
                "kappa": kappa, "kappa_ref": 1.70,
            })
        stats = episode_stats(rows)
        self.assertAlmostEqual(stats["kappa_max_ramp"], 1.70)
        self.assertAlmostEqual(stats["kappa_mean_800_1100"], 1.70)
        self.assertAlmostEqual(stats["ip_mean_flat_kA"], 401.0)
        with tempfile.TemporaryDirectory() as folder:
            path = plot_channels(Path(folder) / "error.png", rows, _ERROR_CHANNELS,
                                 "Shot 14079 error", error=True)
            self.assertGreater(path.stat().st_size, 1000)


class TestR7ConditionalIntegral(unittest.TestCase):
    def test_no_leak_clip_pause_and_reset(self):
        from projects.exl_50u.dina_control.obs_v3 import ErrorObservation, load_v3_scales

        scales = load_v3_scales()
        self.assertEqual(scales["int_mode"], "conditional")
        self.assertEqual(float(scales["tau_int_ms"]), 100.0)
        eo = ErrorObservation(scales)
        eo.reset([25.0, 0.0, 0.0, 0.0])
        for _ in range(100):
            eo.update([25.0, 0.0, 0.0, 0.0], volt_norm=np.zeros(6))
        # One scale for 100 ms, gain 0.01, no leak: the observation is 1.
        self.assertAlmostEqual(eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0], 1.0, places=6)
        held = float(eo._int[0])
        # |error| above 2 scales does not accumulate that channel.
        eo.update([25.0 * 2.0 + 1.0, 0.0, 0.0, 0.0], volt_norm=np.zeros(6))
        self.assertAlmostEqual(eo._int[0], held)
        # Any voltage at 98% of its box pauses every channel.
        eo.update([25.0, 0.02, 0.0, 0.0], volt_norm=np.array([0.98, 0, 0, 0, 0, 0]))
        self.assertAlmostEqual(eo._int[0], held)
        self.assertAlmostEqual(eo._int[1], 0.0)
        for _ in range(400):
            eo.update([25.0, 0, 0, 0], volt_norm=np.zeros(6))
        self.assertAlmostEqual(eo.blocks(np.zeros(4), np.zeros(6))["e_int"][0], 3.0)
        packed = eo.compose(np.zeros(4), np.zeros(6))
        self.assertEqual(packed.shape, (24,))
        self.assertAlmostEqual(float(packed[20]), 3.0)
        eo.reset([25.0, 0, 0, 0])
        np.testing.assert_array_equal(eo._int, np.zeros(4))


class TestR7TableVariant(unittest.TestCase):
    def test_kappa_changes_only_between_750_and_1180(self):
        from projects.exl_50u.dina_control.references import (
            KA500_ANCHORS_MS, KA500_VALUES, TableVariantParams, table_variant_target,
            table_variant_values,
        )

        values = table_variant_values(400.0, 1.6)
        for index, time_ms in enumerate(KA500_ANCHORS_MS):
            if 750.0 <= float(time_ms) <= 1180.0:
                self.assertAlmostEqual(values[index, 3], 1.6)
            else:
                self.assertAlmostEqual(values[index, 3], KA500_VALUES[index, 3])
            self.assertAlmostEqual(values[index, 0], KA500_VALUES[index, 0] * 0.8)
        params = TableVariantParams(ip_flat_kA=400.0, kappa_flat=1.6)
        self.assertAlmostEqual(table_variant_target(params, 700.0)[3], 1.5)
        self.assertAlmostEqual(table_variant_target(params, 1200.0)[3], 1.5)
        self.assertAlmostEqual(table_variant_target(params, 800.0)[3], 1.6)
        self.assertAlmostEqual(table_variant_target(params, 900.0)[3], 1.6)


class TestR7GatesAndStop(unittest.TestCase):
    def test_mid_disruption_blocks_promotion_and_force_remains(self):
        from projects.exl_50u.dina_control.curriculum import (
            CHECK_EVERY_STEPS, FORCE_AFTER_STEPS, GatedState, gated_next_level, level_spec,
        )

        state = GatedState()
        for _ in range(3):
            self.assertEqual(
                gated_next_level(state, CHECK_EVERY_STEPS, 0.05, 0.05, 0.05, mid_frac=0.20),
                0.0)
        self.assertEqual(state.passes, 0)
        self.assertEqual(level_spec(1.0)["horizon"], 540)
        forced = GatedState()
        level = 0.0
        while level < 0.5:
            level = gated_next_level(forced, FORCE_AFTER_STEPS, 0.5, 0.5, 0.5, mid_frac=0.9)
        self.assertEqual(forced.forced, 1)

    def test_stagnation_needs_all_three_and_replays(self):
        from projects.exl_50u.dina_control.stagnation import stagnation_reason

        rows = []
        for iteration in range(1, 501):
            rows.append({
                "iteration": iteration,
                "curriculum_level": 1.0 if iteration >= 80 else 0.0,
                "score": 40.0,
                "mid": 0.20,
                "quiz_survive": 2.0,
                "quiz_score": 50.0,
            })
        self.assertIn("没有进步", stagnation_reason(rows))
        moving = [dict(row) for row in rows]
        for row in moving:
            if int(row["iteration"]) >= 450:
                row["score"] = 42.0
        self.assertEqual(stagnation_reason(moving), "")
        early = [row for row in rows if int(row["iteration"]) <= 300]
        self.assertEqual(stagnation_reason(early), "")

    def test_region_choice_keeps_the_transitive_rank(self):
        import csv
        import tempfile

        from projects.exl_50u.dina_control.r6_select import choose_regions

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, survived in ((1, 1), (2, 4), (3, 2)):
                name = f"checkpoint_{index:06d}"
                ckpt = root / "checkpoints" / name
                (ckpt / "policies" / "default_policy").mkdir(parents=True)
                quiz = root / "eval_node" / name
                quiz.mkdir(parents=True)
                with (quiz / "val.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=[
                        "survive_full", "mean_step_score", "volt_du_rms", "current_overlimit"])
                    writer.writeheader()
                    for episode in range(4):
                        writer.writerow({
                            "survive_full": 1 if episode < survived else 0,
                            "mean_step_score": 50 + survived,
                            "volt_du_rms": 0.1,
                            "current_overlimit": 0,
                        })
            regions = choose_regions(root, n_regions=3)
        self.assertEqual([row["checkpoint"] for row in regions], [
            "checkpoint_000003", "checkpoint_000002", "checkpoint_000001"])
        self.assertEqual(regions[1]["rank"], 0)
        self.assertTrue(all(isinstance(row["rank"], int) for row in regions))


if __name__ == "__main__":
    unittest.main()
