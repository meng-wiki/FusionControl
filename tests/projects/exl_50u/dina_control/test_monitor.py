#!/usr/bin/env python3
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.monitor import (
    action_std_from_entropy, format_monitor_line, render, verdict,
)
from projects.exl_50u.dina_control.train_callback import (
    LOG_STD_INIT, LOG_STD_MAX, LOG_STD_MIN, absorb_rel_err, apply_kl_coeff_floor_,
    apply_learning_rate_, apply_log_std_, apply_mean_bias_, apply_policy_hparams_,
    commit_rel_err, decide_dina_stop, policy_hparams_from_config, segment_iteration,
    warm_start_log_std,
)


class TestActionStd(unittest.TestCase):
    def test_unit_std_entropy_maps_back_to_one(self):
        entropy = 0.5 * 6 * math.log(2.0 * math.pi * math.e)
        self.assertAlmostEqual(action_std_from_entropy(entropy), 1.0, places=6)

    def test_init_fills_wide_std_then_clamp_holds_the_cap(self):
        import torch
        param = torch.nn.Parameter(torch.zeros(6))
        apply_log_std_(param, fill_if_wide=True)
        self.assertTrue(torch.allclose(param, torch.full_like(param, LOG_STD_INIT)))
        with torch.no_grad():
            param.fill_(0.0)
        apply_log_std_(param, fill_if_wide=False)
        self.assertTrue(torch.allclose(param, torch.full_like(param, LOG_STD_MAX)))

    def test_std_floor_and_warm_start_reset(self):
        import torch
        low = torch.nn.Parameter(torch.full((6,), -10.0))
        apply_log_std_(low, fill_if_wide=False)
        self.assertTrue(torch.allclose(low, torch.full_like(low, LOG_STD_MIN)))
        reset = torch.nn.Parameter(torch.full((6,), -4.0))
        apply_log_std_(reset, fill_if_wide=False, reset_to=math.log(0.15))
        self.assertAlmostEqual(float(reset.detach()[0]), math.log(0.15), places=5)

    def test_monitor_line_marks_empty_eval(self):
        line = format_monitor_line(3, 1000.0, 20.0, 8.5, 0.1, 15.0, float("nan"))
        self.assertIn("iter=3", line)
        self.assertIn("eval_return=empty", line)
        self.assertIn("per_step=50.0000", line)

    def test_scaled_return_is_shown_as_percent(self):
        line = format_monitor_line(3, 10.0, 20.0, 8.5, 0.1, 15.0, 4.11)
        self.assertIn("return_mean=1000.0000", line)
        self.assertIn("per_step=50.0000", line)
        self.assertIn("eval_return=411.0000", line)


class TestVerdict(unittest.TestCase):
    def test_wide_std_is_worsening_even_if_return_is_flat(self):
        x = np.arange(12)
        text = verdict(x, np.full(12, 9000.0), np.full(12, 180.0),
                       np.full(12, 0.1), np.full(12, 1.2))
        self.assertTrue(text.startswith("变差"))
        self.assertIn("动作标准差超过 0.5", text)

    def test_single_dip_does_not_stop(self):
        returns = np.full(12, 10000.0)
        returns[6] = 9700.0
        text = verdict(np.arange(12), returns, np.full(12, 190.0),
                       np.full(12, 0.05), np.full(12, 0.2))
        self.assertNotIn("回报斜率转负", text)

    def test_low_per_step_after_iter_20_is_worsening(self):
        text = verdict(
            np.arange(16, 36), np.full(20, 500.0), np.full(20, 40.0),
            np.full(20, 0.8), np.full(20, 0.2), np.full(20, 12.0))
        self.assertIn("每步得分贴着下限", text)

    def test_low_per_step_before_iter_20_does_not_stop(self):
        text = verdict(
            np.arange(1, 11), np.full(10, 500.0), np.full(10, 40.0),
            np.full(10, 0.8), np.full(10, 0.2), np.full(10, 12.0))
        self.assertNotIn("每步得分贴着下限", text)

    def test_rising_low_score_is_not_stuck(self):
        scores = np.linspace(5.0, 18.0, 20)
        text = verdict(
            np.arange(16, 36), np.full(20, 800.0), np.full(20, 180.0),
            np.full(20, 0.05), np.full(20, 0.2), scores)
        self.assertNotIn("每步得分贴着下限", text)

    def test_three_eval_disruptions_are_worsening(self):
        steps = np.full(30, np.nan)
        steps[9] = 80
        steps[19] = 90
        steps[29] = 100
        text = verdict(
            np.arange(1, 31), np.full(30, 5000.0), np.full(30, 180.0),
            np.full(30, 0.05), np.full(30, 0.2), np.full(30, 40.0), steps)
        self.assertIn("连续 3 次验证破裂", text)
        steps[29] = 200
        text = verdict(
            np.arange(1, 31), np.full(30, 5000.0), np.full(30, 180.0),
            np.full(30, 0.05), np.full(30, 0.2), np.full(30, 40.0), steps)
        self.assertNotIn("连续 3 次验证破裂", text)

    def test_render_writes_html_and_skips_nan_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            progress = run / "progress.csv"
            progress.write_text(
                "training_iteration,env_runners/episode_return_mean,"
                "env_runners/episode_return_max,env_runners/episode_return_min,"
                "env_runners/episode_len_mean,env_runners/hist_stats/episode_lengths,"
                "info/learner/default_policy/learner_stats/entropy,"
                "info/learner/default_policy/learner_stats/kl,"
                "info/learner/default_policy/learner_stats/vf_explained_var,"
                "num_env_steps_sampled_throughput_per_sec,"
                "evaluation/env_runners/episode_return_mean\n"
                "1,1000,1100,900,20,\"[20, 10]\",8.5,0.01,0.0,15,\n"
                "2,1200,1300,1000,22,\"[200, 200]\",8.4,0.01,0.1,14,8000\n",
                encoding="utf-8",
            )
            text = render(run)
            html = (run / "figures" / "monitor.html").read_text(encoding="utf-8")
            png = run / "figures" / "monitor.png"
            self.assertIn("refresh", html)
            self.assertGreater(png.stat().st_size, 1000)
            self.assertTrue(text)
            self.assertNotIn(">0<", html)


class TestEvalPort(unittest.TestCase):
    def test_evaluation_name_does_not_need_training_worker_index(self):
        from fusion_control.trainer.trainer_rl_ray import assign_engine_port

        engine = {"name": "plant", "port": 1}
        env_config = {"is_evaluation": True, "port_override": 5591}
        assign_engine_port(
            engine, env_config, socket_enabled=True, port_key="port",
            base_port=5560, evaluation_port=5591, num_env_runners=30,
        )
        self.assertEqual(engine["port"], 5591)
        self.assertEqual(engine["name"], "plant_Worker_0")

    def test_training_worker_uses_its_index(self):
        from fusion_control.trainer.trainer_rl_ray import assign_engine_port

        class EnvConfig(dict):
            worker_index = 3

        engine = {"port": 1}
        assign_engine_port(
            engine, EnvConfig(), socket_enabled=True, port_key="port",
            base_port=5560, evaluation_port=5591, num_env_runners=30,
        )
        self.assertEqual(engine["port"], 5562)


class TestZeroVoltAndRewardScale(unittest.TestCase):
    def test_bias_maps_to_zero_volts(self):
        import torch
        from projects.exl_50u.dina_control.default_ray import (
            ACTION_MAX, ACTION_MIN, zero_volt_action,
        )
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        target = zero_volt_action()
        bias = torch.nn.Parameter(torch.zeros(6))
        apply_mean_bias_(bias, target)
        simulator = DinaSimulator(name="bias", config={
            "engine": None,
            "apply_obs_noise": False,
            "action_operators": [{
                "name": "rescale",
                "params": {
                    "min_value": list(ACTION_MIN),
                    "max_value": list(ACTION_MAX),
                    "forward_mode": False,
                },
            }],
        })
        volts = simulator._process_action(bias.detach().numpy())
        self.assertEqual(volts.shape, (11,))
        self.assertTrue(np.allclose(volts, 0.0, atol=1e-6))

    def test_reward_scale_multiplies_step_score(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        class Engine:
            def reset(self, shot=None):
                return {"Ip": 400000.0, "Rmin": 0.27, "Rmax": 1.16,
                        "kappa": 1.5, "time_ms": 700.0}

            def step(self, action):
                return {"Ip": 400000.0, "Rmin": 0.27, "Rmax": 1.16,
                        "kappa": 1.5, "time_ms": 701.0}

        def one(scale):
            sim = DinaSimulator(name="scale", config={
                "engine": Engine(),
                "apply_obs_noise": False,
                "reward_scale": scale,
                "fixed_shot": 14795,
                "train_shots": [14795],
            })
            sim.reset()
            _obs, reward, _term, _trunc, info = sim.step(np.zeros(6, dtype=np.float32))
            self.assertFalse(info.get("failure"))
            return reward

        full = one(1.0)
        scaled = one(0.01)
        self.assertAlmostEqual(scaled, full * 0.01, places=6)
        self.assertGreater(full, 0.0)

    def test_terminal_penalty_and_rel_err(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        class Engine:
            def reset(self, shot=None):
                return {"Ip": 400000.0, "Rmin": 0.27, "Rmax": 1.16,
                        "kappa": 1.5, "time_ms": 700.0}

            def step(self, action):
                return {"failure": True}

        sim = DinaSimulator(name="fail", config={
            "engine": Engine(),
            "apply_obs_noise": False,
            "reward_scale": 0.01,
            "terminal_penalty": -1000.0,
            "fixed_shot": 14795,
            "train_shots": [14795],
        })
        sim.reset()
        _obs, reward, terminated, _trunc, info = sim.step(np.zeros(6, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertTrue(info.get("failure"))
        self.assertAlmostEqual(reward, -10.0, places=6)

        class Live:
            def reset(self, shot=None):
                return {"Ip": 350000.0, "Rmin": 0.27, "Rmax": 1.16,
                        "kappa": 1.5, "time_ms": 700.0}

            def step(self, action):
                return {"Ip": 350000.0, "Rmin": 0.27, "Rmax": 1.16,
                        "kappa": 1.5, "time_ms": 701.0}

        live = DinaSimulator(name="live", config={
            "engine": Live(),
            "apply_obs_noise": False,
            "fixed_shot": 14795,
            "train_shots": [14795],
        })
        live.reset()
        _obs, _reward, _term, _trunc, info = live.step(np.zeros(6, dtype=np.float32))
        self.assertEqual(len(info["rel_err"]), 4)
        self.assertGreater(abs(info["rel_err"][0]), 0.05)


class TestStopAndStdPolicy(unittest.TestCase):
    def test_stop_file_early_streak_and_eval_plateau(self):
        self.assertEqual(
            decide_dina_stop(10, [], [], True), "STOP 文件")
        early = [(i, 0.4) for i in range(21, 31)]
        self.assertEqual(decide_dina_stop(30, [], early, False), "")
        early = [(i, 0.4) for i in range(22, 32)]
        self.assertIn("早期破裂", decide_dina_stop(31, [], early, False))
        scores = [10.0, 10.0, 10.0, 10.0, 10.05]
        self.assertEqual(decide_dina_stop(39, scores, [], False, 40), "")
        self.assertIn("验证", decide_dina_stop(40, scores, [], False, 40))
        improving = [10.0, 12.0, 12.0, 12.0, 12.0]
        self.assertEqual(decide_dina_stop(50, improving, [], False, 40), "")

    def test_segment_iteration_replaces_restored_counter(self):
        result = {"training_iteration": 141, "iterations_since_restore": 1}
        self.assertEqual(segment_iteration(result), 1)
        self.assertEqual(result["training_iteration"], 1)

    def test_episode_mean_absolute_error(self):
        class Episode:
            def __init__(self):
                self.user_data = {}
                self.custom_metrics = {}
                self.info = {"rel_err": [0.1, -0.2, 0.3, -0.4]}

            def last_info_for(self):
                return self.info

        episode = Episode()
        absorb_rel_err(episode)
        episode.info = {"rel_err": [0.3, -0.2, 0.1, -0.4]}
        absorb_rel_err(episode)
        commit_rel_err(episode)
        self.assertAlmostEqual(episode.custom_metrics["err_ip"], 0.2)
        self.assertAlmostEqual(episode.custom_metrics["err_rmin"], 0.2)

    def test_kl_floor_and_lr_override(self):
        import torch

        class Policy:
            kl_coeff = 1e-4
            cur_lr = 3e-4

        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([param], lr=3e-4)
        policy = Policy()
        policy._optimizers = [opt]
        self.assertEqual(apply_kl_coeff_floor_(policy), 0.01)
        self.assertEqual(policy.kl_coeff, 0.01)
        apply_learning_rate_(policy, 2e-4)
        self.assertEqual(opt.param_groups[0]["lr"], 2e-4)
        self.assertEqual(policy.cur_lr, 2e-4)

    def test_restored_policy_clip_is_replaced(self):
        class Policy:
            def __init__(self):
                self.config = {"grad_clip": 0.5, "vf_loss_coeff": 0.5}

        class Algo:
            config = {"grad_clip": 10.0, "vf_loss_coeff": 0.25}

            def get_policy(self):
                return self.policy

        policy = Policy()
        found = policy_hparams_from_config(Algo.config)
        self.assertEqual(found["grad_clip"], 10.0)
        self.assertTrue(apply_policy_hparams_(policy, **found))
        self.assertEqual(policy.config["grad_clip"], 10.0)
        self.assertEqual(policy.config["vf_loss_coeff"], 0.25)
        self.assertFalse(apply_policy_hparams_(policy, **found))

    def test_warm_start_std_env(self):
        import os
        previous = os.environ.pop("DINA_RESET_STD", None)
        try:
            self.assertAlmostEqual(warm_start_log_std(), math.log(0.15), places=6)
            os.environ["DINA_RESET_STD"] = "off"
            self.assertIsNone(warm_start_log_std())
            os.environ["DINA_RESET_STD"] = "0.2"
            self.assertAlmostEqual(warm_start_log_std(), math.log(0.2), places=6)
        finally:
            if previous is None:
                os.environ.pop("DINA_RESET_STD", None)
            else:
                os.environ["DINA_RESET_STD"] = previous


class TestVoltOffset(unittest.TestCase):
    def test_offset_moves_cs_and_clips(self):
        from projects.exl_50u.dina_control.default_ray import (
            ACTION_MAX, ACTION_MIN, zero_volt_action,
        )
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
        from projects.exl_50u.dina_control.eval_episode import (
            apply_volt_offset, parse_volt_offset,
        )

        base = np.asarray(zero_volt_action(), dtype=np.float32)
        same = apply_volt_offset(base, np.zeros(6))
        self.assertTrue(np.allclose(same, base, atol=1e-5))
        shifted = apply_volt_offset(base, parse_volt_offset("CS=-150"))
        lo = np.asarray(ACTION_MIN, dtype=float)
        hi = np.asarray(ACTION_MAX, dtype=float)
        decoded = (np.asarray(shifted, dtype=float) + 1.0) * 0.5 * (hi - lo) + lo
        self.assertAlmostEqual(float(decoded[0]), -150.0, places=4)
        self.assertTrue(np.allclose(decoded[1:], 0.0, atol=1e-4))
        # This list is a self-contained rescale fixture. It is not ACTION_MAX.
        fixture_lo = np.array([-1499.0, -230.0, -172.0, -172.0, -348.0, -348.0])
        fixture_hi = np.array([100.0, 230.0, 172.0, 172.0, 348.0, 348.0])
        wanted = np.zeros(6)
        wanted[0] = -150.0
        fixture_action = (wanted - fixture_lo) / (fixture_hi - fixture_lo) * 2.0 - 1.0
        simulator = DinaSimulator(name="offset", config={
            "engine": None,
            "apply_obs_noise": False,
            "action_operators": [{
                "name": "rescale",
                "params": {
                    "min_value": [-1499, -230, -172, -172, -348, -348],
                    "max_value": [100, 230, 172, 172, 348, 348],
                    "forward_mode": False,
                },
            }],
        })
        volts = simulator._process_action(fixture_action)
        self.assertAlmostEqual(volts[0], -150.0, places=4)
        self.assertTrue(np.allclose(volts[1:], 0.0, atol=1e-4))
        clipped = apply_volt_offset(np.ones(6), parse_volt_offset("CS=50"))
        self.assertAlmostEqual(float(clipped[0]), 1.0, places=5)
