#!/usr/bin/env python3
import sys
import types
import unittest


class _ConfigDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        if key.startswith("_"):
            object.__setattr__(self, key, value)
        else:
            self[key] = value

    def to_dict(self):
        out = {}
        for key, value in self.items():
            out[key] = value.to_dict() if isinstance(value, _ConfigDict) else value
        return out


def _install_ml_collections():
    if "ml_collections" in sys.modules:
        return
    mod = types.ModuleType("ml_collections")
    mod.ConfigDict = _ConfigDict
    sys.modules["ml_collections"] = mod


class TestDinaRayConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_ml_collections()
        from projects.exl_50u.dina_control.default_ray import (  # noqa: WPS433
            ACTION_MAX, ACTION_MIN, get_config,
        )
        from projects.exl_50u.dina_control.references import (
            EVAL_SHOT, TEST_SHOT, TRAIN_SHOTS,
        )
        cls._get_config = staticmethod(get_config)
        cls.ACTION_MIN = ACTION_MIN
        cls.ACTION_MAX = ACTION_MAX
        cls.TRAIN_SHOTS = TRAIN_SHOTS
        cls.EVAL_SHOT = EVAL_SHOT
        cls.TEST_SHOT = TEST_SHOT

    def test_windows_and_limits(self):
        cfg = self._get_config(start_docker=False)
        self.assertEqual(list(cfg.train_shots), list(self.TRAIN_SHOTS))
        self.assertEqual(cfg.eval_shot, self.EVAL_SHOT)
        # v7: 28 policy values, 51 critic values, 3 bias means, 2 gate values,
        # 4 targets, then one trailing z_κ.
        from projects.exl_50u.dina_control.obs_v7 import OBS_V7_DIM, OBS_V7_TOTAL
        self.assertEqual(cfg.simulator.obs_version, "v7")
        self.assertEqual(OBS_V7_DIM, 28)
        self.assertEqual(OBS_V7_TOTAL, 89)
        self.assertEqual(cfg.observation_dim, OBS_V7_TOTAL)
        self.assertEqual(cfg.trainer.training.model.custom_model_config["policy_dim"], 28)
        self.assertEqual(
            cfg.trainer.training.model.custom_model_config["zero_policy_input_cols"],
            [25, 26, 27])
        self.assertEqual(cfg.simulator.integral["channels"], ["ip", "rmin", "rmax"])
        self.assertIsNone(cfg.simulator.integral["leak"])
        self.assertEqual(cfg.simulator.integral["tau_ms"], 100.0)
        self.assertEqual(cfg.simulator.integral["clip"], 5.0)
        self.assertIn("bias_ema", cfg.simulator.critic_obs["blocks"])
        self.assertIn("bias_gate", cfg.simulator.critic_obs["blocks"])
        self.assertEqual(cfg.simulator.critic_obs["dims"]["bias_gate"], 2)
        self.assertEqual(cfg.trainer.training.model.custom_model, "dina_asymmetric_critic")
        self.assertEqual(list(cfg.trainer.training.model.fcnet_hiddens), [64, 64])
        self.assertFalse(cfg.trainer.training.model.vf_share_layers)
        self.assertIn("critic_obs", cfg.simulator.to_dict())
        self.assertEqual(cfg.action_dim, 6)
        self.assertEqual(cfg.predictor.action_dim, 11)
        self.assertEqual(cfg.simulator.max_steps, 200)
        self.assertEqual(cfg.simulator.full_max_steps, 540)
        self.assertEqual(cfg.simulator.cutoff_ms, 1200.0)
        self.assertEqual(cfg.simulator.curriculum_mode, "linear_steps")
        self.assertEqual(cfg.simulator.target_mode, "two_phase")
        self.assertEqual(cfg.simulator.target_rand["ip_rate_max_kA_per_ms"], 1.5)
        self.assertTrue(cfg.simulator.action_bias["enabled"])
        self.assertEqual(cfg.simulator.eval_mode, "offline")
        env_config = cfg.trainer.evaluation.evaluation_config["env_config"]
        self.assertEqual(env_config["max_steps"], 500)
        self.assertEqual(env_config["start_ms_override"], 700)
        self.assertEqual(env_config["observation_dim"], OBS_V7_TOTAL)
        self.assertTrue(cfg.simulator.apply_obs_noise)
        self.assertEqual(cfg.trainer.evaluation.evaluation_config["env_config"]["shot"],
                         self.EVAL_SHOT)
        self.assertFalse(
            cfg.trainer.evaluation.evaluation_config["env_config"]["apply_obs_noise"])
        self.assertTrue(
            cfg.trainer.evaluation.evaluation_config["env_config"]["apply_obs_delay"])
        self.assertEqual(len(self.ACTION_MIN), 6)
        self.assertEqual(self.ACTION_MIN[0], -1499)
        self.assertEqual(self.ACTION_MAX[0], 100)
        self.assertEqual(self.ACTION_MIN[1], -230)
        self.assertEqual(self.ACTION_MAX[4], 348)
        self.assertEqual(self.TEST_SHOT, 20561)
        self.assertEqual(cfg.simulator.target_rand["mode_probs"]["two_phase"], 0.50)
        self.assertEqual(cfg.simulator.target_rand["mode_probs"]["table"], 0.50)
        self.assertEqual(cfg.simulator.target_rand["mode_probs"]["own_experiment"], 0.0)

    def test_action_noise_and_eval_are_not_the_old_run(self):
        cfg = self._get_config(start_docker=False)
        self.assertEqual(cfg.trainer.training.entropy_coeff, 0.0)
        self.assertTrue(cfg.trainer.training.model.free_log_std)
        self.assertEqual(cfg.trainer.training.vf_clip_param, 1.0e4)
        self.assertEqual(cfg.trainer.training.grad_clip, 10.0)
        self.assertEqual(cfg.trainer.training.vf_loss_coeff, 0.10)
        self.assertEqual(cfg.trainer.training.gamma, 0.995)
        self.assertEqual(cfg.trainer.training.lambda_, 0.97)
        self.assertEqual(cfg.trainer.training.lr, 3e-4)
        self.assertNotIn("lr_schedule", cfg.trainer.training.to_dict())
        from projects.exl_50u.dina_control.default_ray import lr_for_step
        self.assertAlmostEqual(lr_for_step(310_000, None), 3e-4)
        self.assertAlmostEqual(lr_for_step(310_000, 250_000), 2e-4)
        self.assertAlmostEqual(lr_for_step(370_000, 250_000), 1e-4)
        self.assertAlmostEqual(lr_for_step(600_000, 250_000), 3e-5)
        self.assertAlmostEqual(lr_for_step(600_000, 500_000), 3e-5)
        self.assertTrue(cfg.trainer.framework.torch_skip_nan_gradients)
        self.assertEqual(cfg.simulator.reward_scale, 0.005)
        self.assertEqual(list(cfg.simulator.terminal_schedule), [-600.0, -3000.0])
        self.assertEqual(cfg.simulator.terminal_penalty, -3000.0)
        self.assertEqual(cfg.trainer.checkpoint.checkpoint_frequency, 10)
        self.assertEqual(cfg.trainer.run.extra_stop["dina_stop"], 1)
        self.assertTrue(cfg.simulator.init_policy_mean)
        self.assertAlmostEqual(cfg.simulator.zero_volt_action[0], 0.8749218261413383, places=4)
        self.assertEqual(cfg.simulator.zero_volt_action[1], 0.0)
        self.assertEqual(
            cfg.trainer.evaluation.evaluation_config["env_config"]["reward_scale"],
            0.005)
        self.assertIsNone(cfg.trainer.evaluation.evaluation_interval)
        self.assertEqual(cfg.trainer.evaluation.evaluation_num_env_runners, 0)
        self.assertFalse(
            cfg.trainer.evaluation.evaluation_config["env_config"]["apply_obs_noise"])
        self.assertNotIn("initial_checkpoint", cfg.trainer.run)
        from projects.exl_50u.dina_control.train_callback import (  # noqa: WPS433
            DinaTrainCallback, EVAL_INTERVAL,
        )
        self.assertIs(cfg.trainer.callbacks.callbacks_class, DinaTrainCallback)
        self.assertEqual(EVAL_INTERVAL, 10)

    def test_native_batch_stays_fixed_and_lr_follows_env(self):
        import os
        from projects.exl_50u.dina_control.default_ray import (
            resolved_plant_count, resolved_train_batch_size,
        )
        self.assertEqual(resolved_train_batch_size("native", 46, 1, 200), 6000)
        self.assertEqual(resolved_train_batch_size("external", 200, 1, 30), 6000)
        self.assertEqual(resolved_train_batch_size("off", 1, 1, 200), 200)
        os.environ["DINA_LR"] = "0.0002"
        os.environ["DINA_NUM_PLANTS"] = "48"
        try:
            cfg = self._get_config(start_docker=False)
            self.assertAlmostEqual(cfg.trainer.training.lr, 2e-4)
            self.assertEqual(resolved_plant_count(), 48)
        finally:
            del os.environ["DINA_LR"]
            del os.environ["DINA_NUM_PLANTS"]

    def test_plant_endpoints_switch_to_multinode_layout(self):
        import os
        os.environ["DINA_PLANT_ENDPOINTS"] = "nodeA:5560-5561,nodeB:5560-5561"
        os.environ["DINA_EVAL_ENDPOINTS"] = "nodeE:5570"
        try:
            cfg = self._get_config(start_docker=False)
        finally:
            del os.environ["DINA_PLANT_ENDPOINTS"]
            del os.environ["DINA_EVAL_ENDPOINTS"]
        sock = cfg.simulator.socket_config
        self.assertEqual(len(sock.endpoints), 4)
        self.assertEqual(list(sock.endpoints[2]), ["nodeB", 5560])
        self.assertEqual(cfg.predictor.host, "nodeA")
        self.assertEqual(int(cfg.predictor.port), 5560)
        self.assertEqual(list(sock.evaluation_endpoint), ["nodeE", 5570])
        self.assertEqual(cfg.trainer.env_runners.num_env_runners, 4)
        self.assertEqual(cfg.trainer.training.train_batch_size, 6000)
        self.assertEqual(cfg.trainer.env_runners.rollout_fragment_length, 1500)

    def test_fragment_follows_runner_count(self):
        from projects.exl_50u.dina_control.multinode import fragment_for
        self.assertEqual(fragment_for(6000, 30), 200)
        self.assertEqual(fragment_for(6000, 200), 30)
        self.assertEqual(fragment_for(12000, 400), 30)
