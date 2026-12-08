"""Variant S: four-channel bias, and one extra critic mean for Rmin.

Every switch off stays on the N0 widths. The policy's 28 columns stay the
N0 columns: no integral, no derivative, no difference and no filter.
The critic block itself is unchanged. The extra column is m_Rmin.
"""
import os
import unittest

import numpy as np

from projects.exl_50u.dina_control.critic_obs import CRITIC_BLOCKS, CRITIC_DIM, compose_critic
from projects.exl_50u.dina_control.obs_v4 import compose_v4
from projects.exl_50u.dina_control.obs_v7 import (
    OBS_V7_TOTAL, active_v7_dims, bias_obs_block, compose_v7, kappa_tail,
)
from projects.exl_50u.dina_control.rewards import BiasTracker, bias_penalty, bias_profile


_SWITCHES = (
    "DINA_INTEGRAL", "DINA_DERIVATIVE_OBS", "DINA_BIAS_RMIN",
    "DINA_BIAS_PROFILE", "DINA_CHECKPOINT_FREQUENCY",
)


def _clear():
    for name in _SWITCHES:
        os.environ.pop(name, None)


def _policy(err, rate, prev, coils):
    """The 28 columns the policy reads, with the integral held at zero."""
    return compose_v7(err, rate, prev, coils, np.zeros(3))


class TestSwitchesOffMatchN0(unittest.TestCase):
    def tearDown(self):
        _clear()

    def test_widths_and_three_channel_penalty(self):
        _clear()
        self.assertEqual(bias_profile(), "n0")
        self.assertEqual(OBS_V7_TOTAL, 89)
        dims = active_v7_dims()
        self.assertEqual(dims["total"], 89)
        self.assertEqual(dims["body"], 88)
        self.assertEqual(dims["bias"], 3)
        self.assertEqual(bias_penalty([2.0, 2.0, 2.0], 1.0), 20.0)
        tracker = BiasTracker([25.0, 0.02, 0.05, 0.1])
        self.assertEqual(tracker.m.shape, (3,))


class TestPolicyHasNoIntegralOrDerivative(unittest.TestCase):
    def tearDown(self):
        _clear()

    def test_s_policy_matches_n0_and_holds_the_tail_at_zero(self):
        err = np.array([0.2, -0.1, 0.05, 0.03])
        rate = np.array([0.4, -0.2, 0.1, 0.0])
        prev = np.array([-0.2, 0.1, 0.0, 0.05, -0.4, -0.3])
        coils = np.linspace(-0.2, 0.2, 11)
        _clear()
        os.environ["DINA_INTEGRAL"] = "off"
        n0 = _policy(err, rate, prev, coils)
        os.environ["DINA_BIAS_PROFILE"] = "s"
        got = _policy(err, rate, prev, coils)
        self.assertTrue(np.array_equal(got, n0))
        self.assertTrue(np.array_equal(got[:25], compose_v4(err, rate, prev, coils)))
        self.assertTrue(np.array_equal(got[25:28], np.zeros(3)))
        # Columns 4–7 are the target-rate feedforward and 8–13 the previous voltage.
        self.assertFalse(np.allclose(got[4:8], 0.0))
        self.assertFalse(np.allclose(got[8:14], 0.0))
        dims = active_v7_dims()
        self.assertEqual(dims["bias"], 4)
        self.assertEqual(dims["body"], 89)
        self.assertEqual(dims["total"], 90)
        names = [name for name, _ in CRITIC_BLOCKS]
        self.assertNotIn("dina_phys", names)
        self.assertEqual(CRITIC_DIM, 51)
        critic = compose_critic(
            np.zeros(11), np.zeros(11), np.zeros(4), 700.0, 0, 500, 0.0,
            {"dina_overrides": {
                "te_scale": 1.25, "ne_scale": 0.75, "eccd_scale": 1.5, "q_threshold": 0.88,
            }},
            np.zeros(6), np.full(6, -1.0), np.ones(6))
        self.assertEqual(critic.shape, (51,))
        bias = bias_obs_block(np.array([0.1, -0.2, 0.3, -0.4]), width=4)
        self.assertEqual(bias.shape, (4,))
        gate = np.zeros(2, dtype=np.float32)
        target = np.ones(4, dtype=np.float32)
        body = np.concatenate([got, critic, bias, gate, target])
        self.assertEqual(body.shape, (89,))
        full = kappa_tail(body, 0.0)
        self.assertEqual(full.shape, (90,))
        self.assertEqual(float(full[-1]), 0.0)
        self.assertTrue(np.array_equal(full[:28], n0))
        self.assertTrue(np.array_equal(full[25:28], np.zeros(3)))
        # The critic input is the body. It has no DINA multiplier block.
        self.assertEqual(body.size, 89)
        self.assertTrue(np.array_equal(body[28:79], critic))


class TestFourChannelPenalty(unittest.TestCase):
    def tearDown(self):
        _clear()

    def test_recorded_bias_and_the_cap(self):
        means = [0.48, 0.0, 0.5, 0.6]
        _clear()
        old = bias_penalty([0.48, 0.5, 0.6], 1.0)
        self.assertAlmostEqual(old, 5.36, places=6)
        os.environ["DINA_BIAS_PROFILE"] = "s"
        new = bias_penalty(means, 1.0)
        self.assertAlmostEqual(new, 12.88, places=6)
        capped = bias_penalty([5.0, 5.0, 5.0, 5.0], 1.0)
        self.assertAlmostEqual(capped, 2.0 * (6.0 + 4.0 + 8.0 + 10.0), places=6)
        self.assertEqual(bias_penalty(means, 0.0), 0.0)
        tracker = BiasTracker([25.0, 0.02, 0.05, 0.1])
        self.assertEqual(tracker.m.shape, (4,))


class TestCheckpointRetention(unittest.TestCase):
    def tearDown(self):
        _clear()
        for name in (
            "DINA_BUDGET_STEPS", "DINA_TRAIN_BATCH", "DINA_E1_FROM_ITERATION",
            "DINA_NUM_ITERS", "DINA_PLANT_MODE", "DINA_NUM_PLANTS", "DINA_SEED",
        ):
            os.environ.pop(name, None)

    def test_frequency_ten_keeps_every_file(self):
        os.environ["DINA_CHECKPOINT_FREQUENCY"] = "10"
        os.environ["DINA_INTEGRAL"] = "off"
        os.environ["DINA_BIAS_PROFILE"] = "s"
        os.environ["DINA_BUDGET_STEPS"] = "1200000"
        os.environ["DINA_TRAIN_BATCH"] = "960"
        os.environ["DINA_E1_FROM_ITERATION"] = "980"
        os.environ["DINA_NUM_ITERS"] = "1250"
        from projects.exl_50u.dina_control.profiles import build_config

        cfg = build_config(
            "full", seed=0, run_tag="cep-s-test", num_plants=42, record=False,
            train_batch=960, num_iters=1250,
        )
        self.assertEqual(int(cfg.trainer.checkpoint.checkpoint_frequency), 10)
        self.assertIsNone(cfg.trainer.checkpoint.num_to_keep)
        self.assertTrue(bool(cfg.trainer.checkpoint.checkpoint_at_end))
        self.assertEqual(int(cfg.observation_dim), 90)
        self.assertEqual(str(cfg.simulator.bias_profile), "s")
        self.assertFalse(bool(cfg.simulator.get("critic_dina_phys", False)))
        blocks = list((cfg.simulator.critic_obs or {}).get("blocks") or [])
        self.assertNotIn("dina_phys", blocks)
        self.assertEqual(int(cfg.simulator.critic_obs["dims"]["bias_ema"]), 4)

    def test_reload_matches_the_action_and_records_the_size(self):
        import tempfile

        import gymnasium as gym
        import torch

        from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered

        ensure_registered()
        from projects.exl_50u.dina_control import asymmetric_critic as mod

        obs_space = gym.spaces.Box(-np.inf, np.inf, (90,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        config = {
            "fcnet_hiddens": [64, 64],
            "fcnet_activation": "tanh",
            "vf_share_layers": False,
            "free_log_std": True,
            "custom_model_config": {
                "policy_dim": 28,
                "vf_hiddens": [128, 128],
                "kappa_bypass": True,
                "zero_policy_input_cols": [25, 26, 27],
            },
        }
        model = mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "s")
        model.eval()
        self.assertEqual(model._critic[0]._model[0].in_features, 89)
        self.assertEqual(model._hidden_layers[0]._model[0].in_features, 28)
        obs = torch.zeros(1, 90)
        obs[0, 0] = 0.2
        obs[0, 4:8] = torch.tensor([0.1, -0.2, 0.05, 0.0])
        obs[0, 8:14] = torch.tensor([-0.2, 0.1, 0.0, 0.05, -0.4, -0.3])
        with torch.no_grad():
            action, _ = model({"obs": obs})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "policy.pt")
            torch.save(model.state_dict(), path)
            size = os.path.getsize(path)
            print(f"checkpoint-bytes {size}", flush=True)
            self.assertGreater(size, 10_000)
            self.assertLess(size, 1_048_576)
            restored = mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "s2")
            restored.load_state_dict(torch.load(path, weights_only=True))
            restored.eval()
            with torch.no_grad():
                again, _ = restored({"obs": obs})
        self.assertTrue(torch.equal(action, again))
