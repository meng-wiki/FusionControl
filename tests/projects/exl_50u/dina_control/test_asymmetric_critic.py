#!/usr/bin/env python3
"""Policy actions ignore the critic-only block. The value head does not."""
import unittest

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered
from projects.exl_50u.dina_control.critic_obs import (
    CLIP, CRITIC_DIM, OBS_WITH_CRITIC_DIM, POLICY_DIM, compose_critic,
    critic_obs_spec, critic_offset,
)


def _model():
    ensure_registered()
    from projects.exl_50u.dina_control import asymmetric_critic as mod
    obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_WITH_CRITIC_DIM,), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
    config = {
        "fcnet_hiddens": [64, 64],
        "fcnet_activation": "tanh",
        "vf_share_layers": False,
        "free_log_std": True,
        "custom_model_config": {"policy_dim": POLICY_DIM, "vf_hiddens": [128, 128]},
    }
    return mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "test")


def _pin_policy(model) -> None:
    """Make action-mean[0] a function of obs[0] only, so the test does not depend on init."""
    with torch.no_grad():
        first = model._hidden_layers[0]._model[0]
        second = model._hidden_layers[1]._model[0]
        logits = model._logits._model[0]
        for layer in (first, second, logits):
            layer.weight.zero_()
            layer.bias.zero_()
        first.weight[0, 0] = 0.5
        second.weight[0, 0] = 1.0
        logits.weight[0, 0] = 1.0


def _pin_critic(model) -> None:
    with torch.no_grad():
        layers = [module._model[0] for module in model._critic]
        for layer in layers:
            layer.weight.zero_()
            layer.bias.zero_()
        layers[0].weight[0, POLICY_DIM] = 1.0
        layers[1].weight[0, 0] = 1.0
        layers[2].weight[0, 0] = 1.0


class TestPrivilegedBlockDoesNotChangeAction(unittest.TestCase):
    def test_action_bitwise_unchanged_when_critic_block_changes(self):
        model = _model()
        model.eval()
        _pin_policy(model)
        _pin_critic(model)
        obs = torch.zeros(4, OBS_WITH_CRITIC_DIM)
        privileged = obs.clone()
        privileged[:, POLICY_DIM:] = torch.linspace(-1.0, 1.0, CRITIC_DIM)
        policy = obs.clone()
        policy[:, 0] = 1.0
        def _forward(batch):
            action, _ = model({"obs": batch})
            return action, model.value_function().clone()

        with torch.no_grad():
            action, value = _forward(obs)
            action_priv, value_priv = _forward(privileged)
            action_pol, _ = _forward(policy)
        self.assertTrue(torch.equal(action, action_priv))
        self.assertFalse(torch.equal(value, value_priv))
        self.assertFalse(torch.equal(action, action_pol))
        self.assertEqual(model._hidden_layers[0]._model[0].in_features, POLICY_DIM)
        self.assertEqual(model._critic[0]._model[0].in_features, OBS_WITH_CRITIC_DIM)
        self.assertTrue(hasattr(model, "_append_free_log_std"))
        self.assertIsNotNone(model._logits._model[0].bias)

    def test_log_std_output_is_clamped(self):
        import math
        from projects.exl_50u.dina_control.asymmetric_critic import LOG_STD_FLOOR

        model = _model()
        with torch.no_grad():
            model._append_free_log_std.log_std.fill_(-5.0)
        action, _ = model({"obs": torch.zeros(2, OBS_WITH_CRITIC_DIM)})
        self.assertTrue(torch.all(action[:, 6:] >= LOG_STD_FLOOR - 1e-6))
        self.assertAlmostEqual(LOG_STD_FLOOR, math.log(0.08), places=12)

    def test_nonfinite_privileged_does_not_poison_the_next_policy_update(self):
        """The iter-53 crash: a NaN critic feature made V NaN, GAE/standardize
        turned the whole advantage batch into NaN, and the next minibatch's
        policy mean was NaN. Saturation parks that feature on the clip rail.
        """
        coils = np.full(11, np.nan)
        coils[0] = np.inf
        coils[1] = -np.inf
        block = compose_critic(
            coils, np.zeros(11), np.array([np.nan, 0.0, 0.0, 0.0]),
            700.0, 0, 500, 0.0, {}, np.zeros(6), np.zeros(6), np.ones(6),
            ipf_scale=np.ones(11), err_scale=np.ones(4))
        self.assertTrue(np.isfinite(block).all())
        self.assertLessEqual(float(np.max(np.abs(block))), CLIP)
        lo, hi = critic_offset("ipf_abs")
        self.assertEqual(float(block[lo]), CLIP)
        self.assertEqual(float(block[lo + 1]), -CLIP)
        err_lo, _ = critic_offset("true_err")
        self.assertEqual(float(block[err_lo]), 0.0)
        self.assertEqual(float(block[lo + 2]), 0.0)

        model = _model()
        _pin_policy(model)
        _pin_critic(model)
        obs = torch.zeros(32, OBS_WITH_CRITIC_DIM)
        obs[:, 0] = 0.4
        poisoned = obs.clone()
        poisoned[:, POLICY_DIM:] = float("nan")
        rail = obs.clone()
        rail[:, POLICY_DIM:] = CLIP
        action, _ = model({"obs": poisoned})
        value = model.value_function()
        with torch.no_grad():
            action_rail, _ = model({"obs": rail})
            value_rail = model.value_function()
            _, _ = model({"obs": obs})
            value_zero = model.value_function()
        self.assertTrue(torch.isfinite(action).all())
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(torch.equal(action.detach(), action_rail))
        self.assertTrue(torch.allclose(value.detach(), value_rail))
        self.assertFalse(torch.allclose(value.detach(), value_zero))
        advantage = -value.detach()
        mean = action[:, :6]
        log_std = action[:, 6:]
        dist = torch.distributions.Normal(mean, log_std.exp())
        logp = dist.log_prob(mean.detach()).sum(-1)
        ratio = torch.exp(logp - logp.detach())
        surrogate = torch.min(advantage * ratio, advantage * ratio.clamp(0.8, 1.2))
        loss = (-surrogate).mean() + 0.25 * (value ** 2).mean()
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())
        torch.optim.Adam(model.parameters(), lr=3e-4).step()
        with torch.no_grad():
            action_after, _ = model({"obs": obs})
        self.assertTrue(torch.isfinite(action_after).all())

    def test_fingerprint_includes_critic_obs(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import config_fingerprint

        cfg = get_config(start_docker=False)
        spec = critic_obs_spec()
        self.assertEqual(cfg.simulator.critic_obs["policy_dim"], 28)
        self.assertEqual(
            cfg.simulator.critic_obs["blocks"],
            list(spec["blocks"]) + ["bias_ema", "bias_gate", "target_abs"])
        first = config_fingerprint(cfg)
        changed = dict(cfg.simulator.critic_obs)
        changed["vf_hiddens"] = [32, 32]
        cfg.simulator.critic_obs = changed
        self.assertNotEqual(config_fingerprint(cfg), first)

    def test_v5_integral_columns_start_at_zero_on_the_policy_only(self):
        from projects.exl_50u.dina_control.obs_v5 import OBS_V5_TOTAL
        from projects.exl_50u.dina_control import asymmetric_critic as mod

        ensure_registered()
        obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_V5_TOTAL,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        config = {
            "fcnet_hiddens": [64, 64],
            "fcnet_activation": "tanh",
            "vf_share_layers": False,
            "free_log_std": True,
            "custom_model_config": {
                "policy_dim": 28,
                "vf_hiddens": [128, 128],
                "zero_policy_input_cols": [25, 26, 27],
            },
        }
        model = mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "v5")
        policy = model._hidden_layers[0]._model[0].weight
        critic = model._critic[0]._model[0].weight
        self.assertTrue(torch.all(policy[:, 25:28] == 0))
        self.assertGreater(float(policy[:, :25].detach().abs().sum()), 0.0)
        self.assertGreater(float(critic[:, 25:28].detach().abs().sum()), 0.0)
        self.assertTrue(torch.all(critic[:, 28:] == 0))


if __name__ == "__main__":
    unittest.main()
