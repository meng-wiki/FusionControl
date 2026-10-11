#!/usr/bin/env python3
"""Policy actions ignore the critic-only block. The value head does not."""
import unittest

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered
from projects.exl_50u.dina_control.critic_obs import (
    CRITIC_DIM, OBS_WITH_CRITIC_DIM, POLICY_DIM, critic_obs_spec,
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

    def test_fingerprint_includes_critic_obs(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import config_fingerprint

        cfg = get_config(start_docker=False)
        spec = critic_obs_spec()
        self.assertEqual(cfg.simulator.critic_obs["policy_dim"], spec["policy_dim"])
        self.assertEqual(cfg.simulator.critic_obs["blocks"], spec["blocks"])
        first = config_fingerprint(cfg)
        changed = dict(cfg.simulator.critic_obs)
        changed["vf_hiddens"] = [32, 32]
        cfg.simulator.critic_obs = changed
        self.assertNotEqual(config_fingerprint(cfg), first)


if __name__ == "__main__":
    unittest.main()
