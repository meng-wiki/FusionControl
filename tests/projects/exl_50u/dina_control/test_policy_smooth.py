#!/usr/bin/env python3
"""Local smoothness penalty on the policy mean of the asymmetric-critic model."""
import unittest

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import (
    SMOOTH_COEFF, SMOOTH_SIGMA, ensure_registered, smooth_config,
)
from projects.exl_50u.dina_control.critic_obs import OBS_WITH_CRITIC_DIM, POLICY_DIM


def _model(smooth=None):
    ensure_registered()
    from projects.exl_50u.dina_control import asymmetric_critic as mod
    obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_WITH_CRITIC_DIM,), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
    custom = {"policy_dim": POLICY_DIM, "vf_hiddens": [128, 128]}
    if smooth is not None:
        custom["smooth"] = smooth
    config = {
        "fcnet_hiddens": [64, 64], "fcnet_activation": "tanh",
        "vf_share_layers": False, "free_log_std": True, "custom_model_config": custom,
    }
    return mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "test")


def _batch(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return {"obs": torch.as_tensor(rng.normal(size=(n, OBS_WITH_CRITIC_DIM)), dtype=torch.float32)}


class TestPolicySmooth(unittest.TestCase):
    def test_off_without_config(self):
        model = _model()
        loss = [torch.tensor(1.5)]
        self.assertIs(model.custom_loss(loss, _batch()), loss)
        self.assertEqual(model.metrics(), {})

    def test_penalty_added_and_reported(self):
        model = _model(smooth_config())
        torch.manual_seed(0)
        out = model.custom_loss([torch.tensor(0.0)], _batch())
        penalty = model.metrics()["smooth_penalty"]
        self.assertGreater(penalty, 0.0)
        self.assertAlmostEqual(float(out[0]), SMOOTH_COEFF * penalty, places=5)

    def test_gradient_reaches_policy_mean_only(self):
        model = _model(smooth_config())
        with torch.no_grad():
            model._hidden_layers[0]._model[0].weight.mul_(20.0)
        out = model.custom_loss([torch.tensor(0.0)], _batch())
        out[0].backward()
        self.assertGreater(float(model._hidden_layers[0]._model[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model._logits._model[0].weight.grad.abs().sum()), 0.0)
        for param in model._critic.parameters():
            self.assertTrue(param.grad is None or float(param.grad.abs().sum()) == 0.0)
        log_std = model._append_free_log_std.log_std
        self.assertTrue(log_std.grad is None or float(log_std.grad.abs().sum()) == 0.0)

    def test_noise_only_on_policy_observation(self):
        model = _model(smooth_config())
        batch = _batch()
        torch.manual_seed(1)
        model.custom_loss([torch.tensor(0.0)], batch)
        first = model.metrics()["smooth_penalty"]
        changed = {"obs": batch["obs"].clone()}
        changed["obs"][:, POLICY_DIM:] = 123.0
        torch.manual_seed(1)
        model.custom_loss([torch.tensor(0.0)], changed)
        self.assertAlmostEqual(model.metrics()["smooth_penalty"], first, places=7)

    def test_penalty_tracks_policy_gain(self):
        model = _model(smooth_config())
        torch.manual_seed(2)
        model.custom_loss([torch.tensor(0.0)], _batch())
        low = model.metrics()["smooth_penalty"]
        with torch.no_grad():
            model._logits._model[0].weight.mul_(10.0)
        torch.manual_seed(2)
        model.custom_loss([torch.tensor(0.0)], _batch())
        self.assertAlmostEqual(model.metrics()["smooth_penalty"] / low, 100.0, places=3)


class TestSmoothConfig(unittest.TestCase):
    def test_config_and_fingerprint(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import config_fingerprint

        cfg = get_config(start_docker=False)
        smooth = dict(cfg.trainer.training.model.custom_model_config["smooth"])
        self.assertEqual(smooth, {"coeff": SMOOTH_COEFF, "sigma": SMOOTH_SIGMA})
        before = config_fingerprint(cfg)
        cfg.trainer.training.model.custom_model_config["smooth"] = {"coeff": 0.0, "sigma": SMOOTH_SIGMA}
        self.assertNotEqual(before, config_fingerprint(cfg))


if __name__ == "__main__":
    unittest.main()
