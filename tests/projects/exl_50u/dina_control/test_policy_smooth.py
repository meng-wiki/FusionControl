#!/usr/bin/env python3
"""Local smoothness penalty on the policy mean of the asymmetric-critic model."""
import unittest

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import (
    SMOOTH_COEFF, SMOOTH_SIGMA, TEMPORAL_COEFF, TEMPORAL_DEADBAND,
    ensure_registered, smooth_config,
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
    obs = torch.as_tensor(rng.normal(size=(n, OBS_WITH_CRITIC_DIM)), dtype=torch.float32)
    return {
        "obs": obs,
        "new_obs": obs.clone(),
        "terminateds": torch.zeros(n),
        "truncateds": torch.zeros(n),
    }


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
        changed = {key: value.clone() if torch.is_tensor(value) else value
                   for key, value in batch.items()}
        changed["obs"][:, POLICY_DIM:] = 123.0
        changed["new_obs"][:, POLICY_DIM:] = 123.0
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

    def test_temporal_coeff_zero_matches_spatial_only(self):
        legacy = _model({"coeff": SMOOTH_COEFF, "sigma": SMOOTH_SIGMA})
        explicit = _model({"coeff": SMOOTH_COEFF, "sigma": SMOOTH_SIGMA, "temporal_coeff": 0.0})
        explicit.load_state_dict(legacy.state_dict())
        batch = _batch(seed=7)
        batch["new_obs"] = batch["obs"] + 0.2
        base = torch.tensor(0.25)
        torch.manual_seed(5)
        without = legacy.custom_loss([base.clone()], batch)
        torch.manual_seed(5)
        with_zero = explicit.custom_loss([base.clone()], batch)
        self.assertAlmostEqual(float(without[0]), float(with_zero[0]), places=6)
        self.assertNotIn("smooth_temporal_penalty", legacy.metrics())
        self.assertNotIn("smooth_temporal_penalty", explicit.metrics())

    def test_temporal_term_masks_episode_boundaries(self):
        model = _model(smooth_config())
        model.smooth_coeff = 0.0
        with torch.no_grad():
            model._logits._model[0].weight.mul_(30.0)
        batch = _batch(n=4, seed=1)
        batch["new_obs"] = batch["obs"].clone()
        batch["new_obs"][2:] = batch["new_obs"][2:] + 1.0
        batch["terminateds"] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        batch["truncateds"] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        masked = model.custom_loss([torch.tensor(0.0)], batch)
        self.assertAlmostEqual(model.metrics()["smooth_temporal_penalty"], 0.0, places=6)
        self.assertAlmostEqual(float(masked[0]), 0.0, places=6)
        batch["terminateds"] = torch.zeros(4)
        batch["truncateds"] = torch.zeros(4)
        counted = model.custom_loss([torch.tensor(0.0)], batch)
        self.assertGreater(model.metrics()["smooth_temporal_penalty"], 0.0)
        self.assertAlmostEqual(
            float(counted[0]), TEMPORAL_COEFF * model.metrics()["smooth_temporal_penalty"], places=5)

    def test_deadband_is_zero_inside_and_square_outside(self):
        model = _model(smooth_config())
        model.smooth_coeff = 0.0
        batch = _batch(n=2, seed=0)
        cur = torch.zeros(2, 6)
        nxt = torch.zeros(2, 6)
        nxt[0, 0] = 0.10
        nxt[1, 1] = -0.30
        marker = POLICY_DIM - 1

        def fake(policy_obs):
            return cur if float(policy_obs[0, marker]) < 0.5 else nxt

        batch["obs"][:, marker] = 0.0
        batch["new_obs"][:, marker] = 1.0
        model.policy_mean = fake
        out = model.custom_loss([torch.tensor(0.0)], batch)
        hinge = (0.18 ** 2) / 2
        self.assertAlmostEqual(model.metrics()["smooth_temporal_penalty"], hinge, places=6)
        self.assertAlmostEqual(
            model.metrics()["smooth_temporal_raw"], (0.10 ** 2 + 0.30 ** 2) / 2, places=6)
        self.assertAlmostEqual(model.metrics()["smooth_temporal_active_frac"], 0.5, places=6)
        self.assertAlmostEqual(float(out[0]), TEMPORAL_COEFF * hinge, places=5)
        self.assertEqual(TEMPORAL_DEADBAND, 0.12)
        self.assertEqual(TEMPORAL_COEFF, 1.0)

    def test_temporal_gradient_stays_on_the_policy(self):
        model = _model(smooth_config())
        model.smooth_coeff = 0.0
        with torch.no_grad():
            hidden = model._hidden_layers[0]._model[0]
            hidden.weight.zero_()
            hidden.bias.zero_()
            hidden.weight[0, 0] = 5.0
            second = model._hidden_layers[1]._model[0]
            second.weight.zero_()
            second.bias.zero_()
            second.weight[0, 0] = 1.0
            head = model._logits._model[0]
            head.weight.zero_()
            head.bias.zero_()
            head.weight[0, 0] = 2.0
        batch = _batch(n=4, seed=3)
        batch["obs"].zero_()
        batch["new_obs"] = torch.zeros_like(batch["obs"])
        batch["new_obs"][:, 0] = 1.0
        out = model.custom_loss([torch.tensor(0.0)], batch)
        self.assertGreater(model.metrics()["smooth_temporal_penalty"], 0.0)
        out[0].backward()
        self.assertGreater(float(model._logits._model[0].weight.grad.abs().sum()), 0.0)
        for param in model._critic.parameters():
            self.assertTrue(param.grad is None or float(param.grad.abs().sum()) == 0.0)
        log_std = model._append_free_log_std.log_std
        self.assertTrue(log_std.grad is None or float(log_std.grad.abs().sum()) == 0.0)


class TestSmoothConfig(unittest.TestCase):
    def test_config_and_fingerprint(self):
        from projects.exl_50u.dina_control.default_ray import get_config
        from projects.exl_50u.dina_control.profiles import config_fingerprint

        cfg = get_config(start_docker=False)
        smooth = dict(cfg.trainer.training.model.custom_model_config["smooth"])
        self.assertEqual(smooth, {
            "coeff": SMOOTH_COEFF, "sigma": SMOOTH_SIGMA,
            "temporal_coeff": TEMPORAL_COEFF, "temporal_deadband": TEMPORAL_DEADBAND,
        })
        before = config_fingerprint(cfg)
        cfg.trainer.training.model.custom_model_config["smooth"] = {"coeff": 0.0, "sigma": SMOOTH_SIGMA}
        self.assertNotEqual(before, config_fingerprint(cfg))


if __name__ == "__main__":
    unittest.main()
