"""800 ms phase split: one policy, two trunks, one critic."""
import os
import unittest

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import (
    PHASE_MODEL_NAME, PHASE_THRESH, PHASE_TIME_COL, ensure_registered,
)
from projects.exl_50u.dina_control.critic_obs import critic_offset
from projects.exl_50u.dina_control.obs_v7 import OBS_V7_DIM, OBS_V7_TOTAL


def _build(phase: bool):
    ensure_registered()
    from projects.exl_50u.dina_control import asymmetric_critic as mod
    obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_V7_TOTAL,), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
    custom = {
        "policy_dim": OBS_V7_DIM,
        "vf_hiddens": [128, 128],
        "kappa_bypass": True,
        "zero_policy_input_cols": [25, 26, 27],
    }
    if phase:
        custom.update({
            "phase_split_ms": 800,
            "phase_time_col": PHASE_TIME_COL,
            "phase_thresh": PHASE_THRESH,
        })
    config = {
        "fcnet_hiddens": [64, 64],
        "fcnet_activation": "tanh",
        "vf_share_layers": False,
        "free_log_std": True,
        "custom_model_config": custom,
    }
    return mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "phase")


def _obs(times):
    batch = torch.zeros(len(times), OBS_V7_TOTAL)
    batch[:, PHASE_TIME_COL] = torch.tensor(times, dtype=torch.float32)
    batch[:, 0] = 0.4
    return batch


def _branch_out(model, obs, branch):
    policy, kappa = model._split_policy(obs)
    mean = model._logits if branch == "ramp" else model._logits_flat
    hidden = model._features(policy, kappa, penalty=False, branch=branch)
    log_std = (model._append_free_log_std if branch == "ramp"
               else model._append_free_log_std_flat).log_std
    chosen = log_std.reshape(1, -1).expand(obs.shape[0], -1).clamp(
        min=__import__(
            "projects.exl_50u.dina_control.asymmetric_critic",
            fromlist=["LOG_STD_FLOOR"]).LOG_STD_FLOOR)
    return torch.cat([mean(hidden), chosen], dim=-1)


class TestPhaseSplit(unittest.TestCase):
    def test_time_column_is_the_critic_clock(self):
        start, _stop = critic_offset("time_norm")
        self.assertEqual(OBS_V7_DIM + start, PHASE_TIME_COL)
        self.assertGreater(OBS_V7_TOTAL, PHASE_TIME_COL)

    def test_switch_is_off_by_default(self):
        model = _build(False)
        self.assertFalse(model.phase_split)
        self.assertIsNone(model._hidden_flat)
        action, _ = model({"obs": _obs([0.198, 0.200])})
        self.assertEqual(tuple(action.shape), (2, 12))

    def test_799_uses_ramp_and_800_uses_flat(self):
        model = _build(True)
        with torch.no_grad():
            model._logits_flat._model[0].bias.add_(0.7)
            model._append_free_log_std_flat.log_std.add_(0.2)
        early = _obs([0.198])  # (799-700)/500
        late = _obs([0.200])   # (800-700)/500
        with torch.no_grad():
            got_early, _ = model({"obs": early})
            got_late, _ = model({"obs": late})
            want_early = _branch_out(model, early, "ramp")
            want_late = _branch_out(model, late, "flat")
        self.assertTrue(torch.allclose(got_early, want_early, atol=1e-6))
        self.assertTrue(torch.allclose(got_late, want_late, atol=1e-6))
        self.assertFalse(torch.allclose(got_early[:, :6], got_late[:, :6], atol=1e-5))

    def test_equal_branches_match_the_single_policy(self):
        phase = _build(True)
        single = _build(False)
        single._hidden_layers.load_state_dict(phase._hidden_layers.state_dict())
        single._logits.load_state_dict(phase._logits.state_dict())
        single._append_free_log_std.load_state_dict(phase._append_free_log_std.state_dict())
        with torch.no_grad():
            single._kappa_w.copy_(phase._kappa_w)
        obs = _obs([0.0, 0.198, 0.199, 0.5])
        obs[:, -1] = 0.3
        with torch.no_grad():
            phase_out, _ = phase({"obs": obs})
            single_out, _ = single({"obs": obs})
        self.assertTrue(torch.allclose(phase_out, single_out, atol=1e-6))

    def test_gradient_enters_only_the_selected_branch(self):
        model = _build(True)
        with torch.no_grad():
            model._logits_flat._model[0].bias.add_(0.4)
        early = _obs([0.198])
        out, _ = model({"obs": early})
        model.zero_grad()
        out[:, :6].sum().backward()
        ramp = model._logits._model[0].bias.grad
        flat = model._logits_flat._model[0].bias.grad
        self.assertIsNotNone(ramp)
        self.assertGreater(float(ramp.abs().sum()), 0.0)
        self.assertTrue(flat is None or float(flat.abs().sum()) == 0.0)

        model.zero_grad()
        late, _ = model({"obs": _obs([0.200])})
        late[:, :6].sum().backward()
        ramp = model._logits._model[0].bias.grad
        flat = model._logits_flat._model[0].bias.grad
        self.assertIsNotNone(flat)
        self.assertGreater(float(flat.abs().sum()), 0.0)
        self.assertTrue(ramp is None or float(ramp.abs().sum()) == 0.0)

    def test_checkpoint_roundtrip_keeps_both_branches(self):
        model = _build(True)
        with torch.no_grad():
            model._logits_flat._model[0].bias.add_(0.25)
        other = _build(True)
        other.load_state_dict(model.state_dict())
        obs = _obs([0.198, 0.200])
        with torch.no_grad():
            first, _ = model({"obs": obs})
            second, _ = other({"obs": obs})
        self.assertTrue(torch.equal(first, second))

    def test_both_model_names_are_registered(self):
        ensure_registered()
        from ray.rllib.models.catalog import RLLIB_MODEL
        from ray.tune.registry import _global_registry
        from projects.exl_50u.dina_control.asymmetric_critic import CUSTOM_MODEL_NAME
        phase = _global_registry.get(RLLIB_MODEL, PHASE_MODEL_NAME)
        single = _global_registry.get(RLLIB_MODEL, CUSTOM_MODEL_NAME)
        self.assertIs(phase, single)

    def test_env_switch_defaults_off(self):
        from projects.exl_50u.dina_control.default_ray import phase_model_name, phase_split_ms
        from projects.exl_50u.dina_control.asymmetric_critic import CUSTOM_MODEL_NAME
        saved = os.environ.pop("DINA_PHASE_SPLIT_MS", None)
        try:
            self.assertIsNone(phase_split_ms())
            custom = {}
            self.assertEqual(phase_model_name(custom), CUSTOM_MODEL_NAME)
            self.assertEqual(custom, {})
            os.environ["DINA_PHASE_SPLIT_MS"] = "800"
            custom = {}
            self.assertEqual(phase_model_name(custom), PHASE_MODEL_NAME)
            self.assertEqual(custom["phase_split_ms"], 800)
            self.assertEqual(custom["phase_time_col"], PHASE_TIME_COL)
            self.assertEqual(custom["phase_thresh"], PHASE_THRESH)
        finally:
            if saved is None:
                os.environ.pop("DINA_PHASE_SPLIT_MS", None)
            else:
                os.environ["DINA_PHASE_SPLIT_MS"] = saved


if __name__ == "__main__":
    unittest.main()
