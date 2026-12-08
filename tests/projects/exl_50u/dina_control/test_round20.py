"""Round 20: append z_κ and keep rounds 1–480 identical to r19.

The bypass weight starts at 0 and stays out of the graph until environment
step 460800. z_κ is the last observation column. The critic does not read
it, and the CAPS spatial term does not perturb it.
"""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import ensure_registered, smooth_config
from projects.exl_50u.dina_control.default_ray import SMOOTH_EXEMPT_FROM_STEP
from projects.exl_50u.dina_control.diagnostics import INTEGRAL_CHANNELS, _diag_row, note_step
from projects.exl_50u.dina_control.obs_v7 import (
    OBS_V7_BODY, OBS_V7_DIM, OBS_V7_TOTAL, ErrorIntegrator, kappa_tail,
)
from projects.exl_50u.dina_control.rewards import BIAS_COEFF, BIAS_TAU_MS, SOFTPLUS
from projects.exl_50u.dina_control.train_callback import _apply_smooth_exempt


def _model(total, kappa, seed=0, hiddens=(32, 32)):
    ensure_registered()
    from projects.exl_50u.dina_control import asymmetric_critic as mod

    torch.manual_seed(seed)
    # Import and registration above can run only on the first call. Seed
    # after that so the two models draw the same trunk weights.
    obs_space = gym.spaces.Box(-np.inf, np.inf, (int(total),), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
    custom = {
        "policy_dim": OBS_V7_DIM,
        "vf_hiddens": list(hiddens),
        "zero_policy_input_cols": [25, 26, 27],
        "smooth": smooth_config(),
    }
    if kappa:
        custom["kappa_bypass"] = True
    config = {
        "fcnet_hiddens": list(hiddens), "fcnet_activation": "tanh",
        "vf_share_layers": False, "free_log_std": True, "custom_model_config": custom,
    }
    return mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "test")


def _named_weights(model):
    skip = {"_kappa_w", "_kappa_live"}
    return {
        name: tensor.detach().clone()
        for name, tensor in model.named_parameters()
        if name not in skip and tensor.ndim > 0
    }


def _forward(model, obs):
    logits, _state = model.forward({"obs_flat": obs}, [], None)
    return logits, model.value_function()


class _Policy:
    def __init__(self, model):
        self.model = model

    def get_policy(self):
        return self


class _Algorithm:
    def __init__(self, model):
        self.policy = _Policy(model)

    def get_policy(self):
        return self.policy


class TestKappaIntegral(unittest.TestCase):
    def test_constants_match_the_three_channels_and_kappa_is_a_tail(self):
        self.assertEqual(OBS_V7_DIM, 28)
        self.assertEqual(OBS_V7_BODY, 88)
        self.assertEqual(OBS_V7_TOTAL, 89)
        self.assertEqual(BIAS_COEFF, (2.0, 4.0, 4.0))
        self.assertEqual(BIAS_TAU_MS, 30.0)
        self.assertEqual(SOFTPLUS[0]["bad"], 0.050)
        self.assertEqual(SMOOTH_EXEMPT_FROM_STEP, 460_800)
        integ = ErrorIntegrator()
        self.assertEqual(integ.channels, ("ip", "rmin", "rmax"))
        self.assertEqual(integ.tau_ms, 100.0)
        self.assertEqual(integ.clip, 5.0)
        from projects.exl_50u.dina_control.obs_v7 import load_integral
        spec = load_integral()
        self.assertEqual(spec["channels"], ["ip", "rmin", "rmax"])
        self.assertIsNone(spec["leak"])

    def test_kappa_ramps_clips_and_does_not_move_the_three_channels(self):
        integ = ErrorIntegrator()
        error = np.array([1.0, 2.0, 3.0, 1.0])
        quiet = np.zeros(4)
        integ.update(error, quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.01, 0.02, 0.03], atol=1e-8)
        self.assertAlmostEqual(integ.kappa_value(), 0.01, places=8)
        for _ in range(99):
            integ.update(np.array([0.0, 0.0, 0.0, 1.0]), quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(integ.value(), [0.01, 0.02, 0.03], atol=1e-8)
        self.assertAlmostEqual(integ.kappa_value(), 1.0, places=6)
        held = ErrorIntegrator()
        for _ in range(500):
            held.update(np.array([0.0, 0.0, 0.0, 1.0]), quiet, np.zeros(6), np.zeros(11))
        self.assertAlmostEqual(held.kappa_value(), 5.0, places=6)
        held.update(np.array([0.0, 0.0, 0.0, 1.0]), quiet, np.zeros(6), np.zeros(11))
        self.assertAlmostEqual(held.kappa_value(), 5.0, places=6)
        body = np.arange(OBS_V7_BODY, dtype=np.float32)
        stacked = kappa_tail(body, 9.0)
        self.assertEqual(stacked.shape, (OBS_V7_TOTAL,))
        np.testing.assert_array_equal(stacked[:-1], body)
        self.assertEqual(float(stacked[-1]), 5.0)

    def test_pause_gates_match_the_shape_channels(self):
        error = np.ones(4)
        quiet = np.zeros(4)
        moving = ErrorIntegrator()
        moving.update(error, np.array([0.0, 0.0, 0.0, 0.6]), np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(moving.value(), [0.01, 0.01, 0.01], atol=1e-8)
        self.assertEqual(moving.kappa_value(), 0.0)
        self.assertEqual(moving.kappa_gate, 0.0)

        pf7 = ErrorIntegrator()
        coil = np.zeros(11)
        coil[7] = 0.90
        pf7.update(error, quiet, np.zeros(6), coil)
        np.testing.assert_allclose(pf7.value(), [0.01, 0.0, 0.0], atol=1e-8)
        self.assertEqual(pf7.kappa_value(), 0.0)

        cs = ErrorIntegrator()
        coil = np.zeros(11)
        coil[0] = 0.90
        cs.update(error, quiet, np.zeros(6), coil)
        np.testing.assert_allclose(cs.value(), [0.0, 0.01, 0.01], atol=1e-8)
        self.assertAlmostEqual(cs.kappa_value(), 0.01, places=8)

        rail = ErrorIntegrator()
        rail.update(error, quiet, np.array([0.98, 0, 0, 0, 0, 0]), np.zeros(11))
        np.testing.assert_allclose(rail.value(), [0.0, 0.0, 0.0], atol=1e-8)
        self.assertEqual(rail.kappa_value(), 0.0)

        big = ErrorIntegrator()
        big.update(np.array([1.0, 1.0, 1.0, 4.1]), quiet, np.zeros(6), np.zeros(11))
        np.testing.assert_allclose(big.value(), [0.01, 0.01, 0.01], atol=1e-8)
        self.assertEqual(big.kappa_value(), 0.0)
        big.reset()
        self.assertEqual(big.kappa_value(), 0.0)
        np.testing.assert_allclose(big.value(), [0.0, 0.0, 0.0])


class TestBypassIdentity(unittest.TestCase):
    def test_zero_bypass_matches_r19_until_the_switch_and_then_can_learn(self):
        old = _model(OBS_V7_BODY, kappa=False, seed=4)
        new = _model(OBS_V7_TOTAL, kappa=True, seed=4)
        self.assertIsNotNone(new._kappa_w)
        self.assertTrue(torch.equal(new._kappa_w, torch.zeros_like(new._kappa_w)))
        self.assertFalse(new.kappa_bypass_active)
        old_w = _named_weights(old)
        new_w = _named_weights(new)
        self.assertEqual(set(old_w), set(new_w))
        for name in old_w:
            self.assertTrue(torch.equal(old_w[name], new_w[name]), name)

        obs = torch.randn(6, OBS_V7_TOTAL)
        body = obs[:, :OBS_V7_BODY].contiguous()
        old_logits, old_value = _forward(old, body)
        new_logits, new_value = _forward(new, obs)
        self.assertTrue(torch.equal(old_logits, new_logits))
        self.assertTrue(torch.equal(old_value, new_value))
        changed = obs.clone()
        changed[:, -1] = 3.0
        shifted_logits, shifted_value = _forward(new, changed)
        self.assertTrue(torch.equal(shifted_logits, new_logits))
        self.assertTrue(torch.equal(shifted_value, new_value))

        (old_logits.square().mean() + old_value.square().mean()).backward()
        (new_logits.square().mean() + new_value.square().mean()).backward()
        self.assertIsNone(new._kappa_w.grad)
        for name, left in _named_weights(old).items():
            del left
            grad_old = dict(old.named_parameters())[name].grad
            grad_new = dict(new.named_parameters())[name].grad
            self.assertIsNotNone(grad_old)
            self.assertTrue(torch.equal(grad_old, grad_new), name)

        new.kappa_bypass_active = True
        open_logits, open_value = _forward(new, obs)
        self.assertTrue(torch.equal(open_logits, old_logits))
        self.assertTrue(torch.equal(open_value, old_value))
        with torch.no_grad():
            new._kappa_w.add_(0.25)
        moved, _value = _forward(new, obs)
        self.assertFalse(torch.equal(moved, old_logits))
        new.zero_grad(set_to_none=True)
        moved.square().mean().backward()
        self.assertIsNotNone(new._kappa_w.grad)
        self.assertGreater(float(new._kappa_w.grad.abs().sum()), 0.0)

        state = {key: value.clone() for key, value in new.state_dict().items()}
        new.kappa_bypass_active = False
        new.load_state_dict(state)
        self.assertTrue(new.kappa_bypass_active)

    def test_caps_does_not_perturb_kappa_or_train_its_weight(self):
        model = _model(OBS_V7_TOTAL, kappa=True, seed=5)
        model.kappa_bypass_active = True
        model.smooth_exempt_active = True
        with torch.no_grad():
            model._kappa_w.add_(0.2)
        obs = torch.randn(4, OBS_V7_TOTAL)
        batch = {"obs": obs, "new_obs": obs.clone(),
                 "terminateds": torch.zeros(4), "truncateds": torch.zeros(4)}
        torch.manual_seed(8)
        penalty = model._spatial_penalty(batch)
        after = torch.get_rng_state()
        torch.manual_seed(8)
        _ = model.smooth_sigma * torch.randn_like(obs[:, :OBS_V7_DIM])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        penalty.backward()
        self.assertIsNone(model._kappa_w.grad)
        grad = model._hidden_layers[0]._model[0].weight.grad
        self.assertTrue(torch.all(grad[:, 25:28] == 0))
        self.assertGreater(float(grad[:, :25].abs().sum()), 0.0)

    def test_callback_opens_the_bypass_at_460800(self):
        model = _model(OBS_V7_TOTAL, kappa=True, seed=1)
        algorithm = _Algorithm(model)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            _apply_smooth_exempt(algorithm, {"num_env_steps_sampled_lifetime": 459_840})
            self.assertFalse(model.kappa_bypass_active)
            self.assertFalse(model.smooth_exempt_active)
            _apply_smooth_exempt(algorithm, {"num_env_steps_sampled_lifetime": 460_800})
            self.assertTrue(model.kappa_bypass_active)
            self.assertTrue(model.smooth_exempt_active)
        self.assertEqual(buffer.getvalue().strip().splitlines(), ["smooth_exempt=on steps=460800"])


class TestDiagnosticsAndConfig(unittest.TestCase):
    def test_diag_row_and_figure_show_kappa_from_iteration_481(self):
        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        self.assertEqual(INTEGRAL_CHANNELS, ("ip", "rmin", "rmax", "kappa"))
        row = _diag_row({
            "env_runners": {"custom_metrics": {
                "diag_int_abs_3_mean": 1.25,
                "diag_int_active_3_mean": 0.5,
                "diag_int_cap_3_mean": 0.0,
                "diag_int_n_mean": 1.0,
            }},
        }, 481, [])
        self.assertAlmostEqual(row["int_abs_mean_kappa"], 1.25)
        self.assertAlmostEqual(row["int_active_frac_kappa"], 0.5)

        class Ep:
            def __init__(self, info):
                self.user_data = {}
                self.info = info

            def last_info_for(self):
                return self.info

        ep = Ep({
            "z_int": [0.1, 0.2, 0.3, -0.4],
            "int_gate": [1.0, 0.0, 1.0, 1.0],
            "int_clip": 5.0,
        })
        note_step(ep)
        self.assertAlmostEqual(ep.user_data["diag_int_abs_3"], 0.4)
        self.assertEqual(ep.user_data["diag_int_active_3"], 1.0)

        labels = []
        real_save = plots._save

        def capture(fig, path):
            for ax in fig.axes:
                labels.extend(ax.get_legend_handles_labels()[1])
            return real_save(fig, path)

        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            early = {"env_steps": "459840", "iteration": "480", "int_abs_mean_kappa": "0.2",
                     "caps_z_sq": "0.1", "caps_err_sq": "0.2",
                     "smooth_penalty": "0.3", "smooth_temporal_penalty": "0.4"}
            late = dict(early)
            late.update({"env_steps": "460800", "iteration": "481", "int_abs_mean_kappa": "0.8"})
            plots._save = capture
            try:
                labels.clear()
                plots._caps_gain(Path(tmp) / "early.png",
                                 np.array([459.84]), [early], None)
                self.assertNotIn("z_κ", labels)
                labels.clear()
                plots._caps_gain(Path(tmp) / "late.png",
                                 np.array([459.84, 460.8]), [early, late], None)
                self.assertIn("z_κ", labels)
            finally:
                plots._save = real_save
        self.assertEqual(plots.fast_eval_figure_names(480), plots.FAST_EVAL_FIGURES)
        self.assertIn("14_caps_gain.png", plots.fast_eval_figure_names(481))
        self.assertNotIn("14_caps_gain.png", plots.fast_eval_figure_names(480))

    def test_partial_fast_eval_is_not_called_e4(self):
        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        labels = []
        real_save = plots._save

        def capture(fig, path):
            for ax in fig.axes:
                labels.extend(ax.get_legend_handles_labels()[1])
            return real_save(fig, path)

        import tempfile
        row = {
            "env_steps": "211200", "iteration": "220", "n_alive": "2", "n_total": "4",
            "e4": "0.90", "rel_ip": "0.9", "rel_rmin": "0.9",
            "rel_rmax": "0.9", "rel_kappa": "0.9",
        }
        with tempfile.TemporaryDirectory() as tmp:
            plots._save = capture
            try:
                path = plots._val_error(Path(tmp) / "07_rel_error_val.png", [row], None)
                self.assertTrue(Path(path).is_file())
            finally:
                plots._save = real_save
        self.assertIn("非 5/5", labels)
        self.assertNotIn(plots.E4_LEGEND, labels)

    def test_run_meta_records_the_bypass_and_leaves_the_integral_table(self):
        import tempfile

        from projects.exl_50u.dina_control.profiles import build_config

        saved = dict(os.environ)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                os.environ["DINA_TRAIN_BATCH"] = "960"
                os.environ["DINA_EVAL_MODE"] = "offline"
                os.environ.pop("DINA_LR", None)
                os.environ.pop("DINA_INITIAL_CHECKPOINT", None)
                cfg = build_config(
                    profile="full", seed=0, run_tag="p20561r20", start_plants=False,
                    obs_version="v7", target_mode="two_phase",
                    curriculum="linear_steps", pf34="on", action_bias="on",
                )
                meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
                custom = cfg.trainer.training.model.custom_model_config
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertTrue(custom["kappa_bypass"])
        self.assertEqual(custom["policy_dim"], 28)
        self.assertEqual(meta["observation_dim"], 89)
        self.assertEqual(meta["kappa_bypass"]["from_step"], 460800)
        self.assertFalse(meta["kappa_bypass"]["critic"])
        self.assertEqual(meta["kappa_bypass"]["caps"], "unperturbed")
        self.assertEqual(meta["integral"]["channels"], ["ip", "rmin", "rmax"])
        self.assertEqual(meta["smooth_exempt"]["from_step"], 460800)
        self.assertEqual(meta["lr_rule"]["drop_step"], 460800)
        self.assertNotIn("initial_checkpoint", meta)


class TestObservationTail(unittest.TestCase):
    def test_simulator_appends_kappa_without_moving_the_body(self):
        from projects.exl_50u.dina_control.dina_simulator import DinaSimulator

        class Plant:
            def __init__(self):
                self.t = 700.0

            def reset(self, shot=14488, checkpoint_ms=700, **kwargs):
                self.t = float(checkpoint_ms)
                return self._obs()

            def step(self, action=None, **kwargs):
                self.t += 1.0
                return self._obs()

            def _obs(self):
                return {
                    "Ip": 400000.0, "Rmin": 0.85, "Rmax": 1.25, "kappa": 1.2,
                    "time_ms": self.t, "I_PF": [0.0] * 12, "failure": False,
                }

        sim = DinaSimulator("obs", {
            "engine": Plant(),
            "obs_version": "v7",
            "action_dim": 6,
            "train_shots": [14488],
            "base_max_steps": 200,
            "full_max_steps": 540,
            "apply_obs_noise": False,
            "apply_obs_delay": False,
            "coil_obs_noise": 0.0,
            "target_mode": "table",
            "curriculum_mode": "gated",
            "curriculum_level": 0.0,
            "start_ms_choices": [700],
            "physics_dr": {"enabled": True, "client": True, "vs_pid": False, "dina": False, "scale": 1.0},
            "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
            "pf34_enabled": True,
            "ignore_curriculum_file": True,
            "seed": 1,
            "cutoff_ms": 1200.0,
        })
        obs, info = sim.reset(seed=2)
        self.assertEqual(obs.shape, (OBS_V7_TOTAL,))
        self.assertEqual(float(obs[-1]), float(info["z_kappa"]))
        self.assertEqual(info["z_channels"][-1], "kappa")
        self.assertEqual(len(info["z_int"]), 4)
        np.testing.assert_allclose(obs[25:28], np.asarray(info["z_int"][:3], dtype=np.float32))
        obs2, _reward, _terminated, _truncated, info2 = sim.step(np.zeros(6))
        self.assertEqual(float(obs2[-1]), float(info2["z_kappa"]))
        self.assertEqual(obs2.shape, (OBS_V7_TOTAL,))


if __name__ == "__main__":
    unittest.main()
