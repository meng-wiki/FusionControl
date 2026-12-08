"""Round 19: from step 460800 the CAPS spatial term leaves integral columns alone.

Iterations 1–480 stay on the r17 penalty, including the random stream.
Fast eval still scores the raw checkpoint.
"""
import csv
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from projects.exl_50u.dina_control.asymmetric_critic import (
    SMOOTH_COEFF, SMOOTH_EXEMPT_COLS, SMOOTH_SIGMA, column_diff_sq, ensure_registered,
    smooth_config,
)
from projects.exl_50u.dina_control.caps_precheck import (
    GATE_LIMIT, execute, gates_empty, mean_gate_fracs,
)
from projects.exl_50u.dina_control.default_ray import (
    LR_DROP_STEP, SMOOTH_EXEMPT_FROM_STEP, lr_for_step,
)
from projects.exl_50u.dina_control.obs_v7 import OBS_V7_TOTAL
from projects.exl_50u.dina_control.selection import note_fast_eval
from projects.exl_50u.dina_control.train_callback import _apply_smooth_exempt

R17_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r17-results/DINA_RAY/"
    "p20561r17_s0_31830909/eval_node/val_history.csv"
)


def _model(policy_dim=28, smooth=None):
    ensure_registered()
    from projects.exl_50u.dina_control import asymmetric_critic as mod

    obs_space = gym.spaces.Box(-np.inf, np.inf, (OBS_V7_TOTAL,), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
    custom = {"policy_dim": int(policy_dim), "vf_hiddens": [32, 32]}
    if smooth is not None:
        custom["smooth"] = smooth
    config = {
        "fcnet_hiddens": [32, 32], "fcnet_activation": "tanh",
        "vf_share_layers": False, "free_log_std": True, "custom_model_config": custom,
    }
    return mod.AsymmetricCriticModel(obs_space, act_space, 12, config, "test")


def _batch(n=8, seed=0, policy_dim=28):
    rng = np.random.default_rng(seed)
    obs = torch.as_tensor(rng.normal(size=(n, OBS_V7_TOTAL)), dtype=torch.float32)
    return {"obs": obs, "new_obs": obs.clone(),
            "terminateds": torch.zeros(n), "truncateds": torch.zeros(n)}


def _r17_spatial(model, batch):
    policy_obs = batch["obs"][:, :model.policy_dim]
    noisy = policy_obs + model.smooth_sigma * torch.randn_like(policy_obs)
    diff = model.policy_mean(policy_obs) - model.policy_mean(noisy)
    return diff.pow(2).sum(dim=-1).mean()


class _ModelFlag:
    def __init__(self, policy_dim=28):
        self.policy_dim = policy_dim
        self._smooth_exempt_active = False
        self.prints = []

    @property
    def smooth_exempt_active(self):
        return self._smooth_exempt_active

    @smooth_exempt_active.setter
    def smooth_exempt_active(self, value):
        if value and self.policy_dim < 28:
            raise RuntimeError("policy_dim")
        self._smooth_exempt_active = bool(value)


class _Policy:
    def __init__(self, model):
        self.model = model


class _Algorithm:
    def __init__(self, model):
        self.policy = _Policy(model)

    def get_policy(self):
        return self.policy


def _frames(open_every, n=10, z=(0.2, -0.3, 0.4)):
    """n flat steps from 801 ms. Channel j is open on the first open_every[j] of each 10."""
    frames = []
    for index in range(n):
        obs = np.zeros(28, dtype=np.float32)
        for channel, count in enumerate(open_every):
            if index % 10 >= int(count):
                obs[channel] = 5.0
        if index == n - 1:
            obs[25:28] = np.asarray(z, dtype=np.float32)
        frames.append({"obs": obs, "time_ms": 801.0 + index})
    return frames


def _trace():
    return [{
        "time_ms": 810.0, "failure": False,
        "Ip": 490.0, "Ip_ref": 500.0,
        "Rmin": 0.29, "Rmin_ref": 0.30,
        "Rmax": 1.25, "Rmax_ref": 1.24,
    }]


class TestExemptPenalty(unittest.TestCase):
    def test_off_matches_r17_penalty_and_rng(self):
        model = _model(smooth=smooth_config())
        batch = _batch(seed=2)
        self.assertFalse(model.smooth_exempt_active)
        torch.manual_seed(11)
        got = model._spatial_penalty(batch)
        state = torch.get_rng_state()
        torch.manual_seed(11)
        ref = _r17_spatial(model, batch)
        self.assertTrue(torch.equal(got, ref))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_on_zeros_integral_noise_keeps_rng_and_weight_grad(self):
        model = _model(smooth=smooth_config())
        with torch.no_grad():
            model._hidden_layers[0]._model[0].weight.mul_(8.0)
            model._logits._model[0].weight.mul_(4.0)
        batch = _batch(seed=3)
        seen = []
        original = model._policy_mean_for_penalty

        def wrapped(obs, kappa=None):
            seen.append(obs.detach().clone())
            return original(obs, kappa)

        model._policy_mean_for_penalty = wrapped
        model.smooth_exempt_active = True
        torch.manual_seed(12)
        penalty = model._spatial_penalty(batch)
        state_on = torch.get_rng_state()
        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.equal(seen[1][:, 25:28], seen[0][:, 25:28]))
        self.assertFalse(torch.equal(seen[1][:, :25], seen[0][:, :25]))
        torch.manual_seed(12)
        model.smooth_exempt_active = False
        model._spatial_penalty(batch)
        self.assertTrue(torch.equal(state_on, torch.get_rng_state()))
        model.smooth_exempt_active = True
        penalty = model._spatial_penalty(batch)
        penalty.backward()
        grad = model._hidden_layers[0]._model[0].weight.grad
        self.assertTrue(torch.all(grad[:, 25:28] == 0))
        self.assertGreater(float(grad[:, :25].abs().sum()), 0.0)

    def test_caps_diagnostics_do_not_draw_random_numbers(self):
        model = _model(smooth=smooth_config())
        batch = _batch(seed=4)
        torch.manual_seed(9)
        model._spatial_penalty(batch)
        after = torch.get_rng_state()
        torch.manual_seed(9)
        policy = batch["obs"][:, :28]
        _ = model.smooth_sigma * torch.randn_like(policy)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        metrics = model.metrics()
        self.assertIn("caps_z_sq", metrics)
        self.assertIn("caps_err_sq", metrics)
        self.assertEqual(metrics["smooth_exempt_active"], 0.0)
        self.assertEqual(tuple(SMOOTH_EXEMPT_COLS), (25, 26, 27))
        self.assertEqual(SMOOTH_SIGMA, 0.05)
        self.assertEqual(SMOOTH_COEFF, 2.0)

    def test_narrow_policy_rejects_the_switch(self):
        model = _model(policy_dim=22, smooth=smooth_config())
        with self.assertRaises(RuntimeError):
            model.smooth_exempt_active = True

    def test_column_diff_matches_a_hand_difference(self):
        model = _model(smooth=smooth_config())
        obs = _batch(n=4, seed=6)["obs"][:, :28]
        manual = []
        base = model.policy_mean(obs)
        for col in (25, 26, 27):
            shifted = obs.clone()
            shifted[:, col] = shifted[:, col] + 0.05
            manual.append((base - model.policy_mean(shifted)).pow(2).sum(-1))
        expect = torch.stack(manual).mean()
        state = torch.get_rng_state()
        got = column_diff_sq(model.policy_mean, obs, (25, 26, 27))
        self.assertTrue(torch.equal(got, expect.detach()))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))


class TestExemptSchedule(unittest.TestCase):
    def test_callback_flips_once_at_460800_and_lr_is_unchanged(self):
        self.assertEqual(SMOOTH_EXEMPT_FROM_STEP, LR_DROP_STEP)
        self.assertEqual(LR_DROP_STEP, 460_800)
        self.assertAlmostEqual(lr_for_step(459_840, 260_000), 7.46e-5, places=6)
        self.assertAlmostEqual(lr_for_step(460_800, 260_000), 3.0e-5)
        model = _ModelFlag()
        algorithm = _Algorithm(model)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            _apply_smooth_exempt(algorithm, {"num_env_steps_sampled_lifetime": 459_840})
            self.assertFalse(model.smooth_exempt_active)
            _apply_smooth_exempt(algorithm, {"num_env_steps_sampled_lifetime": 460_800})
            self.assertTrue(model.smooth_exempt_active)
            _apply_smooth_exempt(algorithm, {"num_env_steps_sampled_lifetime": 461_760})
            self.assertTrue(model.smooth_exempt_active)
        text = buffer.getvalue().strip().splitlines()
        self.assertEqual(text, ["smooth_exempt=on steps=460800"])

    def test_run_meta_records_the_exempt_window(self):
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
                    profile="full", seed=0, run_tag="p20561r19", start_plants=False,
                    obs_version="v7", target_mode="two_phase",
                    curriculum="linear_steps", pf34="on", action_bias="on",
                )
                meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
        finally:
            os.environ.clear()
            os.environ.update(saved)
        self.assertEqual(meta["smooth_exempt"]["cols"], [25, 26, 27])
        self.assertEqual(meta["smooth_exempt"]["from_step"], 460800)
        self.assertEqual(meta["lr_rule"]["drop_step"], 460800)
        self.assertNotIn("initial_checkpoint", meta)

    def test_r17_history_still_stops_at_600_with_final_best(self):
        self.assertTrue(R17_HISTORY.is_file(), R17_HISTORY)
        state = None
        with R17_HISTORY.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                state = note_fast_eval(
                    state,
                    env_steps=int(float(row["env_steps"])),
                    iteration=int(float(row["iteration"])),
                    e4=float(row["e4"]),
                    n_alive=int(float(row["n_alive"])),
                    n_total=int(float(row.get("n_total") or 4)),
                )
                if int(float(row["iteration"])) == 600:
                    break
        self.assertEqual(state["rule"], "E1")
        self.assertEqual(state["best_iteration"], 520)
        self.assertAlmostEqual(state["best_e4"], 0.025442, places=6)


class TestRawCheckpoint(unittest.TestCase):
    def test_iteration_500_scores_the_raw_checkpoint(self):
        import tempfile

        from projects.exl_50u.dina_control import eval_watcher as watcher_mod

        calls = []

        def fake_suite(cfg, checkpoint, split="val", ports=None):
            calls.append((str(checkpoint), split))
            return [{
                "survive_full": 1, "e_bar": 0.02, "p_dv_mean": 0.4,
                "rel_ip": 0.02, "rel_rmin": 0.02, "rel_rmax": 0.02, "rel_kappa": 0.02,
                "start_ms": 700, "fail_kind": "",
            } for _ in range(4)]

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = run / "checkpoint_000099"
            (ckpt / "policies" / "default_policy").mkdir(parents=True)
            watcher = watcher_mod.Watcher(None, run, ["127.0.0.1:1"], run_suite=fake_suite)
            import projects.exl_50u.dina_control.evaluate_suite as suite
            original = suite.run_jobs
            suite.run_jobs = lambda *args, **kwargs: []
            try:
                summary = watcher.evaluate(ckpt, {"iteration": 500, "env_steps": 480000})
            finally:
                suite.run_jobs = original
        self.assertEqual(calls, [(str(ckpt), "fast")])
        self.assertEqual(summary["checkpoint"], str(ckpt))
        self.assertNotIn("swa", summary["checkpoint"])


class TestCapsPrecheckVerdict(unittest.TestCase):
    def _run(self, open_every):
        import tempfile

        def runner(run_dir, iterations, endpoints):
            del run_dir, endpoints
            rows = []
            for iteration in iterations:
                counts = open_every if iteration == 480 else (0, 0, 0)
                for start, seed in ((660, 101), (700, 102), (720, 103), (740, 104)):
                    rows.append({
                        "iteration": iteration,
                        "checkpoint": f"ckpt-{iteration}",
                        "start_ms": start,
                        "eval_seed": seed,
                        "frames": _frames(counts),
                        "trace": _trace(),
                        "caps": {
                            "caps_z_sq": 9.0, "caps_err_sq": 4.0, "integral_caps_share": 0.8,
                        },
                    })
            return rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            out = root / "out"
            run.mkdir()
            with (run / "diag.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "iteration", "smooth_penalty", "smooth_temporal_penalty", "policy_loss",
                ])
                writer.writeheader()
                writer.writerow({
                    "iteration": 400, "smooth_penalty": 1.0,
                    "smooth_temporal_penalty": 2.0, "policy_loss": -0.4,
                })
                writer.writerow({
                    "iteration": 500, "smooth_penalty": 3.0,
                    "smooth_temporal_penalty": 4.0, "policy_loss": -0.2,
                })
                writer.writerow({
                    "iteration": 600, "smooth_penalty": 5.0,
                    "smooth_temporal_penalty": 6.0, "policy_loss": -0.6,
                })
            payload = execute(run, [480, 520], out, runner=runner)
            text = json.loads((out / "caps_precheck.json").read_text(encoding="utf-8"))
            table = list(csv.DictReader((out / "caps_precheck.csv").open(encoding="utf-8")))
        return payload, text, table

    def test_all_below_0_2_does_not_train(self):
        payload, text, table = self._run((1, 1, 1))
        self.assertEqual(payload["verdict"], "no_train")
        self.assertFalse(payload["train"])
        for name in ("ip", "rmin", "rmax"):
            self.assertAlmostEqual(payload["gate_open_frac"][name], 0.1)
            self.assertLess(payload["gate_open_frac"][name], GATE_LIMIT)
        self.assertIn("不开训", payload["reason"])
        self.assertEqual(text["r17_diag_400_600"]["smooth_penalty_median"], 3.0)
        self.assertEqual(text["r17_diag_400_600"]["smooth_temporal_penalty_median"], 4.0)
        self.assertEqual(text["r17_diag_400_600"]["policy_loss_median"], -0.4)
        self.assertEqual(len(table), 8)
        self.assertEqual(table[0]["caps_z_sq"], "9.0")
        self.assertAlmostEqual(float(table[0]["z_ip_end"]), 0.2)
        self.assertAlmostEqual(float(table[0]["bias_ip_flat_kA"]), 10.0)
        self.assertAlmostEqual(float(table[0]["bias_rmin_flat_mm"]), 10.0)
        self.assertAlmostEqual(float(table[0]["bias_rmax_flat_mm"]), -10.0)
        fracs = mean_gate_fracs(payload["rows"], 480)
        self.assertTrue(gates_empty(fracs))

    def test_one_channel_at_0_2_trains_and_caps_does_not_vote(self):
        payload, _text, _table = self._run((0, 0, 2))
        self.assertEqual(payload["verdict"], "train")
        self.assertAlmostEqual(payload["gate_open_frac"]["rmax"], 0.2)
        self.assertAlmostEqual(payload["gate_open_frac"]["ip"], 0.0)
        self.assertFalse(gates_empty(payload["gate_open_frac"]))
        self.assertEqual(payload["rows"][0]["caps_z_sq"], 9.0)
        self.assertIn("开训", payload["reason"])

    def test_plots_keep_07_without_a_real_four_of_four(self):
        import tempfile

        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            row = {
                "env_steps": "19200", "return_mean": "1", "percent_reward": "1",
                "bias_pen_mean": "0", "entropy": "-1", "kl": "0.01", "cur_kl_coeff": "0.2",
                "disrupt_rate": "0", "coil_limit_rate": "0", "plant_error_rate": "0",
                "fail_rate": "0", "vf_loss": "1", "vf_explained_var": "0.5",
                "offset_amp": "0.2", "terminal_penalty": "-1", "lr": "3e-4",
                "caps_z_sq": "0.1", "caps_err_sq": "0.2",
                "smooth_penalty": "0.3", "smooth_temporal_penalty": "0.4",
            }
            for index in range(6):
                row[f"action_std_{index}"] = "0.2"
            with (run / "diag.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            node = run / "eval_node"
            node.mkdir()
            partial = {
                "env_steps": "211200", "iteration": "220", "n_alive": "2", "n_total": "4",
                "e4": "0.90", "rel_ip": "0.9", "rel_rmin": "0.9",
                "rel_rmax": "0.9", "rel_kappa": "0.9",
            }
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(partial))
                writer.writeheader()
                writer.writerow(partial)
            names = {Path(path).name for path in plots.plot_zh(run)}
        self.assertIn("07_rel_error_val.png", names)
        self.assertIn("14_caps_gain.png", names)
        self.assertEqual(plots.REWARD_TITLE, "r20 = r19 + 第 481 轮起策略使用 z_κ")
        self.assertEqual(plots.fast_eval_figure_names(20), plots.FAST_EVAL_FIGURES)
        self.assertIn("14_caps_gain.png", plots.fast_eval_figure_names(481))
        self.assertIn("11_ext1200.png", plots.fast_eval_figure_names(20, has_ext=True))
        self.assertNotIn("14_caps_gain.png", plots.fast_eval_figure_names(480))


class TestRound19Watch(unittest.TestCase):
    def test_supervisor_names_round_19_and_does_not_stop(self):
        import tempfile

        from projects.exl_50u.dina_control.supervise_20561 import (
            R17_BEST_E4, R17_BEST_E4_FINAL, _round19,
        )

        self.assertEqual(R17_BEST_E4, 0.025598194714072157)
        self.assertEqual(R17_BEST_E4_FINAL, 0.025442)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            text = _round19({
                "best_e4": 0.026,
                "diag_rows": [{
                    "env_steps": "460800", "lr": "3e-5", "vf_loss": "1.2",
                    "fail_rate": "0.08", "caps_z_sq": "0.01",
                }],
            }, run)
            self.assertIn("第 20 轮监督", text)
            self.assertIn("积分列退出 CAPS", text)
            self.assertIn("只记录，不写 STOP", text)
            self.assertFalse((run / "STOP").exists())


if __name__ == "__main__":
    unittest.main()
