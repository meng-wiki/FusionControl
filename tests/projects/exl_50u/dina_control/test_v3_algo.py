#!/usr/bin/env python3
"""Round-3 (v3) checks: PF3/PF4 switch, plant env, teacher wiring, gates, r_max, BC."""
import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control import default_ray
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator, scale_policy_obs
from projects.exl_50u.dina_control.obs_v2 import DEFAULT_BLOCKS, compose_v2, dead_coils, obs_dim
from projects.exl_50u.dina_control.probes import freeze_r_max_from_rollouts
from projects.exl_50u.dina_control.surrogate_plant import SurrogatePlant

_PLANT_SERVER = (Path(__file__).resolve().parents[4] / "projects" / "exl_50u" / "envs"
                 / "DINAmodel" / "docker" / "context" / "python" / "exl-50U" / "plant_server.py")
_TEMPLATE = (Path(__file__).resolve().parents[4] / "projects" / "exl_50u" / "envs"
             / "DINAmodel" / "docker" / "context" / "shots" / "14488" / "template" / "dina_data.dat")


def _sim(pf34: bool, **extra):
    cfg = {
        "engine": SurrogatePlant(config={"seed": 0}),
        "obs_version": "v2", "train_shots": [14488], "max_steps": 20,
        "apply_obs_noise": False, "target_mode": "table", "start_ms_choices": [700],
        "pf34_enabled": pf34, "seed": 0,
        "action_operators": [{"name": "rescale", "params": {
            "min_value": list(default_ray.ACTION_MIN), "max_value": list(default_ray.ACTION_MAX),
            "forward_mode": False}}],
    }
    cfg.update(extra)
    return DinaSimulator(name="t", config=cfg)


class TestPf34(unittest.TestCase):
    def test_dims(self):
        self.assertEqual(obs_dim(DEFAULT_BLOCKS, pf34=True), 28)
        self.assertEqual(obs_dim(DEFAULT_BLOCKS, pf34=False), 26)
        self.assertEqual(dead_coils(True), ())
        self.assertEqual(dead_coils(False), (3, 4))

    def test_env_default_is_connected(self):
        old = os.environ.pop("DINA_PF34", None)
        try:
            self.assertTrue(default_ray.pf34_enabled())
        finally:
            if old is not None:
                os.environ["DINA_PF34"] = old

    def test_compose_skips_coils(self):
        ipf = np.arange(11, dtype=float) * 1000.0
        on = compose_v2(("ipf",), np.ones(4), np.ones(4), np.zeros(4), ipf, np.zeros(6),
                        np.full(11, 1e4))
        off = compose_v2(("ipf",), np.ones(4), np.ones(4), np.zeros(4), ipf, np.zeros(6),
                         np.full(11, 1e4), skip_coils=(3, 4))
        self.assertEqual(on.size, 11)
        self.assertEqual(off.size, 9)
        self.assertNotIn(0.3, list(np.round(off, 3)))

    def test_reset_kwargs_and_dead_pair(self):
        sim = _sim(True)
        obs, _ = sim.reset(seed=0)
        self.assertEqual(obs.shape, (28,))
        self.assertTrue(sim.engine.last_reset_kwargs.get("pf34_connect"))
        self.assertAlmostEqual(sim.engine.last_reset_kwargs.get("pf34_res_ohm"), 0.00277)
        sim_off = _sim(False)
        obs_off, _ = sim_off.reset(seed=0)
        self.assertEqual(obs_off.shape, (26,))
        self.assertNotIn("pf34_connect", sim_off.engine.last_reset_kwargs)
        volts = sim_off._process_action(np.ones(6))
        self.assertEqual(volts[3], 0.0)  # PF3
        self.assertEqual(volts[4], 0.0)  # PF4
        self.assertGreater(sim._process_action(np.ones(6))[3], 0.0)

    def test_residual_scale_default(self):
        self.assertEqual(default_ray.default_residual_scale(True)[2], 30.0)
        self.assertEqual(default_ray.default_residual_scale(False)[2], 0.0)

    def test_obs_v1_matches_scale_policy_obs(self):
        sim = _sim(True)
        sim.reset(seed=0)
        expected = scale_policy_obs(np.concatenate([sim._delayed_meas, sim.target]))
        np.testing.assert_allclose(sim._last_obs_v1, expected, rtol=1e-6)

    def test_dina_overrides_sampled(self):
        sim = _sim(True, physics_dr={"enabled": True, "client": False, "dina": True, "scale": 1.0},
                   curriculum_level=1.0)
        sim.reset(seed=0)
        ov = sim.engine.last_reset_kwargs.get("dina_overrides")
        self.assertIsNotNone(ov)
        self.assertTrue(0.75 <= ov["te_scale"] <= 1.25)
        self.assertTrue(0.88 <= ov["q_threshold"] <= 0.99)

    def test_dina_overrides_fixed(self):
        sim = _sim(True, dina_overrides_fixed={"te_scale": 0.75})
        sim.reset(seed=0)
        self.assertEqual(sim.engine.last_reset_kwargs["dina_overrides"], {"te_scale": 0.75})


class TestPlantEnv(unittest.TestCase):
    def test_run_dir_never_reaches_plants(self):
        env = default_ray.plant_env({"DINA_RUN_DIR": "/results/x", "PATH": "/bin"})
        self.assertNotIn("DINA_RUN_DIR", env)
        self.assertIn("DINA_PLANT_WORK_DIR", env)

    def test_dina_root_relative(self):
        old = os.environ.pop("DINA_ROOT", None)
        try:
            root = default_ray.dina_root()
            self.assertEqual(root.name, "DINA")
            self.assertEqual(root.parent, default_ray.fusioncontrol_root().parent)
        finally:
            if old is not None:
                os.environ["DINA_ROOT"] = old


class TestPlantServerOverrides(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("plant_server_copy", _PLANT_SERVER)
        cls.ps = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ps)

    def test_work_dir_ignores_run_dir(self):
        old = os.environ.get("DINA_RUN_DIR")
        os.environ["DINA_RUN_DIR"] = "/should/not/be/used"
        try:
            self.assertNotIn("should", str(self.ps.plant_work_dir()))
        finally:
            if old is None:
                os.environ.pop("DINA_RUN_DIR", None)
            else:
                os.environ["DINA_RUN_DIR"] = old

    def test_apply_overrides(self):
        import tempfile
        text = _TEMPLATE.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dina_data.dat"
            path.write_text(text)
            self.ps.apply_dina_overrides(path, {"te_scale": 2.0, "q_threshold": 0.93},
                                         pf34_connect=True)
            lines = path.read_text().splitlines()
        i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["fixed_te"])
        orig = text.splitlines()
        self.assertAlmostEqual(float(lines[i + 3].split()[1]), 2.0 * float(orig[i + 3].split()[1]))
        q = next(k for k, l in enumerate(lines) if l.split()[:1] == ["q_threshold"])
        self.assertAlmostEqual(float(lines[q + 1]), 0.93)
        n = next(k for k, l in enumerate(lines) if l.split()[:1] == ["n_t"])
        rows = int(lines[n + 1])
        for k in range(n + 3, n + 3 + rows):
            cols = lines[k].split()
            self.assertAlmostEqual(float(cols[4]), 0.00277 / 23 ** 2, places=12)
            self.assertAlmostEqual(float(cols[5]), 0.00277 / 23 ** 2, places=12)


class TestGatesAndRates(unittest.TestCase):
    def test_reference_required(self):
        import pandas as pd
        from projects.exl_50u.dina_control.stage_gate import m1_ok

        ok, detail = m1_ok(pd.DataFrame({"dina/early_frac": [0.0]}), None)
        self.assertFalse(ok)
        self.assertIn("error", detail)

    @staticmethod
    def _m1_inputs(run_clean=50.0, ref_clean=85.0, run_end=772.0, teacher_end=774.0,
                   run_table_score=81.5, ref_table_score=81.3):
        import pandas as pd

        progress = pd.DataFrame({
            "dina/eval_ip_800_900": [496.0] * 10, "dina/eval_err_ip": [0.02] * 10,
            "dina/err_ip_anchored_random": [0.05] * 4 + [0.045] * 6,
            "dina/early_frac": [0.05] * 10, "dina/per_step_clean": [run_clean] * 10,
        })
        reference = pd.DataFrame({"dina/per_step_clean": [ref_clean] * 10})

        def eps(table_score, end, mae):
            alive = end is None
            return pd.DataFrame([
                {"target_mode": "table", "ip_scale": "", "steps": 200, "survived": 1,
                 "disrupt_ms": None, "mae_ip_rel": 0.02, "mean_step_score": table_score},
                {"target_mode": "anchored_random", "ip_scale": 0.8,
                 "steps": 200 if alive else int(end - 700), "survived": int(alive),
                 "disrupt_ms": None if alive else end, "mae_ip_rel": mae,
                 "mean_step_score": 25.0},
            ])

        return (progress, reference, eps(run_table_score, run_end, 0.050),
                eps(ref_table_score, 773.0, 0.052), eps(81.0, teacher_end, 0.059))

    def test_m1_clean_compares_same_target_mode(self):
        from projects.exl_50u.dina_control.stage_gate import m1_ok

        progress, ref, run_eps, ref_eps, teacher_eps = self._m1_inputs()
        ok, detail = m1_ok(progress, ref, run_eps, ref_eps, teacher_eps,
                           target_mode="mixed", ref_target_mode="table")
        self.assertTrue(ok, detail)
        self.assertEqual(detail["clean_basis"], "val_table_mean_step_score")
        ok, detail = m1_ok(progress, ref, run_eps, ref_eps, teacher_eps,
                           target_mode="table", ref_target_mode="table")
        self.assertFalse(ok)
        self.assertEqual(detail["clean_basis"], "train_per_step_clean")
        progress, ref, run_eps, ref_eps, teacher_eps = self._m1_inputs(run_table_score=80.0)
        ok, _ = m1_ok(progress, ref, run_eps, ref_eps, teacher_eps,
                      target_mode="mixed", ref_target_mode="table")
        self.assertFalse(ok)

    def test_m1_pseudo_disrupt_not_before_teacher(self):
        from projects.exl_50u.dina_control.stage_gate import PSEUDO_DISRUPT_TOL_MS, m1_ok

        kw = {"target_mode": "mixed", "ref_target_mode": "table"}
        ok, detail = m1_ok(*self._m1_inputs(run_end=774.0 - PSEUDO_DISRUPT_TOL_MS), **kw)
        self.assertTrue(ok, detail)
        ok, detail = m1_ok(*self._m1_inputs(run_end=774.0 - PSEUDO_DISRUPT_TOL_MS - 1), **kw)
        self.assertFalse(ok)
        self.assertFalse(detail["pseudo_not_before_teacher"])
        ok, _ = m1_ok(*self._m1_inputs(run_end=None, teacher_end=None), **kw)
        self.assertTrue(ok)
        ok, _ = m1_ok(*self._m1_inputs(run_end=790.0, teacher_end=None), **kw)
        self.assertFalse(ok)
        progress, ref, run_eps, ref_eps, _ = self._m1_inputs(run_end=790.0)
        ok, _ = m1_ok(progress, ref, run_eps, ref_eps, None, **kw)
        self.assertFalse(ok)

    @staticmethod
    def _val_eps(ends):
        """Full val suite rows; ends maps eval_seed -> s=0.8 disruption ms (None = survived)."""
        import pandas as pd

        rows = [{"target_mode": "table", "ip_scale": "", "start_ms": 700, "eval_seed": 0,
                 "max_steps": 200, "steps": 200, "survived": 1, "disrupt_ms": None,
                 "mae_ip_rel": 0.02, "shot": 14795}]
        for seed, end in ends.items():
            rows.append({"target_mode": "anchored_random", "ip_scale": 0.8, "start_ms": 700,
                         "eval_seed": seed, "max_steps": 500,
                         "steps": 500 if end is None else int(end - 700),
                         "survived": int(end is None), "disrupt_ms": end,
                         "mae_ip_rel": 0.05, "shot": 14795})
        return pd.DataFrame(rows)

    def test_cont_pseudo_paired_with_teacher_by_seed(self):
        import pandas as pd
        from projects.exl_50u.dina_control.stage_gate import continuation_ok

        progress = pd.DataFrame({"dina/per_step_clean": list(range(50, 60)),
                                 "dina/early_frac": [0.05] * 10})
        teacher = self._val_eps({0: 774.0, 1: 900.0})
        ok, detail = continuation_ok(progress, self._val_eps({0: 770.0, 1: 895.0}), teacher)
        self.assertTrue(ok, detail)
        ok, detail = continuation_ok(progress, self._val_eps({0: 770.0, 1: 880.0}), teacher)
        self.assertFalse(ok)
        self.assertFalse(detail["pseudo_not_before_teacher"])
        ok, _ = continuation_ok(progress, self._val_eps({0: 770.0, 1: 895.0}))
        self.assertFalse(ok)
        ok, _ = continuation_ok(progress, self._val_eps({0: None, 1: None}))
        self.assertTrue(ok)
        other_steps = teacher.assign(max_steps=200)
        ok, detail = continuation_ok(progress, self._val_eps({0: 770.0, 1: 895.0}), other_steps)
        self.assertFalse(ok)
        self.assertEqual(detail["pseudo_unmatched"], 2)

    def test_cont_score_not_decreasing_within_noise(self):
        import pandas as pd
        from projects.exl_50u.dina_control.stage_gate import score_not_decreasing

        prev = [55.0, 54.0, 53.0, 54.0, 54.0]  # mean 54.0, sample std 0.707
        ok, detail = score_not_decreasing(pd.Series([50.0] * 5 + prev + [53.4] * 5))
        self.assertTrue(ok, detail)
        self.assertAlmostEqual(detail["clean_tol"], 0.7071, places=3)
        ok, _ = score_not_decreasing(pd.Series([50.0] * 5 + prev + [53.2] * 5))
        self.assertFalse(ok)
        ok, _ = score_not_decreasing(pd.Series(prev + [60.0] * 4))
        self.assertFalse(ok)

    def test_m3_pseudo_vs_teacher(self):
        import pandas as pd
        from projects.exl_50u.dina_control.stage_gate import m3_ok

        progress = pd.DataFrame({
            "dina/curriculum_level": [0.75], "dina/curriculum_forced": [0],
            "dina/per_step_clean": [60.0],
            "info/learner/default_policy/learner_stats/vf_explained_var": [0.8],
            "info/learner/default_policy/learner_stats/entropy": [-2.0],
        })
        teacher = self._val_eps({0: 774.0, 1: 774.0})
        ok, detail = m3_ok(progress, self._val_eps({0: 780.0, 1: None}), teacher)
        self.assertTrue(ok, detail)
        ok, _ = m3_ok(progress, self._val_eps({0: 760.0, 1: None}), teacher)
        self.assertFalse(ok)
        ok, _ = m3_ok(progress, self._val_eps({0: 780.0, 1: None}))
        self.assertFalse(ok)

    def test_cont_cli_finds_teacher_beside_episodes(self):
        import tempfile
        from pathlib import Path

        import pandas as pd
        from projects.exl_50u.dina_control.stage_gate import TEACHER_FULL_VAL, main

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pd.DataFrame({"dina/per_step_clean": list(range(50, 60)),
                          "dina/early_frac": [0.05] * 10}).to_csv(tmp / "progress.csv", index=False)
            self._val_eps({0: 770.0, 1: 895.0}).to_csv(tmp / "cont_val.csv", index=False)
            argv = ["--stage", "cont", "--progress", str(tmp / "progress.csv"),
                    "--episodes", str(tmp / "cont_val.csv")]
            self.assertEqual(main(argv), 1)
            self._val_eps({0: 774.0, 1: 900.0}).to_csv(tmp / TEACHER_FULL_VAL, index=False)
            self.assertEqual(main(argv), 0)

    def test_r_max_from_surviving_rollouts(self):
        t = np.arange(0, 100, 1.0) + 700
        ip = 350 + 1.2 * (t - 700)
        ep = {"survived": True, "rows": [{"t": a, "ip_kA": b} for a, b in zip(t, ip)]}
        crash = {"survived": False, "rows": [{"t": a, "ip_kA": 350 + 9 * (a - 700)} for a in t]}
        self.assertAlmostEqual(freeze_r_max_from_rollouts([ep, crash]), 1.2, places=6)
        steep = {"survived": True, "rows": [{"t": a, "ip_kA": 350 + 3 * (a - 700)} for a in t]}
        self.assertEqual(freeze_r_max_from_rollouts([steep]), 1.5)
        self.assertEqual(freeze_r_max_from_rollouts([crash]), 1.3)


class TestBcStudent(unittest.TestCase):
    def test_student_matches_policy_layout(self):
        from projects.exl_50u.dina_control.bc_pretrain import student_model, train_student

        model = student_model(28)
        keys = set(model.state_dict())
        for key in ("_hidden_layers.0._model.0.weight", "_logits._model.0.weight",
                    "_append_free_log_std.log_std", "_value_branch._model.0.weight"):
            self.assertIn(key, keys)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 28)).astype(np.float32)
        y = np.tanh(x[:, :6] * 0.5).astype(np.float32)
        fit = train_student(model, x, y, np.ones(6, np.float32), epochs=40)
        self.assertGreater(fit["r2"], 0.8)


if __name__ == "__main__":
    unittest.main()
