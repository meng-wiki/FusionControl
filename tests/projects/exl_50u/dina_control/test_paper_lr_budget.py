"""Learning rate is a proportion of budget B. B = 600_000 matches r19 at every step."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from projects.exl_50u.dina_control.curriculum import SCHEDULE_END_STEPS
from projects.exl_50u.dina_control.default_ray import (
    budget_of_run,
    budget_steps,
    decay_start_step,
    drop_step,
    iters_for_budget,
    lr_budget_record,
    lr_for_step,
    ramp1_steps_for,
    schedule_horizon,
)
from projects.exl_50u.dina_control.selection import EARLY_STOP_STEPS


def _r19(step, d, *, base=3.0e-4, mid=1.0e-4, end=3.0e-5) -> float:
    """The r19 formula, frozen here so the proportional schedule can be checked."""
    if d is None:
        return float(base)
    step = float(step)
    if step >= 460_800:
        return float(end)
    origin = float(d)
    if not (origin == origin) or step <= origin:
        return float(base)
    ramp1_end = origin + 120_000.0
    budget = 600_000.0
    if ramp1_end >= budget:
        capped = min(step, budget)
        alpha = (capped - origin) / 120_000.0
        return float(base + alpha * (float(mid) - float(base)))
    if step < ramp1_end:
        alpha = (step - origin) / 120_000.0
        return float(base + alpha * (float(mid) - float(base)))
    if step >= budget:
        return float(end)
    alpha = (step - ramp1_end) / (budget - ramp1_end)
    return float(float(mid) + alpha * (float(end) - float(mid)))


class TestBudgetProportions(unittest.TestCase):
    def test_default_budget_matches_r19_at_every_step(self):
        self.assertEqual(budget_steps(), 600_000)
        self.assertEqual(decay_start_step(), 260_000)
        self.assertEqual(ramp1_steps_for(), 120_000)
        self.assertEqual(drop_step(), 460_800)
        self.assertEqual(schedule_horizon(), 600_000)
        self.assertEqual(SCHEDULE_END_STEPS, 280_000)
        self.assertEqual(EARLY_STOP_STEPS, 200_000)
        for origin in (None, 250_000, 260_000, 500_000):
            for step in range(0, 1_002_000 + 1):
                self.assertAlmostEqual(
                    lr_for_step(step, origin), _r19(step, origin), places=12,
                    msg=f"step {step} d {origin}")

    def test_double_budget_stretches_the_same_fractions(self):
        budget = 1_200_000
        self.assertEqual(ramp1_steps_for(budget), 240_000)
        self.assertEqual(decay_start_step(budget), 520_000)
        self.assertEqual(drop_step(budget), 921_600)
        self.assertEqual(schedule_horizon(budget), budget)
        origin = decay_start_step(budget)
        self.assertAlmostEqual(lr_for_step(0, origin, budget=budget), 3.0e-4)
        self.assertAlmostEqual(lr_for_step(origin, origin, budget=budget), 3.0e-4)
        midpoint = origin + ramp1_steps_for(budget) // 2
        self.assertAlmostEqual(lr_for_step(midpoint, origin, budget=budget), 2.0e-4)
        ramp_end = origin + ramp1_steps_for(budget)
        self.assertAlmostEqual(lr_for_step(ramp_end, origin, budget=budget), 1.0e-4)
        before = lr_for_step(drop_step(budget) - 1, origin, budget=budget)
        self.assertGreater(before, 3.0e-5)
        self.assertLess(before, 1.0e-4)
        self.assertAlmostEqual(lr_for_step(drop_step(budget), origin, budget=budget), 3.0e-5)
        self.assertAlmostEqual(lr_for_step(budget, origin, budget=budget), 3.0e-5)
        self.assertAlmostEqual(lr_for_step(budget, None, budget=budget), 3.0e-4)

    def test_run_meta_records_the_budget_and_proportions(self):
        from projects.exl_50u.dina_control.profiles import build_config

        saved = os.environ.get("DINA_BUDGET_STEPS")
        os.environ.pop("DINA_BUDGET_STEPS", None)
        try:
            record = lr_budget_record()
            self.assertEqual(record["B"], 600_000)
            self.assertAlmostEqual(record["frac_ramp1"], 0.20)
            self.assertAlmostEqual(record["frac_decay"], 13 / 30)
            self.assertAlmostEqual(record["frac_drop"], 0.768)
            self.assertEqual(record["frac_end"], 1.0)
            self.assertEqual(record["caps_exempt"], record["drop_step"])
            self.assertEqual(record["decay_start"], 260_000)
            wide = lr_budget_record(1_200_000)
            self.assertEqual(wide["B"], 1_200_000)
            self.assertEqual(wide["decay_start"], 520_000)
            self.assertEqual(wide["drop_step"], 921_600)
            self.assertEqual(wide["caps_exempt"], 921_600)
            import json
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(
                    profile="smoke-surrogate", seed=0, run_tag="budget",
                    start_plants=False, record=True,
                )
                meta = json.loads((Path(cfg.run_dir) / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["lr_budget"]["B"], 600_000)
            self.assertEqual(meta["lr_budget"]["frac_decay_exact"], "13/30")
            self.assertEqual(meta["lr_budget"]["frac_drop_exact"], "96/125")
            self.assertEqual(meta["schedule"]["end_steps"], 280_000)
        finally:
            if saved is None:
                os.environ.pop("DINA_BUDGET_STEPS", None)
            else:
                os.environ["DINA_BUDGET_STEPS"] = saved

    def test_schedule_sources_do_not_keep_absolute_breakpoints(self):
        root = Path(__file__).resolve().parents[4] / "projects" / "exl_50u" / "dina_control"
        for name in ("default_ray.py", "profiles.py", "train_callback.py",
                     "supervise_20561.py"):
            text = (root / name).read_text(encoding="utf-8")
            for token in ("460800", "460_800", "600000", "600_000"):
                self.assertNotIn(token, text, f"{name} still contains {token}")


class TestBudgetItersAndReaders(unittest.TestCase):
    def test_iterations_come_from_the_budget_and_a_mismatch_raises(self):
        self.assertEqual(iters_for_budget(600_000), 625)
        self.assertEqual(iters_for_budget(1_200_000), 1250)
        with self.assertRaises(ValueError):
            iters_for_budget(600_001)
        from projects.exl_50u.dina_control.profiles import build_config

        saved = {key: os.environ.get(key) for key in (
            "DINA_BUDGET_STEPS", "DINA_NUM_ITERS", "DINA_RESULTS_DIR", "DINA_TRAIN_BATCH",
            "DINA_E1_FROM_ITERATION",
        )}
        try:
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ.pop("DINA_E1_FROM_ITERATION", None)
            os.environ["DINA_TRAIN_BATCH"] = "960"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="b600",
                                   start_plants=False, record=True)
                self.assertEqual(int(cfg.trainer.num_iters), 625)
            os.environ["DINA_BUDGET_STEPS"] = "1200000"
            os.environ["DINA_E1_FROM_ITERATION"] = "980"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="b1200",
                                   start_plants=False, record=True)
                self.assertEqual(int(cfg.trainer.num_iters), 1250)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError):
                    build_config(profile="full", seed=0, run_tag="mismatch",
                                 start_plants=False, record=False, num_iters=625)
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ["DINA_NUM_ITERS"] = "1250"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError):
                    build_config(profile="full", seed=0, run_tag="envmismatch",
                                 start_plants=False, record=False)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_supervisor_reads_the_recorded_budget_not_the_environment(self):
        from projects.exl_50u.dina_control.supervise_20561 import _classify_stop, _round12, _round19

        saved = os.environ.get("DINA_BUDGET_STEPS")
        os.environ["DINA_BUDGET_STEPS"] = "600000"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                (run / "run_meta.json").write_text(json.dumps({
                    "lr_budget": {"B": 1_200_000},
                }), encoding="utf-8")
                (run / "schedule.json").write_text(
                    json.dumps({"lr_decay_start": 520_000}), encoding="utf-8")
                self.assertEqual(budget_of_run(run), 1_200_000)
                self.assertEqual(drop_step(budget_of_run(run)), 921_600)
                self.assertNotIn("不是", _round12({}, run))
                (run / "schedule.json").write_text(
                    json.dumps({"lr_decay_start": 260_000}), encoding="utf-8")
                self.assertIn("不是 520000", _round12({}, run))
                early = _round19({
                    "diag_rows": [{"env_steps": "500000", "lr": "2.3e-4",
                                   "vf_loss": "1", "fail_rate": "0.1"}],
                }, run)
                self.assertNotIn("应为 3e-5", early)
                late = _round19({
                    "diag_rows": [{"env_steps": "921600", "lr": "1e-4",
                                   "vf_loss": "1", "fail_rate": "0.1"}],
                }, run)
                self.assertIn("921600 步后应为 3e-5", late)
                progress = run / "progress.csv"
                progress.write_text("training_iteration\n1250\n", encoding="utf-8")
                kind, detail = _classify_stop(run, run, progress)
                self.assertEqual(kind, "正常结束")
                self.assertIn("1250", detail)
                (run / "run_meta.json").unlink()
                kind, _detail = _classify_stop(run, run, progress)
                self.assertEqual(kind, "进程退出")
                progress.write_text("training_iteration\n625\n", encoding="utf-8")
                kind, detail = _classify_stop(run, run, progress)
                self.assertEqual(kind, "正常结束")
                self.assertIn("625", detail)
        finally:
            if saved is None:
                os.environ.pop("DINA_BUDGET_STEPS", None)
            else:
                os.environ["DINA_BUDGET_STEPS"] = saved

    def test_r16_reference_stays_put_when_the_budget_changes(self):
        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        saved = os.environ.get("DINA_BUDGET_STEPS")
        os.environ["DINA_BUDGET_STEPS"] = "1200000"
        try:
            self.assertAlmostEqual(plots._lr_r16(260_000), 3.0e-4)
            self.assertAlmostEqual(plots._lr_r16(320_000), 2.0e-4)
            self.assertAlmostEqual(plots._lr_r16(380_000), 1.0e-4)
            self.assertAlmostEqual(plots._lr_r16(600_000), 3.0e-5)
            self.assertNotAlmostEqual(plots._lr_r16(520_000), 3.0e-4, places=4)
            with tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                (run / "run_meta.json").write_text(json.dumps({
                    "lr_budget": {"B": 1_200_000},
                }), encoding="utf-8")
                token = plots._PLOT_BUDGET.set(budget_of_run(run))
                try:
                    import matplotlib.pyplot as plt
                    _fig, ax = plt.subplots()
                    plots._drop_mark(ax)
                    labels = [text.get_text() for text in ax.texts]
                    plt.close(_fig)
                finally:
                    plots._PLOT_BUDGET.reset(token)
                self.assertIn("92.16 万", labels)
                _fig, ax = plt.subplots()
                plots._drop_mark(ax)
                fallback = [text.get_text() for text in ax.texts]
                plt.close(_fig)
                self.assertIn("46.08 万", fallback)
        finally:
            if saved is None:
                os.environ.pop("DINA_BUDGET_STEPS", None)
            else:
                os.environ["DINA_BUDGET_STEPS"] = saved

    def test_recorded_e1_still_lets_a_later_e3_write_stop(self):
        from projects.exl_50u.dina_control.eval_watcher import Watcher

        def episode(e_bar, dead: bool) -> dict:
            if dead:
                return {"survive_full": 0, "e_bar": "nan", "fail_kind": "", "p_dv_mean": 1.0}
            return {
                "survive_full": 1, "e_bar": e_bar, "p_dv_mean": 1.0,
                "rel_ip": e_bar, "rel_rmin": e_bar, "rel_rmax": e_bar, "rel_kappa": e_bar,
            }

        def suite_for(dead_count):
            def fake_suite(_cfg, _checkpoint, split="fast", ports=None):
                e_bar = 0.02 if dead_count == 0 and split == "fast" else 0.04
                return [episode(e_bar, index < dead_count) for index in range(5)]
            return fake_suite

        plan = [(220, 0), (240, 0), (260, 0), (280, 0), (300, 0), (320, 0), (340, 0),
                (380, 2), (400, 2)]

        def drive(record_only: bool) -> tuple[str, list[str]]:
            saved = os.environ.get("DINA_E1_RECORD_ONLY")
            if record_only:
                os.environ["DINA_E1_RECORD_ONLY"] = "1"
            else:
                os.environ.pop("DINA_E1_RECORD_ONLY", None)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    run = Path(tmp)
                    rules = []
                    for index, (iteration, dead) in enumerate(plan):
                        watcher = Watcher(None, run, [], run_suite=suite_for(dead))
                        watcher._record_ext = lambda *_a, **_k: None
                        watcher._refresh_figures = lambda *_a, **_k: None
                        watcher._try_control = lambda *_a, **_k: None
                        checkpoint = run / "trial" / f"checkpoint_{index:06d}"
                        summary = watcher.evaluate(
                            checkpoint, {"iteration": iteration, "env_steps": iteration * 960})
                        rules.append(str(summary["rule"]))
                        stop = run / "STOP"
                        if not record_only and stop.is_file():
                            break
                    text = (run / "STOP").read_text(encoding="utf-8") if (run / "STOP").is_file() else ""
                    history = (run / "eval_node" / "val_history.csv").read_text(encoding="utf-8")
                    return text, rules, history
            finally:
                if saved is None:
                    os.environ.pop("DINA_E1_RECORD_ONLY", None)
                else:
                    os.environ["DINA_E1_RECORD_ONLY"] = saved

        plain, plain_rules, _plain_history = drive(False)
        self.assertTrue(plain.startswith("E1"))
        self.assertEqual(plain_rules[-1], "E1")
        recorded, recorded_rules, history = drive(True)
        self.assertTrue(recorded.startswith("E3"))
        self.assertIn("E1", recorded_rules)
        self.assertEqual(recorded_rules[-1], "E3")
        self.assertIn("E1", history)

    def test_e1_switch_is_read_by_the_watcher_not_train(self):
        root = Path(__file__).resolve().parents[4] / "projects" / "exl_50u" / "dina_control"
        self.assertNotIn("DINA_E1_RECORD_ONLY", (root / "train.py").read_text(encoding="utf-8"))
        watcher = (root / "eval_watcher.py").read_text(encoding="utf-8")
        self.assertIn("DINA_E1_RECORD_ONLY", watcher)
        self.assertIn("本评估进程", watcher)

    def test_e1_switch_records_without_stop_and_e3_still_stops(self):
        from projects.exl_50u.dina_control.eval_watcher import Watcher

        summary = {
            "rule": "E1", "iteration": 400, "env_steps": 384000, "e4": 0.03,
            "best_e4": 0.03, "best_iteration": 200, "e1_streak": 6, "e3_streak": 0,
            "n_alive": 5,
        }
        saved = os.environ.get("DINA_E1_RECORD_ONLY")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                watcher = Watcher(None, run, [])
                os.environ.pop("DINA_E1_RECORD_ONLY", None)
                watcher._maybe_stop(summary)
                self.assertTrue((run / "STOP").is_file())
                self.assertTrue((run / "STOP").read_text(encoding="utf-8").startswith("E1"))
                (run / "STOP").unlink()
                os.environ["DINA_E1_RECORD_ONLY"] = "1"
                watcher._maybe_stop(summary)
                self.assertFalse((run / "STOP").exists())
                watcher._maybe_stop(dict(summary, rule="E3", e3_streak=2))
                text = (run / "STOP").read_text(encoding="utf-8")
                self.assertTrue(text.startswith("E3"))
        finally:
            if saved is None:
                os.environ.pop("DINA_E1_RECORD_ONLY", None)
            else:
                os.environ["DINA_E1_RECORD_ONLY"] = saved

    def test_full_profile_rejects_a_missing_or_wrong_train_batch(self):
        from projects.exl_50u.dina_control.profiles import build_config

        saved = {key: os.environ.get(key) for key in (
            "DINA_TRAIN_BATCH", "DINA_BUDGET_STEPS", "DINA_NUM_ITERS", "DINA_RESULTS_DIR",
        )}
        try:
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ.pop("DINA_TRAIN_BATCH", None)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError) as missing:
                    build_config(profile="full", seed=0, run_tag="nobatch",
                                 start_plants=False, record=False)
                self.assertIn("960", str(missing.exception))
                self.assertIn("6000", str(missing.exception))
            os.environ["DINA_TRAIN_BATCH"] = "6000"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError) as wrong:
                    build_config(profile="full", seed=0, run_tag="bigbatch",
                                 start_plants=False, record=False)
                self.assertIn("960", str(wrong.exception))
                self.assertIn("6000", str(wrong.exception))
            os.environ["DINA_TRAIN_BATCH"] = "960"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="batch960",
                                   start_plants=False, record=False)
                self.assertEqual(int(cfg.trainer.training.train_batch_size), 960)
                self.assertEqual(int(cfg.trainer.num_iters), 625)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class TestFormalPlantsAndE1Gate(unittest.TestCase):
    def _saved(self):
        keys = (
            "DINA_NUM_PLANTS", "DINA_TRAIN_BATCH", "DINA_BUDGET_STEPS",
            "DINA_NUM_ITERS", "DINA_RESULTS_DIR", "DINA_E1_FROM_ITERATION",
            "DINA_NUM_ENV_RUNNERS", "DINA_PLANT_ENDPOINTS",
            "DINA_CHECKPOINT_FREQUENCY",
        )
        return {key: os.environ.get(key) for key in keys}

    def _restore(self, saved):
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_full_profile_defaults_to_32_plants_and_30_ray_slots(self):
        from projects.exl_50u.dina_control.default_ray import (
            formal_plant_count, ray_cpu_slots,
        )
        from projects.exl_50u.dina_control.profiles import build_config

        saved = self._saved()
        try:
            os.environ.pop("DINA_NUM_PLANTS", None)
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ.pop("DINA_NUM_ENV_RUNNERS", None)
            os.environ.pop("DINA_PLANT_ENDPOINTS", None)
            os.environ["DINA_TRAIN_BATCH"] = "960"
            self.assertEqual(formal_plant_count(), 32)
            self.assertEqual(ray_cpu_slots(32), 30)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="plants32",
                                   start_plants=False, record=False)
            runners = cfg.trainer.env_runners
            self.assertEqual(int(runners.num_env_runners), 30)
            self.assertEqual(int(runners.num_cpus_per_env_runner), 1)
            self.assertEqual(
                int(runners.num_env_runners) * int(runners.num_cpus_per_env_runner),
                ray_cpu_slots(32))
        finally:
            self._restore(saved)

    def test_dina_num_plants_fills_128_cores_and_overrides_explicit_32(self):
        from projects.exl_50u.dina_control.default_ray import ray_cpu_slots
        from projects.exl_50u.dina_control.profiles import build_config

        saved = self._saved()
        try:
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ.pop("DINA_NUM_ENV_RUNNERS", None)
            os.environ.pop("DINA_PLANT_ENDPOINTS", None)
            os.environ["DINA_TRAIN_BATCH"] = "960"
            os.environ["DINA_NUM_PLANTS"] = "128"
            self.assertEqual(ray_cpu_slots(128), 126)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="plants128",
                                   start_plants=False, record=False, num_plants=32)
            runners = cfg.trainer.env_runners
            self.assertEqual(int(runners.num_env_runners), 126)
            self.assertEqual(int(runners.num_cpus_per_env_runner), 1)
            self.assertEqual(
                int(runners.num_env_runners) * int(runners.num_cpus_per_env_runner),
                126)
            os.environ["DINA_NUM_PLANTS"] = "1"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError) as caught:
                    build_config(profile="full", seed=0, run_tag="plants1",
                                 start_plants=False, record=False)
            self.assertIn("至少为 2", str(caught.exception))
        finally:
            self._restore(saved)

    def test_budget_1200k_requires_e1_from_iteration_980(self):
        from projects.exl_50u.dina_control.profiles import build_config
        from projects.exl_50u.dina_control.selection import note_fast_eval

        saved = self._saved()
        try:
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ["DINA_TRAIN_BATCH"] = "960"
            os.environ["DINA_BUDGET_STEPS"] = "1200000"
            os.environ.pop("DINA_E1_FROM_ITERATION", None)
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError) as missing:
                    build_config(profile="full", seed=0, run_tag="noe1",
                                 start_plants=False, record=False)
            self.assertIn("980", str(missing.exception))
            os.environ["DINA_E1_FROM_ITERATION"] = "960"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError):
                    build_config(profile="full", seed=0, run_tag="earlye1",
                                 start_plants=False, record=False)
            os.environ["DINA_E1_FROM_ITERATION"] = "980"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="e1980",
                                   start_plants=False, record=False)
            self.assertEqual(int(cfg.trainer.num_iters), 1250)

            state = note_fast_eval(
                None, env_steps=20 * 960, iteration=20, e4=0.05,
                n_alive=5, n_total=5)
            self.assertEqual(state["best_e4"], 0.05)
            self.assertEqual(state["e1_streak"], 0)
            for iteration in range(40, 961, 20):
                state = note_fast_eval(
                    state, env_steps=iteration * 960, iteration=iteration,
                    e4=0.04 if iteration == 960 else 0.05,
                    n_alive=5, n_total=5)
                self.assertEqual(state["e1_streak"], 0, iteration)
                self.assertNotEqual(state["rule"], "E1")
            self.assertEqual(state["best_e4"], 0.04)
            self.assertEqual(state["best_iteration"], 960)
            state = note_fast_eval(
                state, env_steps=980 * 960, iteration=980, e4=0.04,
                n_alive=5, n_total=5)
            self.assertEqual(state["e1_streak"], 1)
            self.assertEqual(state["best_e4"], 0.04)
        finally:
            self._restore(saved)

    def test_unset_e1_from_iteration_keeps_the_200k_step_gate(self):
        from projects.exl_50u.dina_control.selection import note_fast_eval

        saved = os.environ.get("DINA_E1_FROM_ITERATION")
        os.environ.pop("DINA_E1_FROM_ITERATION", None)
        try:
            state = note_fast_eval(
                None, env_steps=1_000, iteration=20, e4=0.05,
                n_alive=5, n_total=5)
            self.assertEqual(state["e1_streak"], 0)
            state = note_fast_eval(
                state, env_steps=200_000, iteration=220, e4=0.05,
                n_alive=5, n_total=5)
            self.assertEqual(state["e1_streak"], 1)
            self.assertEqual(EARLY_STOP_STEPS, 200_000)
        finally:
            if saved is None:
                os.environ.pop("DINA_E1_FROM_ITERATION", None)
            else:
                os.environ["DINA_E1_FROM_ITERATION"] = saved

    def test_checkpoint_every_100_keeps_the_final_copy(self):
        from projects.exl_50u.dina_control.profiles import build_config

        saved = self._saved()
        try:
            os.environ.pop("DINA_BUDGET_STEPS", None)
            os.environ.pop("DINA_NUM_ITERS", None)
            os.environ.pop("DINA_E1_FROM_ITERATION", None)
            os.environ.pop("DINA_CHECKPOINT_FREQUENCY", None)
            os.environ["DINA_TRAIN_BATCH"] = "960"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="ckpt5",
                                   start_plants=False, record=False)
            self.assertEqual(int(cfg.trainer.checkpoint.checkpoint_frequency), 5)
            os.environ["DINA_CHECKPOINT_FREQUENCY"] = "100"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                cfg = build_config(profile="full", seed=0, run_tag="ckpt100",
                                   start_plants=False, record=False)
            self.assertEqual(int(cfg.trainer.checkpoint.checkpoint_frequency), 100)
            self.assertIsNone(cfg.trainer.checkpoint.num_to_keep)
            self.assertTrue(bool(cfg.trainer.checkpoint.checkpoint_at_end))
            os.environ["DINA_CHECKPOINT_FREQUENCY"] = "0"
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                with self.assertRaises(ValueError):
                    build_config(profile="full", seed=0, run_tag="ckpt0",
                                 start_plants=False, record=False)
        finally:
            self._restore(saved)


if __name__ == "__main__":
    unittest.main()
