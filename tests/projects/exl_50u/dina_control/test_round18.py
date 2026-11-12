"""Round 18: from iteration 500 the fast eval scores a four-checkpoint SWA.

Training is unchanged. These tests do not start plants and do not change the
early-stop window.
"""
import csv
import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import OFFSET_AMP, TRAIN_HORIZON_STEPS
from projects.exl_50u.dina_control.default_ray import LR_DROP_STEP, LR_END
from projects.exl_50u.dina_control.profiles import PROFILES
from projects.exl_50u.dina_control.rewards import (
    BIAS_CAP, BIAS_COEFF, BIAS_TAU_MS, SOFTPLUS, TERMINAL_SCHEDULE,
)
from projects.exl_50u.dina_control.selection import (
    E1_FACTOR, E1_PATIENCE, EARLY_STOP_STEPS, note_fast_eval,
)
from projects.exl_50u.dina_control.swa import (
    R17_BEST_E4_FINAL_TEXT, SWA_FROM_ITER, SWA_OFFSETS, SWA_SUBDIR,
    VERDICT_GO, VERDICT_RISK, VERDICT_STOP, average_weights, build_swa_checkpoint,
    e4_matches_reference, precheck_verdict, replay_note, swa_confirm_catalog,
    swa_dir, swa_member_iterations, swa_members,
)

R17_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r17-results/DINA_RAY/"
    "p20561r17_s0_31830909/eval_node/val_history.csv"
)


class _Policy:
    def __init__(self, weights, log):
        self._weights = {key: np.array(value, copy=True) for key, value in weights.items()}
        self.log = log

    def get_weights(self):
        return self._weights

    def set_weights(self, weights):
        self._weights = {key: np.array(value, copy=True) for key, value in weights.items()}
        self.log.append("set")

    def export_checkpoint(self, export_dir, *args, **kwargs):
        dest = Path(export_dir)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "policy_state.pkl").write_bytes(b"swa")
        np.savez(dest / "weights.npz", **self._weights)
        self.log.append(str(dest))


class TestSwaMembers(unittest.TestCase):
    def test_constants_and_window(self):
        self.assertEqual(SWA_FROM_ITER, 500)
        self.assertEqual(SWA_OFFSETS, (15, 10, 5, 0))
        self.assertEqual(SWA_SUBDIR, "swa")
        self.assertIsNone(swa_member_iterations(499))
        self.assertIsNone(swa_member_iterations(0))
        self.assertEqual(swa_member_iterations(500), (485, 490, 495, 500))
        self.assertEqual(swa_member_iterations(520), (505, 510, 515, 520))

    def test_missing_member_is_none(self):
        catalog = {485: "a", 490: "b", 495: "c", 500: "d"}
        self.assertEqual(swa_members(500, catalog), ("a", "b", "c", "d"))
        self.assertIsNone(swa_members(500, {485: "a", 490: "b", 500: "d"}))
        self.assertIsNone(swa_members(500, {485: "a", 490: "", 495: "c", 500: "d"}))
        self.assertIsNone(swa_members(480, catalog))

    def test_dir_name_is_not_a_checkpoint(self):
        path = swa_dir("/tmp/run", 500)
        self.assertEqual(path.name, "swa_iter000500")
        self.assertFalse(path.name.startswith("checkpoint_"))
        self.assertEqual(path.parts[-3:], ("eval_node", "swa", "swa_iter000500"))

    def test_confirm_catalog_swaps_complete_sets_only(self):
        raw = {
            485: "/raw/485",
            490: "/raw/490",
            495: "/raw/495",
            500: "/raw/500",
            510: "/raw/510",
        }
        swapped = swa_confirm_catalog(raw, "/tmp/run")
        self.assertEqual(swapped[485], "/raw/485")
        self.assertTrue(str(swapped[500]).endswith("swa_iter000500"))
        self.assertNotIn(510, swapped)


class TestAverageWeights(unittest.TestCase):
    def test_mean_order_and_dtype(self):
        first = {"w": np.array([1e16, 2.0], dtype=np.float32)}
        second = {"w": np.array([-1e16, 4.0], dtype=np.float32)}
        third = {"w": np.array([1.0, 6.0], dtype=np.float32)}
        averaged = average_weights([first, second, third])
        self.assertEqual(averaged["w"].dtype, np.float32)
        sequential = np.array(first["w"], dtype=np.float64)
        sequential += np.asarray(second["w"], dtype=np.float64)
        sequential += np.asarray(third["w"], dtype=np.float64)
        expect = (sequential / 3.0).astype(np.float32)
        self.assertTrue(np.array_equal(averaged["w"], expect))
        flipped = average_weights([first, third, second])["w"]
        self.assertFalse(np.array_equal(flipped, averaged["w"]))

    def test_single_member_is_bitwise_identical(self):
        weights = {"w": np.array([0.1, -2.5, 3.0], dtype=np.float32)}
        averaged = average_weights([weights])
        self.assertTrue(np.array_equal(averaged["w"], weights["w"]))

    def test_mismatch_raises(self):
        base = {"w": np.zeros(2, dtype=np.float32), "b": np.zeros(1, dtype=np.float32)}
        with self.assertRaises(ValueError):
            average_weights([base, {"b": np.zeros(1, dtype=np.float32)}])
        with self.assertRaises(ValueError):
            average_weights([base, {"w": np.zeros(3, dtype=np.float32),
                                    "b": np.zeros(1, dtype=np.float32)}])
        with self.assertRaises(ValueError):
            average_weights([base, {"w": np.zeros(2, dtype=np.float64),
                                    "b": np.zeros(1, dtype=np.float32)}])


class TestBuildCheckpoint(unittest.TestCase):
    def test_reuses_same_members_and_exports_last_policy(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            members = []
            log = []

            def load_policy(path):
                index = len(log)
                # The loader is called once per member. Record the policy directory.
                log.append(Path(path))
                value = np.array([float(index)], dtype=np.float32)
                return _Policy({"w": value}, log)

            for index in range(2):
                member = root / f"checkpoint_{index}"
                (member / "policies" / "default_policy").mkdir(parents=True)
                members.append(member)
            out = root / "swa_iter000500"
            built = build_swa_checkpoint(members, out, load_policy=load_policy)
            self.assertEqual(built, out)
            self.assertTrue((out / "policies" / "default_policy" / "policy_state.pkl").is_file())
            saved = json.loads((out / "swa_members.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, [str(path.resolve()) for path in members])
            calls_after_first = len([item for item in log if isinstance(item, Path)])
            self.assertEqual(calls_after_first, 2)
            again = build_swa_checkpoint(members, out, load_policy=load_policy)
            self.assertEqual(again, out)
            self.assertEqual(len([item for item in log if isinstance(item, Path)]), 2)
            other = root / "checkpoint_other"
            (other / "policies" / "default_policy").mkdir(parents=True)
            build_swa_checkpoint([members[0], other], out, load_policy=load_policy)
            self.assertEqual(len([item for item in log if isinstance(item, Path)]), 4)
            weights = np.load(out / "policies" / "default_policy" / "weights.npz")
            # Last member of the rebuild is index 3 in the load log's policies,
            # but set_weights stores the average. Two members, 0 and the new one.
            self.assertEqual(weights["w"].dtype, np.float32)


class TestFindCheckpointsSkipsSwa(unittest.TestCase):
    def test_eval_node_swa_is_not_listed(self):
        import tempfile

        from projects.exl_50u.dina_control.eval_watcher import find_checkpoints

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            real = run / "trial" / "checkpoint_000001"
            (real / "policies" / "default_policy").mkdir(parents=True)
            hidden = run / "eval_node" / "swa" / "checkpoint_000500"
            (hidden / "policies" / "default_policy").mkdir(parents=True)
            named = run / "eval_node" / "swa" / "swa_iter000500"
            (named / "policies" / "default_policy").mkdir(parents=True)
            (named / "rllib_checkpoint.json").write_text("{}", encoding="utf-8")
            found = find_checkpoints(run)
            self.assertEqual(found, [real])


class TestEvaluateUsesSwa(unittest.TestCase):
    def _alive(self, err=0.02):
        return [{
            "survive_full": 1, "e_bar": err, "p_dv_mean": 0.4,
            "rel_ip": err, "rel_rmin": err, "rel_rmax": err, "rel_kappa": err,
            "start_ms": 700, "fail_kind": "",
        } for _ in range(4)]

    def test_before_500_scores_the_raw_checkpoint(self):
        import tempfile

        from projects.exl_50u.dina_control import eval_watcher as watcher_mod

        calls = []

        def fake_suite(cfg, checkpoint, split="val", ports=None):
            calls.append((str(checkpoint), split))
            return self._alive()

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = run / "checkpoint_000095"
            (ckpt / "policies" / "default_policy").mkdir(parents=True)
            (run / "checkpoint_catalog.json").write_text(json.dumps({
                "checkpoint_000095": {"iteration": 480, "env_steps": 460800},
            }), encoding="utf-8")
            watcher = watcher_mod.Watcher(None, run, ["127.0.0.1:1"], run_suite=fake_suite)
            import projects.exl_50u.dina_control.evaluate_suite as suite
            original = suite.run_jobs
            suite.run_jobs = lambda *args, **kwargs: []
            try:
                summary = watcher.evaluate(ckpt, {"iteration": 480, "env_steps": 460800})
            finally:
                suite.run_jobs = original
            self.assertEqual(calls, [(str(ckpt), "fast")])
            self.assertEqual(summary["checkpoint"], str(ckpt))
            self.assertNotIn("swa_members", summary)
            self.assertEqual(watcher.state["done"], [str(ckpt)])

    def test_missing_members_do_not_mark_done(self):
        import tempfile

        from projects.exl_50u.dina_control import eval_watcher as watcher_mod

        calls = []

        def fake_suite(*args, **kwargs):
            calls.append(args)
            return self._alive()

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = run / "checkpoint_000099"
            (ckpt / "policies" / "default_policy").mkdir(parents=True)
            (run / "checkpoint_catalog.json").write_text(json.dumps({
                "checkpoint_000099": {"iteration": 500, "env_steps": 480000},
            }), encoding="utf-8")
            watcher = watcher_mod.Watcher(None, run, ["127.0.0.1:1"], run_suite=fake_suite)
            summary = watcher.evaluate(ckpt, {"iteration": 500, "env_steps": 480000})
            self.assertIsNone(summary)
            self.assertEqual(calls, [])
            self.assertFalse(watcher.state.get("done"))

    def test_from_500_scores_swa_and_keys_done_by_the_raw_path(self):
        import tempfile

        from projects.exl_50u.dina_control import eval_watcher as watcher_mod

        calls = []
        built = []

        def fake_suite(cfg, checkpoint, split="val", ports=None):
            calls.append((str(checkpoint), split))
            return self._alive(0.021)

        def fake_build(members, out_dir, load_policy=None):
            built.append([str(member) for member in members])
            dest = Path(out_dir)
            (dest / "policies" / "default_policy").mkdir(parents=True, exist_ok=True)
            return dest

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            catalog = {}
            paths = {}
            for iteration, name in (
                (485, "checkpoint_000096"),
                (490, "checkpoint_000097"),
                (495, "checkpoint_000098"),
                (500, "checkpoint_000099"),
            ):
                path = run / name
                (path / "policies" / "default_policy").mkdir(parents=True)
                catalog[name] = {"iteration": iteration, "env_steps": iteration * 960}
                paths[iteration] = path
            (run / "checkpoint_catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
            watcher = watcher_mod.Watcher(None, run, ["127.0.0.1:1"], run_suite=fake_suite)
            original_build = watcher_mod.build_swa_checkpoint
            watcher_mod.build_swa_checkpoint = fake_build
            import projects.exl_50u.dina_control.evaluate_suite as suite
            original_jobs = suite.run_jobs
            suite.run_jobs = lambda *args, **kwargs: []
            try:
                summary = watcher.evaluate(
                    paths[500], {"iteration": 500, "env_steps": 480000})
            finally:
                watcher_mod.build_swa_checkpoint = original_build
                suite.run_jobs = original_jobs
            swa = swa_dir(run, 500)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], (str(swa), "fast"))
            self.assertEqual(summary["checkpoint"], str(swa))
            self.assertEqual(summary["raw_checkpoint"], str(paths[500]))
            self.assertEqual(summary["swa_members"], [str(paths[item]) for item in (485, 490, 495, 500)])
            self.assertEqual(built, [summary["swa_members"]])
            self.assertEqual(watcher.state["done"], [str(paths[500])])
            self.assertEqual(watcher.state["fast_ran"], [str(paths[500])])
            self.assertEqual(watcher.state["control_done"], [str(paths[500])])
            self.assertAlmostEqual(watcher.fast_state["best_e4"], 0.021)
            history = list(csv.DictReader((run / "eval_node" / "val_history.csv").open()))
            self.assertEqual(history[0]["checkpoint"], str(swa))
            self.assertIn("checkpoint_000096", history[0]["swa_members"])
            self.assertIn("checkpoint_000099", history[0]["swa_members"])


class TestConfirmCatalog(unittest.TestCase):
    def test_confirm_reads_member_k_metadata(self):
        import tempfile

        from projects.exl_50u.dina_control import eval_watcher as watcher_mod

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            catalog = {}
            for iteration, name in (
                (485, "checkpoint_000096"),
                (490, "checkpoint_000097"),
                (495, "checkpoint_000098"),
                (500, "checkpoint_000099"),
                (510, "checkpoint_000101"),
            ):
                path = run / "trial" / name
                (path / "policies" / "default_policy").mkdir(parents=True)
                catalog[name] = {"iteration": iteration, "env_steps": iteration * 960}
            (run / "checkpoint_catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
            seen = {}

            def fake_select(rows, catalog_arg=None):
                seen["catalog"] = dict(catalog_arg or {})
                return [{
                    "checkpoint": catalog_arg[500],
                    "iteration": 0,
                    "env_steps": 0,
                    "e4": 0.02,
                    "n_alive": 4,
                    "n_total": 4,
                    "p_dv": 1.0,
                }]

            def fake_build(members, out_dir, load_policy=None):
                dest = Path(out_dir)
                (dest / "policies" / "default_policy").mkdir(parents=True, exist_ok=True)
                return dest

            def fake_jobs(cfg, jobs, ports=None):
                return [{
                    "checkpoint": job["checkpoint"],
                    "survive_full": 1,
                    "e_bar": 0.02,
                    "group": "table",
                    "target_mode": "table",
                    "rel_ip": 0.01,
                    "rel_rmin": 0.01,
                    "rel_rmax": 0.01,
                    "rel_kappa": 0.01,
                } for job in jobs]

            watcher = watcher_mod.Watcher(None, run, ["127.0.0.1:1"], run_suite=lambda *a, **k: [])
            original_select = watcher_mod.select_candidates
            original_build = watcher_mod.build_swa_checkpoint
            import projects.exl_50u.dina_control.evaluate_suite as suite
            original_jobs = suite.run_jobs
            watcher_mod.select_candidates = fake_select
            watcher_mod.build_swa_checkpoint = fake_build
            suite.run_jobs = fake_jobs
            try:
                picked = watcher.confirm(["127.0.0.1:1"])
            finally:
                watcher_mod.select_candidates = original_select
                watcher_mod.build_swa_checkpoint = original_build
                suite.run_jobs = original_jobs
            self.assertTrue(str(seen["catalog"][500]).endswith("swa_iter000500"))
            self.assertTrue(str(seen["catalog"][485]).endswith("checkpoint_000096"))
            self.assertNotIn(510, seen["catalog"])
            self.assertEqual(int(picked["iteration"]), 500)
            self.assertEqual(int(picked["env_steps"]), 480000)
            best = json.loads((run / "best.json").read_text(encoding="utf-8"))
            self.assertEqual(best["iteration"], 500)
            self.assertEqual(best["env_steps"], 480000)
            shutil.rmtree(run / "best", ignore_errors=True)


class TestPlots(unittest.TestCase):
    def test_fast_figures_include_07_without_a_real_four_of_four(self):
        import tempfile

        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            row = {
                "env_steps": "19200", "return_mean": "1", "percent_reward": "1",
                "bias_pen_mean": "0", "entropy": "-1", "kl": "0.01", "cur_kl_coeff": "0.2",
                "disrupt_rate": "0", "coil_limit_rate": "0", "plant_error_rate": "0",
                "fail_rate": "0",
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
            written = {Path(path).name for path in plots.plot_zh(run)}
            for name in plots.FAST_EVAL_FIGURES:
                self.assertIn(name, written)
            self.assertTrue((run / "figures_zh" / "07_rel_error_val.png").stat().st_size > 0)
            self.assertEqual(
                plots.REWARD_TITLE,
                "r18 = r17 + 第 500 轮起快验评 SWA（训练与 r17 相同）",
            )
            self.assertEqual(
                plots.E4_LEGEND,
                "ē4（4/4，第 500 轮起为 SWA 四检查点平均）",
            )

    def test_hollow_circles_from_500_and_partial_mean_is_not_e4(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        rows = [
            {"env_steps": "460800", "iteration": "480", "n_alive": "4", "n_total": "4",
             "e4": "0.026", "rel_ip": "0.02", "rel_rmin": "0.02",
             "rel_rmax": "0.02", "rel_kappa": "0.02", "best_e4": "0.026",
             "best_iteration": "480"},
            {"env_steps": "480000", "iteration": "500", "n_alive": "4", "n_total": "4",
             "e4": "0.024", "rel_ip": "0.02", "rel_rmin": "0.02",
             "rel_rmax": "0.02", "rel_kappa": "0.02", "best_e4": "0.024",
             "best_iteration": "500"},
            {"env_steps": "499200", "iteration": "520", "n_alive": "3", "n_total": "4",
             "e4": "0.99", "rel_ip": "0.99", "rel_rmin": "0.99",
             "rel_rmax": "0.99", "rel_kappa": "0.99"},
        ]
        fig, axes = plt.subplots(2, 1)
        try:
            plots._draw_fast_eval(axes, rows)
            axes[0].legend()
            labels = [text.get_text() for text in axes[0].get_legend().get_texts()]
            self.assertIn(plots.E4_LEGEND, labels)
            self.assertIn("非 4/4", labels)
            self.assertNotIn("误差", labels)
            ys = []
            hollow = []
            for line in axes[0].lines:
                y = np.asarray(line.get_ydata(), dtype=float)
                ys.append(y)
                face = line.get_markerfacecolor()
                if face == "none" or face == (0, 0, 0, 0):
                    hollow.append(y)
            flat = np.concatenate(ys) if ys else np.array([])
            self.assertNotIn(0.99, np.round(flat, 5))
            self.assertTrue(any(np.any(np.isclose(y, 0.024)) for y in hollow))
            self.assertTrue(any(np.any(np.isclose(y, 0.0)) for y in ys))
            marks = [np.asarray(line.get_xdata(), dtype=float) for line in axes[0].lines]
            self.assertTrue(any(np.all(np.isclose(x, 480.0)) for x in marks if x.size))
        finally:
            plt.close(fig)


class TestVerdict(unittest.TestCase):
    def test_three_outcomes(self):
        self.assertEqual(precheck_verdict({"rule": "", "e1_streak": 4}), VERDICT_GO)
        self.assertEqual(precheck_verdict({"rule": "", "e1_streak": 0}), VERDICT_GO)
        self.assertEqual(precheck_verdict({"rule": "", "e1_streak": 5}), VERDICT_RISK)
        self.assertEqual(precheck_verdict({"rule": "E1", "e1_streak": 6}), VERDICT_STOP)
        self.assertEqual(precheck_verdict({"rule": "E3", "e1_streak": 1}), VERDICT_STOP)
        self.assertTrue(e4_matches_reference(0.02544224305393328))
        self.assertFalse(e4_matches_reference(0.025443))
        self.assertEqual(R17_BEST_E4_FINAL_TEXT, "0.025442")

    def test_replay_matches_r17_through_480_then_applies_the_table(self):
        if not R17_HISTORY.is_file():
            self.skipTest(str(R17_HISTORY))
        history = list(csv.DictReader(R17_HISTORY.open(encoding="utf-8")))
        at_480 = replay_note(history, [])
        self.assertEqual(at_480["rule"], "")
        self.assertEqual(at_480["e1_streak"], 0)
        self.assertEqual(at_480["best_iteration"], 480)
        self.assertAlmostEqual(at_480["best_e4"], 0.025598194714072157, places=12)

        def row(iteration, e4, alive=4, disrupt=0):
            return {
                "iteration": iteration,
                "env_steps": iteration * 960,
                "e4": e4,
                "n_alive": alive,
                "n_total": 4,
                "n_disrupt": disrupt,
            }

        improved = replay_note(history, [
            row(500, 0.027),
            row(520, 0.024),
            row(540, 0.027),
            row(560, 0.027),
            row(580, 0.027),
            row(600, 0.027),
        ])
        self.assertEqual(improved["rule"], "")
        self.assertLessEqual(int(improved["e1_streak"]), 4)
        self.assertEqual(improved["verdict"], VERDICT_GO)
        self.assertEqual(improved["best_iteration"], 520)

        only_500 = replay_note(history, [
            row(500, 0.024),
            row(520, 0.027),
            row(540, 0.027),
            row(560, 0.027),
            row(580, 0.027),
            row(600, 0.027),
        ])
        self.assertEqual(only_500["rule"], "")
        self.assertEqual(only_500["e1_streak"], 5)
        self.assertEqual(only_500["best_iteration"], 500)
        self.assertEqual(only_500["verdict"], VERDICT_RISK)

        stopped = replay_note(history, [row(500 + 20 * i, 0.027) for i in range(6)])
        self.assertEqual(stopped["rule"], "E1")
        self.assertEqual(stopped["verdict"], VERDICT_STOP)

        # A later 2% improvement is what the risk case still needs at iteration 620.
        state = note_fast_eval(
            {"best_e4": only_500["best_e4"], "best_iteration": 500,
             "e1_streak": 5, "e3_streak": 0, "rule": ""},
            env_steps=620 * 960, iteration=620, e4=0.98 * only_500["best_e4"] - 1e-6,
            n_alive=4,
        )
        self.assertEqual(state["e1_streak"], 0)
        self.assertEqual(state["rule"], "")


class TestUnchangedTraining(unittest.TestCase):
    def test_hard_constraints_stay(self):
        self.assertEqual(E1_FACTOR, 0.98)
        self.assertEqual(E1_PATIENCE, 6)
        self.assertEqual(EARLY_STOP_STEPS, 200_000)
        self.assertEqual(LR_DROP_STEP, 460_800)
        self.assertEqual(LR_END, 3.0e-5)
        self.assertEqual(PROFILES["full"]["num_iters"], 625)
        self.assertEqual(TRAIN_HORIZON_STEPS, 200)
        self.assertEqual(tuple(SOFTPLUS[0]["bad"] for _ in range(1)), (0.050,))
        self.assertTrue(all(item["bad"] == 0.050 for item in SOFTPLUS))
        self.assertEqual(BIAS_COEFF, (2.0, 4.0, 4.0))
        self.assertEqual(BIAS_TAU_MS, 30.0)
        self.assertEqual(BIAS_CAP, 2.0)
        self.assertEqual(TERMINAL_SCHEDULE, (-600.0, -3000.0))
        self.assertEqual(OFFSET_AMP, (0.25, 0.40))

    def test_supervisor_names_round_18(self):
        from projects.exl_50u.dina_control.supervise_20561 import (
            EVAL_SESSION, MAIL_ROUND, R16_BEST_E4, R17_BEST_E4, R17_BEST_E4_FINAL,
            ROOT_DEFAULT, RUN_TAG, TRAIN_SESSION, _round18,
        )

        self.assertEqual(str(ROOT_DEFAULT), "/home/nkuai/data/workarea/dina-20561-r18-results")
        self.assertEqual(TRAIN_SESSION, "dina-20561-r18-train")
        self.assertEqual(EVAL_SESSION, "dina-20561-r18-eval")
        self.assertEqual(RUN_TAG, "p20561r18")
        self.assertEqual(MAIL_ROUND, "20561 方案第 18 轮")
        self.assertEqual(R17_BEST_E4_FINAL, 0.025442)
        self.assertEqual(R16_BEST_E4, 0.0347)
        self.assertAlmostEqual(R17_BEST_E4, 0.025598194714072157)
        text = _round18({
            "best_e4": 0.02544224305393328,
            "diag_rows": [{"env_steps": "480000", "lr": "3e-5", "vf_loss": "1", "fail_rate": "0.1"}],
        }, None)
        self.assertIn("第 18 轮监督", text)
        self.assertIn("SWA", text)
        self.assertIn("尚未低于 0.025442", text)
        self.assertIn("学习率 3e-5", text)


if __name__ == "__main__":
    unittest.main()
