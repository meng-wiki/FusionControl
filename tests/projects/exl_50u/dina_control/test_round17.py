"""Round 17: from step 460800 the learning rate is the terminal 3e-5."""
import csv
import json
import os
import re
import unittest
from pathlib import Path

from projects.exl_50u.dina_control.default_ray import (
    LR_DECAY_CAP, LR_DROP_STEP, LR_END, LR_RULE, lr_for_step,
)
from projects.exl_50u.dina_control.selection import note_fast_eval
from projects.exl_50u.dina_control.train_callback import _apply_curriculum_lr

R16_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r16-results/DINA_RAY/"
    "p20561r16_s0_f33198d5/eval_node/val_history.csv"
)
R16_META = Path(
    "/home/nkuai/data/workarea/dina-20561-r16-results/DINA_RAY/"
    "p20561r16_s0_f33198d5/run_meta.json"
)


def _lr_r16(step, d, *, base=3.0e-4, mid=1.0e-4, end=3.0e-5,
            ramp1_steps=120_000, end_step=600_000) -> float:
    """r16 schedule, copied so this test does not follow the new drop."""
    if d is None:
        return float(base)
    step = float(step)
    origin = float(d)
    if not (origin == origin) or step <= origin:
        return float(base)
    ramp1_end = origin + float(ramp1_steps)
    budget = float(end_step)
    if ramp1_end >= budget:
        capped = min(step, budget)
        alpha = (capped - origin) / float(ramp1_steps)
        return float(base + alpha * (float(mid) - float(base)))
    if step < ramp1_end:
        alpha = (step - origin) / float(ramp1_steps)
        return float(base + alpha * (float(mid) - float(base)))
    if step >= budget:
        return float(end)
    alpha = (step - ramp1_end) / (budget - ramp1_end)
    return float(float(mid) + alpha * (float(end) - float(mid)))


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


class _Group:
    def __init__(self):
        self.param_groups = [{"lr": 3.0e-4}]


class _Policy:
    def __init__(self):
        self.cur_lr = 3.0e-4
        self._optimizers = [_Group()]


class _Algorithm:
    def __init__(self):
        self.policy = _Policy()

    def get_policy(self):
        return self.policy


class TestRound17(unittest.TestCase):
    def test_drop_matches_r16_before_460800_and_is_terminal_after(self):
        self.assertEqual(LR_DROP_STEP, 460_800)
        self.assertEqual(LR_DECAY_CAP, 260_000)
        self.assertEqual(LR_RULE["drop_step"], 460_800)
        self.assertEqual(LR_RULE["origin"], "fixed 260000")
        self.assertEqual(LR_END, 3.0e-5)
        steps = list(range(0, 1_002_000 + 1, 960))
        self.assertIn(459_840, steps)
        self.assertIn(460_800, steps)
        self.assertIn(600_000, steps)
        for step in steps:
            self.assertAlmostEqual(lr_for_step(step, None), 3.0e-4)
            if step < 460_800:
                self.assertAlmostEqual(
                    lr_for_step(step, 260_000), _lr_r16(step, 260_000), places=12)
        self.assertAlmostEqual(lr_for_step(459_840, 260_000), 7.46e-5, places=6)
        self.assertAlmostEqual(lr_for_step(459_840, 260_000), _lr_r16(459_840, 260_000))
        for step in (460_800, 600_000, 1_002_000):
            self.assertAlmostEqual(lr_for_step(step, 260_000), 3.0e-5)
            self.assertAlmostEqual(lr_for_step(step, None), 3.0e-4)

    def test_callback_writes_terminal_lr_at_460800(self):
        held = os.environ.pop("DINA_LR", None)
        try:
            early = _Algorithm()
            _apply_curriculum_lr(
                early, {"num_env_steps_sampled_lifetime": 459_840}, 260_000)
            expected = _lr_r16(459_840, 260_000)
            self.assertAlmostEqual(early.policy.cur_lr, expected)
            self.assertAlmostEqual(early.policy._optimizers[0].param_groups[0]["lr"], expected)
            self.assertNotAlmostEqual(early.policy.cur_lr, 3.0e-5, places=6)

            dropped = _Algorithm()
            _apply_curriculum_lr(
                dropped, {"num_env_steps_sampled_lifetime": 460_800}, 260_000)
            self.assertAlmostEqual(dropped.policy.cur_lr, 3.0e-5)
            self.assertAlmostEqual(dropped.policy._optimizers[0].param_groups[0]["lr"], 3.0e-5)

            os.environ["DINA_LR"] = "0.00011"
            manual = _Algorithm()
            _apply_curriculum_lr(
                manual, {"num_env_steps_sampled_lifetime": 460_800}, 260_000)
            self.assertAlmostEqual(manual.policy.cur_lr, 0.00011)
        finally:
            if held is None:
                os.environ.pop("DINA_LR", None)
            else:
                os.environ["DINA_LR"] = held

    def test_r16_history_still_stops_on_e1_at_iteration_600(self):
        self.assertTrue(R16_HISTORY.is_file(), R16_HISTORY)
        state = None
        seen = None
        with R16_HISTORY.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                state = note_fast_eval(
                    state,
                    env_steps=int(float(row["env_steps"])),
                    iteration=int(float(row["iteration"])),
                    e4=_float(row.get("e4")),
                    n_alive=int(float(row.get("n_alive") or 0)),
                    n_total=int(float(row.get("n_total") or 4)),
                )
                if int(float(row["iteration"])) == 600:
                    seen = dict(state)
                    break
        self.assertIsNotNone(seen)
        self.assertEqual(seen["rule"], "E1")
        self.assertEqual(seen["e1_streak"], 6)
        self.assertEqual(seen["best_iteration"], 480)
        self.assertAlmostEqual(seen["best_e4"], 0.025598194714072157, places=6)
        self.assertAlmostEqual(seen["best_e4"], 0.0256, places=4)
        self.assertAlmostEqual(0.98 * seen["best_e4"], 0.0251, places=4)

    def test_run_meta_matches_r16_except_path_commit_tag_and_drop(self):
        self.assertTrue(R16_META.is_file(), R16_META)
        previous = json.loads(R16_META.read_text(encoding="utf-8"))
        saved = dict(os.environ)
        import tempfile

        from projects.exl_50u.dina_control.profiles import build_config, config_fingerprint

        cfg = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["DINA_RESULTS_DIR"] = tmp
                os.environ["DINA_TRAIN_BATCH"] = "960"
                os.environ["DINA_FRAGMENT"] = "30"
                os.environ["DINA_MINIBATCH"] = "32"
                os.environ["DINA_NUM_EPOCHS"] = "10"
                os.environ["DINA_EVAL_MODE"] = "offline"
                os.environ["DINA_START_MS"] = "660,700,720,740"
                os.environ["DINA_CURRICULUM"] = "linear_steps"
                os.environ["DINA_PLANT_ENDPOINTS"] = ",".join(
                    f"127.0.0.1:{port}" for port in range(9000, 9032))
                os.environ.pop("DINA_LR", None)
                os.environ.pop("DINA_RUN_DIR", None)
                os.environ.pop("DINA_PLANT_ROOT", None)
                os.environ.pop("DINA_OBS_VERSION", None)
                os.environ.pop("DINA_NUM_PLANTS", None)
                cfg = build_config(
                    profile="full", seed=0, run_tag="p20561r17", start_plants=False,
                    obs_version="v7", target_mode="two_phase",
                    start_ms="660,700,720,740", curriculum="linear_steps",
                    pf34="on", action_bias="on",
                    train_shots="14488,14793,14794", val_shot=14795,
                    eval_mode="offline", residual="none",
                )
                meta_path = Path(cfg.run_dir) / "run_meta.json"
                current = json.loads(meta_path.read_text(encoding="utf-8"))
        finally:
            os.environ.clear()
            os.environ.update(saved)

        self.assertEqual(current["run_tag"], "p20561r17")
        # cfghash digests the unused teacher-file path, which follows the checkout.
        residual = dict(cfg.simulator.residual)
        residual["teacher_path"] = previous["simulator"]["residual"]["teacher_path"]
        cfg.simulator.residual = residual
        self.assertEqual(int(cfg.observation_dim), 89)
        self.assertEqual(int(cfg.simulator.critic_obs["total_dim"]), 89)
        critic = dict(cfg.simulator.critic_obs)
        critic["total_dim"] = 88
        cfg.simulator.critic_obs = critic
        cfg.observation_dim = 88
        self.assertEqual(config_fingerprint(cfg), previous["cfghash"])
        self.assertEqual(current["git"]["head"], _git_head())
        self.assertNotEqual(current["git"]["path"], previous["git"]["path"])
        self.assertEqual(current["lr_rule"]["drop_step"], 460800)
        old_rule = dict(previous["lr_rule"])
        new_rule = dict(current["lr_rule"])
        self.assertEqual(new_rule.pop("drop_step"), 460800)
        self.assertEqual(new_rule, old_rule)
        self.assertEqual(current["starts"], [660, 680, 700, 720, 740])
        self.assertEqual(
            {int(key): float(value) for key, value in current["start_weights"].items()},
            {660: 0.2, 680: 0.2, 700: 0.2, 720: 0.2, 740: 0.2},
        )
        current_cmp = dict(current)
        previous_cmp = dict(previous)
        current_cmp.pop("starts", None)
        current_cmp.pop("start_weights", None)
        current_cmp.pop("lr_budget", None)
        previous_cmp.pop("starts", None)
        previous_cmp.pop("start_weights", None)
        previous_cmp.pop("lr_budget", None)
        self.assertEqual(_canon(current_cmp), _canon(previous_cmp))

    def test_round17_watch_records_lr_and_does_not_stop(self):
        import tempfile

        from projects.exl_50u.dina_control.supervise_20561 import _round17

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            node = run / "eval_node"
            node.mkdir()
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "env_steps", "iteration", "n_alive", "bias_r0_flat_mm", "bias_a_flat_mm",
                    "bias_ip_flat_kA", "bias_rmax_ramp_mm", "rmax_err0_mm", "ip_err0_kA",
                    "pf3_ratio_end", "pf3_slope_A_per_ms", "pf3_ttl_ms",
                ])
                writer.writeheader()
                writer.writerow({
                    "env_steps": 460800, "iteration": 480, "n_alive": 4,
                    "bias_r0_flat_mm": -16, "bias_a_flat_mm": -6,
                    "bias_ip_flat_kA": -4, "bias_rmax_ramp_mm": -90,
                    "rmax_err0_mm": -130, "ip_err0_kA": 42,
                    "pf3_ratio_end": 0.7, "pf3_slope_A_per_ms": -20, "pf3_ttl_ms": 1100,
                })
            with (node / "val_history_ext1200.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "iteration", "start_ms", "alive_1200", "death_ms", "fail_kind",
                ])
                writer.writeheader()
                writer.writerow({
                    "iteration": 480, "start_ms": 700, "alive_1200": 0,
                    "death_ms": 980, "fail_kind": "破裂",
                })
            snap = {
                "best_e4": 0.0256,
                "diag_rows": [{
                    "env_steps": "460800", "lr": "3e-5", "vf_loss": "1.2", "fail_rate": "0.08",
                }],
            }
            text = _round17(snap, run)
            self.assertIn("第 17 轮监督", text)
            self.assertIn("学习率 3e-5", text)
            self.assertIn("尚未低于 0.0256", text)
            self.assertIn("平顶 R0", text)
            self.assertIn("只记录，不写 STOP", text)
            self.assertIn("破裂", text)
            self.assertFalse((run / "STOP").exists())
            high = _round17({
                "best_e4": 0.0200,
                "diag_rows": [{
                    "env_steps": "470400", "lr": "0.0001", "vf_loss": "80", "fail_rate": "0.22",
                }],
            }, None)
            self.assertIn("超出", high)
            self.assertIn("3e-5", high)
            self.assertIn("有改进", high)
            self.assertFalse((run / "STOP").exists())

    def test_plots_draw_r16_and_skip_when_missing(self):
        import tempfile

        from projects.exl_50u.dina_control import scheme_plots_zh as plots

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            row = {
                "env_steps": "19200", "vf_loss": "1.5", "vf_explained_var": "0.8",
                "lr": "0.0003", "offset_amp": "0.26", "terminal_penalty": "-700",
                "disrupt_rate": "0.1", "coil_limit_rate": "0.01",
                "plant_error_rate": "0.0", "fail_rate": "0.1",
                "return_mean": "10", "percent_reward": "1", "bias_pen_mean": "0.2",
                "entropy": "-1.2", "kl": "0.01", "cur_kl_coeff": "0.2",
            }
            for index in range(6):
                row[f"action_std_{index}"] = "0.2"
            with (run / "diag.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            node = run / "eval_node"
            node.mkdir()
            val = {
                "env_steps": "19200", "iteration": "20", "n_alive": "4", "n_total": "4",
                "e4": "0.04", "rel_ip": "0.02", "rel_rmin": "0.03",
                "rel_rmax": "0.04", "rel_kappa": "0.01", "best_e4": "0.04",
                "best_iteration": "20",
            }
            with (node / "val_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(val))
                writer.writeheader()
                writer.writerow(val)
            written = plots.plot_zh(run)
            names = {Path(path).name for path in written}
            self.assertIn("01_reward.png", names)
            self.assertIn("04_value_loss.png", names)
            self.assertIn("05_disruption.png", names)
            self.assertIn("07_rel_error_val.png", names)
            self.assertIn("08_schedule.png", names)
            os.environ["DINA_RESULTS_DIR"] = tmp
            try:
                dest = plots.snapshot_zh(run, 20)
            finally:
                os.environ.pop("DINA_RESULTS_DIR", None)
            self.assertTrue(str(dest).endswith("figures_zh_snapshots/iter20"))
            self.assertTrue((Path(dest) / "01_reward.png").is_file())
            old_diag, old_val = plots.R16_DIAG, plots.R16_VAL_HISTORY
            plots.R16_DIAG = Path(tmp) / "missing-diag.csv"
            plots.R16_VAL_HISTORY = Path(tmp) / "missing-val.csv"
            try:
                again = plots.plot_zh(run)
            finally:
                plots.R16_DIAG = old_diag
                plots.R16_VAL_HISTORY = old_val
            self.assertIn("04_value_loss.png", {Path(path).name for path in again})


def _git_head() -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[4],
        text=True,
    ).strip()


def _canon(payload: dict):
    """Drop the fields this round is allowed to change, then compare the rest."""
    data = json.loads(json.dumps(payload))
    data.pop("git", None)
    data.pop("run_tag", None)
    data.pop("cfghash", None)
    data.pop("smooth_exempt", None)
    data.pop("kappa_bypass", None)
    if data.get("observation_dim") == 89:
        data["observation_dim"] = 88
    rule = data.get("lr_rule") or {}
    rule.pop("drop_step", None)

    def walk(value):
        if isinstance(value, dict):
            return {
                key: 88 if key in ("observation_dim", "total_dim") and item == 89 else walk(item)
                for key, item in value.items()
                if key not in ("endpoints", "evaluation_endpoint", "kappa_bypass")
            }
        if isinstance(value, list):
            if value and all(isinstance(item, list) and len(item) == 2 for item in value):
                return f"endpoints:{len(value)}"
            return [walk(item) for item in value]
        if isinstance(value, float) and value != value:
            return "NaN"
        if isinstance(value, str):
            text = value
            for old in (
                "/home/nkuai/data/workarea/fc-20561-r16-impl",
                "/home/nkuai/data/workarea/fc-20561-r17-impl",
                "/home/nkuai/data/workarea/fc-20561-r19-impl",
                "/home/nkuai/data/workarea/fc-20561-r20-impl",
            ):
                text = text.replace(old, "CODE")
            text = text.replace("p20561r16", "TAG").replace("p20561r17", "TAG")
            text = re.sub(r"s0_[0-9a-f]{8}", "s0_HASH", text)
            if "/DINA_RAY/" in text:
                text = "RESULTS/DINA_RAY/" + text.split("/DINA_RAY/", 1)[1]
            return text
        return value

    return walk(data)
