"""Learning rate is a proportion of budget B. B = 600_000 matches r19 at every step."""
import os
import tempfile
import unittest
from pathlib import Path

from projects.exl_50u.dina_control.curriculum import SCHEDULE_END_STEPS
from projects.exl_50u.dina_control.default_ray import (
    budget_steps,
    decay_start_step,
    drop_step,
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
                     "supervise_20561.py", "scheme_plots_zh.py"):
            text = (root / name).read_text(encoding="utf-8")
            for token in ("460800", "460_800", "600000", "600_000"):
                self.assertNotIn(token, text, f"{name} still contains {token}")


if __name__ == "__main__":
    unittest.main()
