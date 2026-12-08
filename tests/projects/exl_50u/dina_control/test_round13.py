"""Round 13: 200-step training, 200-step fast eval, diagnostic 1200 ms roll."""
import csv
import unittest
from pathlib import Path

import numpy as np

from projects.exl_50u.dina_control.curriculum import START_WEIGHTS, TRAIN_HORIZON_STEPS
from projects.exl_50u.dina_control.dina_simulator import DinaSimulator
from projects.exl_50u.dina_control.eval_watcher import apply_fast_eval, disruption_count
from projects.exl_50u.dina_control.evaluate_suite import (
    FAST_HORIZON_STEPS,
    confirm_specs,
    fast_eval_ext_specs,
    fast_eval_specs,
    test_20561_specs,
    train_control_specs,
)
from projects.exl_50u.dina_control.rewards import BIAS_TAU_MS, BiasTracker
from projects.exl_50u.dina_control.selection import note_fast_eval, select_candidates

R12_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r12-results/DINA_RAY/"
    "p20561r12_s0_df352d4f/eval_node/val_history.csv"
)
ENDS = {660: 860, 680: 880, 700: 900, 720: 920, 740: 940}
# r12 fast-eval death times. None means that start reached 1200 ms.
DEATHS_220 = {660: None, 700: 1194.0, 720: None, 740: 1197.0}
DEATHS_240 = {660: 1155.0, 700: 1172.0, 720: 1180.0, 740: 1179.0}


class _Plant:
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


def _cfg(**extra):
    cfg = {
        "engine": _Plant(),
        "obs_version": "v7",
        "action_dim": 6,
        "train_shots": [14488, 14793, 14794],
        "base_max_steps": 200,
        "full_max_steps": 540,
        "apply_obs_noise": False,
        "apply_obs_delay": False,
        "coil_obs_noise": 0.0,
        "target_mode": "table",
        "curriculum_mode": "linear_steps",
        "curriculum_level": 0.0,
        "start_ms_choices": [660, 680, 700, 720, 740],
        "physics_dr": {"enabled": False},
        "action_bias": {"enabled": True, "map": "fixed_slope", "missing": "error"},
        "pf34_enabled": True,
        "ignore_curriculum_file": True,
        "seed": 0,
        "cutoff_ms": 1200.0,
    }
    cfg.update(extra)
    return cfg


def _alive_at_horizon(death, start: int) -> bool:
    """A 1200 ms death at or after the 200-step endpoint survived that window."""
    if death is None:
        return True
    try:
        ms = float(death)
    except (TypeError, ValueError):
        return False
    if ms != ms:
        return False
    return ms >= ENDS[int(start)]


def _n_alive(deaths: dict) -> int:
    return sum(1 for start, death in deaths.items() if _alive_at_horizon(death, start))


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _recount(row: dict) -> int:
    alive = 0
    for start, end in ENDS.items():
        if f"n_fail_{start}" not in row and f"fail_ms_{start}" not in row:
            continue
        try:
            failed = float(row.get(f"n_fail_{start}") or 0)
        except (TypeError, ValueError):
            failed = 1.0
        if failed == 0.0:
            alive += 1
            continue
        try:
            ms = float(row.get(f"fail_ms_{start}"))
        except (TypeError, ValueError):
            ms = float("nan")
        if ms == ms and ms >= end:
            alive += 1
    return alive


class TestRound13(unittest.TestCase):
    def test_training_resets_are_200_steps(self):
        self.assertEqual(TRAIN_HORIZON_STEPS, 200)
        self.assertEqual(START_WEIGHTS, {660: 0.20, 680: 0.20, 700: 0.20, 720: 0.20, 740: 0.20})
        sim = DinaSimulator("draw", _cfg())
        shots, starts = [], []
        for _ in range(20_000):
            _obs, info = sim.reset()
            start = int(info["start_ms"])
            shots.append(int(info["shot"]))
            starts.append(start)
            self.assertEqual(sim.max_steps, 200)
            self.assertEqual(sim._episode_limit(), 200)
            self.assertEqual(start + 200, ENDS[start])
        for shot in (14488, 14793, 14794):
            self.assertAlmostEqual(shots.count(shot) / len(shots), 1.0 / 3.0, delta=0.01)
        for start, weight in START_WEIGHTS.items():
            self.assertAlmostEqual(starts.count(start) / len(starts), weight, delta=0.01)
        for start, end in ENDS.items():
            pinned = DinaSimulator("roll", _cfg(start_ms_override=start, seed=1))
            pinned.reset()
            self.assertEqual(int(pinned.start_ms) + 200, end)
            terminated = truncated = False
            info = {}
            for _ in range(200):
                _obs, _reward, terminated, truncated, info = pinned.step(np.zeros(6, np.float32))
                if terminated or truncated:
                    break
            self.assertEqual(pinned.current_step, 200)
            self.assertTrue(truncated)
            self.assertFalse(terminated)
            self.assertAlmostEqual(float(info["time_ms"]), end)

    def test_fast_and_ext_specs(self):
        self.assertEqual(FAST_HORIZON_STEPS, 200)
        specs = fast_eval_specs()
        self.assertEqual([spec["max_steps"] for spec in specs], [200, 200, 200, 200, 200])
        self.assertEqual([spec["cutoff_ms"] for spec in specs], [860.0, 880.0, 900.0, 920.0, 940.0])
        control = train_control_specs()
        self.assertEqual([spec["max_steps"] for spec in control], [200, 200, 200, 200, 200])
        self.assertEqual([spec["cutoff_ms"] for spec in control], [860.0, 880.0, 900.0, 920.0, 940.0])
        confirmed = confirm_specs()
        self.assertEqual(len(confirmed), 14)
        self.assertTrue(all(spec["max_steps"] == 200 for spec in confirmed))
        self.assertTrue(all(
            spec["cutoff_ms"] == float(spec["start_ms"]) + 200 for spec in confirmed))
        ext = fast_eval_ext_specs()
        self.assertEqual([spec["max_steps"] for spec in ext], [540, 520, 500, 480, 460])
        self.assertTrue(all(spec["cutoff_ms"] == 1200.0 for spec in ext))
        self.assertEqual(
            [(spec["start_ms"], spec["eval_seeds"][0]) for spec in ext],
            [(spec["start_ms"], spec["eval_seeds"][0]) for spec in specs],
        )
        held = test_20561_specs()
        self.assertEqual([spec["start_ms"] for spec in held], [600])
        self.assertEqual([int(spec["eval_seeds"][0]) for spec in held], [302])
        self.assertEqual([spec["max_steps"] for spec in held], [500])
        self.assertTrue(all(spec["cutoff_ms"] == 1100.0 for spec in held))

    def test_note_fast_eval_uses_the_200_step_window(self):
        self.assertEqual(_n_alive(DEATHS_220), 4)
        self.assertEqual(_n_alive(DEATHS_240), 4)
        state = note_fast_eval(
            None, env_steps=211_200, iteration=220, e4=0.05715, n_alive=4, n_total=4)
        state = note_fast_eval(
            state, env_steps=230_400, iteration=240, e4=0.06, n_alive=4, n_total=4)
        self.assertEqual(state["e3_streak"], 0)
        self.assertEqual(state["best_e4"], 0.05715)
        untouched = apply_fast_eval(
            None, env_steps=211_200, iteration=220, e4=0.05715, n_alive=4, n_total=4,
            ext={"n_alive": 0, "e4": 0.2, "e3_streak": 9, "rule": "E3"})
        self.assertEqual(untouched["e1_streak"], 0)
        self.assertEqual(untouched["e3_streak"], 0)
        self.assertEqual(untouched["best_e4"], 0.05715)
        again = apply_fast_eval(
            untouched, env_steps=230_400, iteration=240, e4=0.06, n_alive=4, n_total=4,
            ext={"n_alive": 0, "e4": 0.9})
        direct = note_fast_eval(
            untouched, env_steps=230_400, iteration=240, e4=0.06, n_alive=4, n_total=4)
        self.assertEqual(again["e1_streak"], direct["e1_streak"])
        self.assertEqual(again["e3_streak"], direct["e3_streak"])
        self.assertEqual(again["best_e4"], direct["best_e4"])
        self.assertEqual(again["e3_streak"], 0)

    def test_disruption_does_not_count_toward_e3(self):
        rows = [
            {"survive_full": 0, "fail_kind": "破裂", "failure_reason": "disruption"},
            {"survive_full": 0, "fail_kind": "", "failure_reason": "nonfinite"},
            {"survive_full": 0, "fail_kind": "线圈超限:CS", "failure_reason": "coil_limit:CS"},
            {"survive_full": 1, "fail_kind": "", "failure_reason": ""},
        ]
        self.assertEqual(disruption_count(rows), 2)
        state = None
        for iteration, steps in ((220, 211_200), (240, 230_400)):
            state = note_fast_eval(
                state, env_steps=steps, iteration=iteration, e4=float("nan"),
                n_alive=0, n_total=4, n_disrupt=4)
        self.assertEqual(state["e3_streak"], 0)
        self.assertEqual(state["rule"], "")
        coils = None
        for iteration, steps in ((220, 211_200), (240, 230_400)):
            coils = note_fast_eval(
                coils, env_steps=steps, iteration=iteration, e4=float("nan"),
                n_alive=2, n_total=4, n_disrupt=0)
        self.assertEqual(coils["e3_streak"], 2)
        self.assertEqual(coils["rule"], "E3")
        mixed = note_fast_eval(
            None, env_steps=211_200, iteration=220, e4=float("nan"),
            n_alive=1, n_total=4, n_disrupt=2)
        mixed = note_fast_eval(
            mixed, env_steps=230_400, iteration=240, e4=float("nan"),
            n_alive=1, n_total=4, n_disrupt=2)
        self.assertEqual(mixed["e3_streak"], 0)
        self.assertEqual(mixed["rule"], "")
        early = note_fast_eval(
            None, env_steps=19_200, iteration=20, e4=float("nan"),
            n_alive=0, n_total=4, n_disrupt=0)
        self.assertEqual(early["e3_streak"], 0)
        self.assertEqual(early["rule"], "")

    def test_bias_tracker_tau_is_30_ms(self):
        self.assertEqual(BIAS_TAU_MS, 30.0)
        scale = np.ones(4)
        error = np.array([1.0, 0.0, 1.0, 1.0])
        moving = np.ones(4)
        flat = np.zeros(4)
        tracker = BiasTracker(scale)
        for _ in range(100):
            tracker.update(error, moving)
        for _ in range(29):
            tracker.update(error, flat)
        self.assertEqual(tracker.gate, 0.0)
        for _ in range(27):
            mean, _penalty = tracker.update(error, flat)
        expected_27 = 1.0 - ((29.0 / 30.0) ** 27)
        self.assertAlmostEqual(float(mean[0]), expected_27, places=5)
        self.assertAlmostEqual(float(mean[0]), 0.59, delta=0.02)
        held = BiasTracker(scale)
        for _ in range(100):
            held.update(error, moving)
        for _ in range(29):
            held.update(error, flat)
        for _ in range(100):
            mean, _penalty = held.update(error, flat)
        expected_100 = 1.0 - ((29.0 / 30.0) ** 100)
        self.assertAlmostEqual(float(mean[0]), expected_100, places=5)
        self.assertAlmostEqual(float(mean[0]), 0.96, delta=0.02)

    def test_candidate_fill_prefers_alive_count(self):
        rows = _rows(R12_HISTORY)
        self.assertTrue(rows)
        self.assertTrue(all(int(float(row["n_alive"])) < 4 for row in rows))
        chosen = select_candidates(rows)
        self.assertEqual(int(float(chosen[0]["iteration"])), 220)
        self.assertEqual(int(float(chosen[0]["n_alive"])), 2)
        self.assertNotIn(int(float(chosen[0]["iteration"])), (20, 40, 60, 80))
        recounted = []
        for row in rows:
            item = dict(row)
            item["n_alive"] = _recount(row)
            item["n_total"] = 4
            recounted.append(item)
        filled = [row for row in select_candidates(recounted) if row.get("source") == "core"]
        self.assertEqual(len(filled), 4)
        self.assertTrue(all(100 <= int(float(row["iteration"])) <= 240 for row in filled))


if __name__ == "__main__":
    unittest.main()
