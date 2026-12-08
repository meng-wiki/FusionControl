#!/usr/bin/env python3
"""Early-disruption replay: a reset may redraw the conditions of an episode
that disrupted before 80 steps, without changing fresh draws or evaluation."""
import os
import unittest

import numpy as np

from projects.exl_50u.dina_control import default_ray
from projects.exl_50u.dina_control import references as refs
from projects.exl_50u.dina_control.dina_simulator import EARLY_STEPS, DinaSimulator
from projects.exl_50u.dina_control.train_callback import commit_group_metrics


class CountdownPlant:
    """Tracks the nominal target and disrupts ``fail_after`` steps after each reset."""

    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.n = 0
        self.t = 700.0
        self.resets = []

    def reset(self, shot=14795, checkpoint_ms=700, **kwargs):
        self.n = 0
        self.t = float(checkpoint_ms)
        self.resets.append(dict(kwargs, shot=int(shot), checkpoint_ms=int(checkpoint_ms)))
        return self._obs(False)

    def step(self, action=None, **kwargs):
        self.n += 1
        self.t += 1.0
        return self._obs(self.fail_after is not None and self.n >= self.fail_after)

    def _obs(self, failure):
        state = refs.ka500_target(self.t)
        return {"Ip": float(state[0]) * 1000.0, "Rmin": float(state[1]),
                "Rmax": float(state[2]), "kappa": float(state[3]), "time_ms": self.t,
                "I_PF": [0.0] * 12, "failure": bool(failure)}


def _sim(plant, replay=None, **extra):
    cfg = {
        "engine": plant, "obs_version": "v3", "action_dim": 6,
        "train_shots": [14488, 14793, 14794], "base_max_steps": 200, "full_max_steps": 400,
        "apply_obs_noise": True, "apply_obs_delay": False,
        "target_mode": "two_phase_only", "curriculum_mode": "gated", "curriculum_level": 1.0,
        "start_ms_choices": [660, 680, 700, 720, 740],
        "physics_dr": {"enabled": True, "client": True, "vs_pid": True, "dina": True, "scale": 1.0},
        "action_bias": {"enabled": False}, "pf34_enabled": True,
        "ignore_curriculum_file": True, "seed": 3,
    }
    if replay is not None:
        cfg["early_replay"] = replay
    cfg.update(extra)
    return DinaSimulator("replay", cfg)


def _run(sim, steps):
    """Step with a zero action until termination, truncation or ``steps``."""
    for _ in range(steps):
        _, _, terminated, truncated, info = sim.step(np.zeros(6))
        if terminated or truncated:
            return info
    return None


def _condition(plant, info):
    params = dict(info["target_params"])
    return plant.resets[-1], params


ON = {"enabled": True, "prob": 1.0, "max_size": 16, "max_tries": 2}


class TestEarlyReplay(unittest.TestCase):
    def test_early_disruption_is_replayed_with_same_conditions(self):
        plant = CountdownPlant(fail_after=10)
        sim = _sim(plant, ON)
        _, info0 = sim.reset()
        first = _condition(plant, info0)
        self.assertFalse(info0["replayed"])
        self.assertTrue(_run(sim, 50)["failure"])
        _, info1 = sim.reset()
        self.assertTrue(info1["replayed"])
        self.assertEqual(_condition(plant, info1), first)
        self.assertIn("dina_overrides", plant.resets[-1])

    def test_replay_keeps_fresh_observation_noise(self):
        plant = CountdownPlant(fail_after=10)
        sim = _sim(plant, ON)
        sim.reset()
        noisy0 = sim._plant_vector(plant._obs(False))
        _run(sim, 50)
        sim.reset()
        noisy1 = sim._plant_vector(plant._obs(False))
        self.assertFalse(np.allclose(noisy0, noisy1))

    def test_each_condition_is_replayed_at_most_max_tries(self):
        plant = CountdownPlant(fail_after=5)
        sim = _sim(plant, ON)
        flags = []
        for _ in range(4):
            _, info = sim.reset()
            flags.append(info["replayed"])
            _run(sim, 50)
        self.assertEqual(flags, [False, True, True, False])

    def test_any_termination_is_replayed_and_truncation_is_not(self):
        plant = CountdownPlant(fail_after=EARLY_STEPS)
        sim = _sim(plant, ON)
        sim.reset()
        self.assertTrue(_run(sim, 600)["failure"])
        self.assertTrue(sim.reset()[1]["replayed"])
        plant.fail_after = None
        info = _run(sim, 600)
        self.assertFalse(info.get("failure", False))
        self.assertFalse(sim.reset()[1]["replayed"])

    def test_last_early_step_counts_as_early(self):
        plant = CountdownPlant(fail_after=EARLY_STEPS - 1)
        sim = _sim(plant, ON)
        sim.reset()
        self.assertTrue(_run(sim, 500)["failure"])
        self.assertTrue(sim.reset()[1]["replayed"])

    def test_level_change_clears_queue(self):
        plant = CountdownPlant(fail_after=5)
        sim = _sim(plant, ON)
        sim.reset()
        _run(sim, 50)
        sim.set_curriculum_level(0.5)
        self.assertFalse(sim.reset()[1]["replayed"])

    def test_fresh_draws_match_run_without_replay(self):
        """With no early disruption the reset stream is the same as with replay off."""
        runs = []
        for replay in (None, {"enabled": True, "prob": 0.5}):
            plant = CountdownPlant(fail_after=None)
            sim = _sim(plant, replay)
            params = []
            for _ in range(5):
                _, info = sim.reset()
                params.append(info["target_params"])
                _run(sim, 3)
            runs.append((plant.resets, params))
        self.assertEqual(runs[0], runs[1])

    def test_probability_bounds_replay_share(self):
        plant = CountdownPlant(fail_after=5)
        sim = _sim(plant, {"enabled": True, "prob": 0.25, "max_tries": 100})
        flags = []
        for _ in range(400):
            flags.append(sim.reset()[1]["replayed"])
            _run(sim, 50)
        self.assertLess(abs(np.mean(flags) - 0.25), 0.07)

    def test_off_for_evaluation_fixed_shot_and_by_default(self):
        for extra in ({"is_evaluation": True}, {"fixed_shot": 14794}):
            plant = CountdownPlant(fail_after=5)
            sim = _sim(plant, ON, **extra)
            self.assertEqual(sim.replay_prob, 0.0)
            sim.reset()
            _run(sim, 50)
            self.assertFalse(sim.reset()[1]["replayed"])
        plant = CountdownPlant(fail_after=5)
        sim = _sim(plant)
        sim.reset()
        _run(sim, 50)
        self.assertFalse(sim.reset()[1]["replayed"])


class _Episode:
    def __init__(self, length, replayed):
        self.length = length
        self.user_data = {"replayed": float(replayed), "disrupted": 1.0}
        self.custom_metrics = {}


class TestReplayMetrics(unittest.TestCase):
    def test_fresh_early_rate_excludes_replays(self):
        fresh = _Episode(40, False)
        commit_group_metrics(fresh)
        self.assertEqual(fresh.custom_metrics["replayed"], 0.0)
        self.assertEqual(fresh.custom_metrics["early_fresh"], 1.0)
        replay = _Episode(40, True)
        commit_group_metrics(replay)
        self.assertEqual(replay.custom_metrics["replayed"], 1.0)
        self.assertNotIn("early_fresh", replay.custom_metrics)
        long = _Episode(300, False)
        commit_group_metrics(long)
        self.assertEqual(long.custom_metrics["early_fresh"], 0.0)
        self.assertEqual(fresh.custom_metrics["disrupted_fresh"], 1.0)
        self.assertEqual(fresh.custom_metrics["mid_fresh"], 0.0)
        self.assertNotIn("disrupted_fresh", replay.custom_metrics)
        self.assertNotIn("mid_fresh", replay.custom_metrics)
        self.assertEqual(long.custom_metrics["disrupted_fresh"], 1.0)
        self.assertEqual(long.custom_metrics["mid_fresh"], 1.0)


class TestReplayConfig(unittest.TestCase):
    def test_env_switch(self):
        old = os.environ.pop("DINA_EARLY_REPLAY", None)
        try:
            cfg = default_ray.early_replay_config()
            self.assertTrue(cfg["enabled"])
            self.assertEqual(cfg["prob"], 0.30)
            self.assertEqual(cfg["max_size"], 32)
            os.environ["DINA_EARLY_REPLAY"] = "0"
            self.assertFalse(default_ray.early_replay_config()["enabled"])
        finally:
            os.environ.pop("DINA_EARLY_REPLAY", None)
            if old is not None:
                os.environ["DINA_EARLY_REPLAY"] = old


if __name__ == "__main__":
    unittest.main()
