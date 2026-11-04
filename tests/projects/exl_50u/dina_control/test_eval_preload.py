#!/usr/bin/env python3
"""Concurrent checkpoint loads must all succeed.

The confirmation pass used to import ``ray.rllib`` for the first time inside
a thread pool. That race raises ``cannot access submodule 'algorithms'``.
"""
import os
import threading
import unittest
from pathlib import Path

import numpy as np


def _checkpoint() -> Path | None:
    raw = os.environ.get("DINA_TEST_CHECKPOINT", "").strip()
    if raw and (Path(raw) / "policies" / "default_policy" / "policy_state.pkl").is_file():
        return Path(raw)
    root = Path(
        "/home/nkuai/data/workarea/dina-20561-r2-results/DINA_RAY/"
        "p20561r2_s0_6b71a275/checkpoints/tune/trial-0"
    )
    if not root.is_dir():
        return None
    found = sorted(
        path for path in root.glob("checkpoint_*")
        if (path / "policies" / "default_policy" / "policy_state.pkl").is_file()
    )
    return found[0] if found else None


class TestConcurrentCheckpointLoad(unittest.TestCase):
    def test_four_threads_load_the_same_checkpoint(self):
        checkpoint = _checkpoint()
        if checkpoint is None:
            self.skipTest("没有可用的检查点")
        from projects.exl_50u.dina_control.evaluate_suite import _action_fn

        errors = []
        actions = [None] * 4
        barrier = threading.Barrier(4)

        def work(index):
            try:
                barrier.wait(timeout=30)
                fn = _action_fn(str(checkpoint), 80)
                action = np.asarray(fn(np.zeros(80, dtype=np.float32)), dtype=np.float32).ravel()
                if action.shape != (6,) or not np.isfinite(action).all():
                    raise AssertionError(repr(action))
                actions[index] = action
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=work, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=180)
        self.assertFalse(any(thread.is_alive() for thread in threads), "加载线程没有按时结束")
        self.assertEqual(errors, [])
        self.assertTrue(all(action is not None for action in actions))


if __name__ == "__main__":
    unittest.main()
