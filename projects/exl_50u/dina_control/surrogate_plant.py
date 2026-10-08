"""In-process stand-in for the DINA plant.

It matches the predictor reset/step fields so the training loop can be smoked
without Fortran. The trajectories are not physical and must not be reported
as experimental results.
"""
from __future__ import annotations

import time

import numpy as np

_INIT = {
    14488: (355e3, 0.273, 1.29, 1.50),
    14793: (350e3, 0.273, 1.29, 1.50),
    14794: (352e3, 0.273, 1.29, 1.50),
    14795: (350e3, 0.273, 1.29, 1.50),
    14079: (300e3, 0.273, 1.18, 1.55),
}


class SurrogatePlant:
    """First-order linear stand-in. x responds to voltage and can disrupt."""

    def __init__(self, name="SurrogatePlant", config=None):
        self.name = name
        self.config = dict(config or {})
        self.rng = np.random.default_rng(int(self.config.get("seed", 0)))
        self.sleep_s = float(self.config.get("sleep_s", 0.0))
        structure = np.random.default_rng(1234)
        self.B = structure.normal(0, 1, size=(4, 11)) * np.array([[2e2], [2e-5], [5e-5], [1e-4]])
        self.B[0, 0] = -400.0
        self.state = None
        self.x = None
        self.ipf = None
        self.t = 700.0

    def reset(self, shot=14795, checkpoint_ms=700, **kwargs):
        ip, rmin, rmax, kap = _INIT.get(int(shot), _INIT[14795])
        self.t = float(checkpoint_ms if checkpoint_ms is not None else 700)
        self.x = np.array([ip, rmin, rmax, kap], dtype=float)
        self.ipf = np.zeros(12)
        # Mirror the DINA wiring: PF3/PF4 carry current only when reconnected.
        self.pf34_connect = bool(kwargs.get("pf34_connect", False))
        self.last_reset_kwargs = dict(kwargs)
        self.state = self._obs(False)
        return dict(self.state)

    def step(self, action):
        volts = np.asarray(action, dtype=float).ravel()
        if volts.size < 11:
            volts = np.pad(volts, (0, 11 - volts.size))
        u = volts[:11]
        self.x = self.x + self.B @ u * 1e-3
        self.x[0] += -0.002 * (self.x[0] - 380e3)
        self.ipf[:11] += 5.0 * u
        if not self.pf34_connect:
            self.ipf[3:5] = 0.0
        self.t += 1.0
        bad = not (
            100e3 < self.x[0] < 800e3
            and 0.2 < self.x[1] < 0.45
            and 0.9 < self.x[2] < 1.45
            and 1.0 < self.x[3] < 2.3
        )
        if self.sleep_s:
            time.sleep(self.sleep_s)
        self.state = self._obs(bad)
        return dict(self.state)

    def _obs(self, failure):
        ip, rmin, rmax, kap = self.x
        return {
            "Ip": float(ip),
            "Rmin": float(rmin),
            "Rmax": float(rmax),
            "kappa": float(kap),
            "R": 0.7,
            "Z": 0.0,
            "time_ms": float(self.t),
            "I_PF": self.ipf.tolist(),
            "VS_V": 0.0,
            "failure": bool(failure),
        }

    def close(self):
        return None
