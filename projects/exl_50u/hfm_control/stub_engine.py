# -*- coding: utf-8 -*-
"""First-order stand-in for FGE with the HFMSocketPredictor interface, for offline pipeline checks only."""
import numpy as np


class StubEngine:
    def __init__(self, init):
        self.init = dict(init)

    def reset(self, *a, **k):
        self.s = np.array([self.init["Ip"], self.init["Rmin"], self.init["Rmax"], self.init["kappa"]])
        self.ipf = np.array([-5000.0, 3000, 3000, 500, 500, 2000, 2000, -4000, -4000, -3000, -3000, 0.0])
        return self._obs()

    def step(self, action):
        u = np.asarray(action, dtype=float)
        self.s[0] += -0.5 * u[0]
        self.ipf[:11] += 0.5 * u[:11]
        return self._obs()

    def _obs(self):
        return {"Ip": self.s[0], "Rmin": self.s[1], "Rmax": self.s[2], "kappa": self.s[3],
                "I_PF": self.ipf.tolist(), "is_failure": False, "failure": False}

    def close(self):
        pass
