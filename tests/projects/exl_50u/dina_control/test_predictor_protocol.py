#!/usr/bin/env python3
"""Socket protocol smoke: INIT/RESET/STEP/EXIT and client reconnect."""
from __future__ import annotations

import json
import socket
import threading
import unittest

import numpy as np

from projects.exl_50u.envs.DINAmodel.dina_predictor import DinaWarmStartPredictor


def _obs(shot: int, time_ms: float = 700.0, vs: float = 12.5, fail: bool = False):
    return {
        "Ip": 4.0e5, "Rmin": 0.27, "Rmax": 1.16, "kappa": 1.5,
        "R": 0.72, "Z": 0.0, "time_ms": time_ms, "I_PF": [0.0] * 12,
        "VS_V": vs, "failure": fail, "shot": shot,
    }


class _FakePlant(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.ready = threading.Event()
        self.port = 0
        self.resets = []
        self.steps = []
        self.connections = 0

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.listen(4)
        sock.settimeout(2.0)
        self.ready.set()
        try:
            while True:
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                self.connections += 1
                self._handle(conn)
        except OSError:
            return
        finally:
            sock.close()

    def _handle(self, conn: socket.socket):
        reader = conn.makefile("r", encoding="utf-8", newline="\n")
        try:
            while True:
                cmd = reader.readline()
                if not cmd:
                    return
                cmd = cmd.strip().upper()
                if cmd == "INIT":
                    reader.readline()
                    conn.sendall(b"INIT_OK\n")
                elif cmd == "RESET":
                    raw = reader.readline()
                    params = json.loads(raw) if raw.strip() else {}
                    self.resets.append(params)
                    conn.sendall((json.dumps(_obs(int(params.get("shot", 0))))
                                  + "\n").encode())
                elif cmd == "STEP":
                    raw = reader.readline()
                    action = [float(x) for x in raw.split()]
                    self.steps.append(action)
                    vs = 33.0
                    conn.sendall((json.dumps(_obs(14795, 701.0, vs=vs))
                                  + "\n").encode())
                elif cmd == "EXIT":
                    conn.sendall(b"EXIT_OK\n")
                    return
        finally:
            reader.close()
            conn.close()


class TestPredictorProtocol(unittest.TestCase):
    def setUp(self):
        self.server = _FakePlant()
        self.server.start()
        self.assertTrue(self.server.ready.wait(2.0))

    def test_reset_all_shots_and_reconnect(self):
        pred = DinaWarmStartPredictor(config={
            "host": "127.0.0.1", "port": self.server.port, "timeout": 5.0,
            "auto_connect": False,
        })
        for shot in (14488, 14793, 14794, 14795, 14079):
            obs = pred.reset(shot=shot)
            self.assertAlmostEqual(obs["time_ms"], 700.0)
            self.assertGreater(obs["Ip"], 1e5)
            self.assertFalse(obs["failure"])
            self.assertGreater(obs["Rmin"], 0.0)
            self.assertGreater(obs["kappa"], 0.0)
        obs = pred.reset(shot=14795)
        for _ in range(5):
            obs = pred.step(np.zeros(11))
            self.assertEqual(len(self.server.steps[-1]), 11)
            self.assertAlmostEqual(obs["VS_V"], 33.0)
        pred.reset(shot=14795)
        self.assertGreaterEqual(self.server.connections, 2)
        pred.close()
