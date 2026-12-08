"""Client for DINAmodel warm-start socket server (self-contained fallback)."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_FC = Path(__file__).resolve().parents[4]
if str(_FC) not in sys.path:
    sys.path.insert(0, str(_FC))

try:
    from fusion_control.predictor.docker_socket_predictor import (
        DockerSocketPredictor as _DockerBase,
    )
except Exception:
    _DockerBase = None


class _LocalBase:
    def __init__(self, name="Local", config=None):
        config = dict(config or {})
        self.name = name
        self.config = config
        self.host = config.get("host", "127.0.0.1")
        self.port = int(config.get("port", 5560))
        self.timeout = float(config.get("timeout", 600.0))
        self.init_config = dict(config.get("init_config", {}))
        self._socket = None
        self._reader = None
        self._is_connected = False
        self.action_dim = config.get("action_dim", 11)
        self.observation_dim = config.get("observation_dim", 8)
        self.time_step = config.get("time_step", 0.001)
        self.default_shot = int(config.get("shot", 14795))
        if config.get("auto_connect"):
            self.connect()

    def connect(self):
        if self._is_connected:
            return
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.settimeout(self.timeout)
        self._socket.connect((self.host, self.port))
        self._reader = self._socket.makefile("r", encoding="utf-8", newline="\n")
        self._is_connected = True
        self._send("INIT")
        self._send(json.dumps(self.init_config))
        if self._read() != "INIT_OK":
            raise ConnectionError("INIT failed")

    def ensure_connected(self):
        if not self._is_connected:
            self.connect()

    def _send(self, line: str):
        self._socket.sendall(f"{line}\n".encode())

    def _read(self) -> str:
        line = self._reader.readline()
        if line == "":
            raise ConnectionError("closed")
        return line.rstrip("\n")

    def _protocol_reset(self, params):
        self._send("RESET")
        self._send(json.dumps(params if params is not None else {"_": 0}))
        return json.loads(self._read())

    def _protocol_step(self, action):
        self._send("STEP")
        self._send(" ".join(map(str, np.asarray(action, float).ravel())))
        return json.loads(self._read())

    def close(self):
        if self._is_connected:
            try:
                self._send("EXIT")
                self._read()
            except Exception:
                pass
        if self._reader:
            try:
                self._reader.close()
            except Exception:
                pass
        if self._socket:
            try:
                self._socket.close()
            except Exception:
                pass
        self._is_connected = False


_Base = _DockerBase if _DockerBase is not None else _LocalBase


class DinaWarmStartPredictor(_Base):  # type: ignore[misc]
    def __init__(self, name="DinaWarmStartPredictor", config=None):
        config = dict(config or {})
        config.setdefault("auto_connect", False)
        config.setdefault("action_dim", 11)
        config.setdefault("observation_dim", 8)
        config.setdefault("time_step", 0.001)
        config.setdefault("init_config", {
            "v_scale_list": [1.0] * 11,
            "compute_isoflux_every": 10,
            "suppress_output": True,
        })
        self.default_shot = int(config.get("shot", 14795))
        if _DockerBase is not None:
            super().__init__(name=name, config=config)
        else:
            _LocalBase.__init__(self, name=name, config=config)

    def reset(self, **kwargs) -> Dict[str, Any]:
        """RESET on a fresh plant session.

        The socket server forks once per TCP connection because libdina.so
        retains Fortran globals. Reusing the same session for a second RESET
        (after RL STEPs / failure) often Fortran-STOPs at warmup step 0.
        """
        params = dict(kwargs) if kwargs else {}
        params.setdefault("shot", self.default_shot)
        try:
            self.close()
        except Exception:
            pass
        self.ensure_connected()
        if _DockerBase is not None:
            obs = self._protocol_reset(params)
        else:
            obs = _LocalBase._protocol_reset(self, params)
        return self._parse(obs)

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        self.ensure_connected()
        action = np.asarray(action, dtype=float).ravel()
        if _DockerBase is not None:
            obs = self._protocol_step(action)
        else:
            obs = _LocalBase._protocol_step(self, action)
        return self._parse(obs)

    @staticmethod
    def _parse(obs: Dict[str, Any]) -> Dict[str, Any]:
        i_pf = np.asarray(obs.get("I_PF", [0.0] * 12), dtype=float).ravel()
        if i_pf.size < 12:
            i_pf = np.pad(i_pf, (0, 12 - i_pf.size))
        obs["I_PF"] = i_pf[:12]
        ip = obs.get("Ip", obs.get("ip_A", 0.0))
        obs["Ip"] = float(ip or 0.0)
        obs["Rmin"] = float(obs.get("Rmin", obs.get("xleft_m", 0.0)) or 0.0)
        obs["Rmax"] = float(obs.get("Rmax", obs.get("xright_m", 0.0)) or 0.0)
        obs["kappa"] = float(obs.get("kappa", obs.get("elong", 0.0)) or 0.0)
        obs["R"] = float(obs.get("R", 0.0) or 0.0)
        obs["Z"] = float(obs.get("Z", 0.0) or 0.0)
        obs["time_ms"] = float(obs.get("time_ms", 0.0) or 0.0)
        obs["VS_V"] = float(obs.get("VS_V", 0.0) or 0.0)
        obs["failure"] = bool(obs.get("failure", False))
        return obs
