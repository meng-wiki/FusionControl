"""Line-based TCP client for the hfm_server container (fusion_control.predictor.docker_socket_predictor).

Protocol, one message per line:
    INIT  + json(init_config)        -> "INIT_OK"
    RESET [+ json(params) if any]    -> json(observation)
    STEP  + " ".join(map(str, action)) -> json(observation)
    EXIT                             -> one line
No container management: the container must already listen on host:port.
"""
from __future__ import annotations

import json
import socket
import time
from typing import Any, TextIO

import numpy as np


class DockerSocketPredictor:
    def __init__(self, name: str = "DockerSocketPredictor", config: dict[str, Any] | None = None):
        config = config or {}
        self.name = name
        self.config = config
        self.host: str = config.get("host", "127.0.0.1")
        self.port: int = config.get("port", 5558)
        self.timeout: float = config.get("timeout", 300.0)
        self.auto_connect: bool = config.get("auto_connect", False)
        self.time_step = config.get("time_step", 0.001)
        self.state_dim = config.get("state_dim")
        self.action_dim = config.get("action_dim")
        self.observation_dim = config.get("observation_dim")
        self._socket: socket.socket | None = None
        self._reader: TextIO | None = None
        self._is_connected = False
        self._is_initialized = False
        self.init_config: dict[str, Any] = self._get_init_config(config)
        if self.auto_connect:
            self.connect()

    def _get_init_config(self, config: dict[str, Any]) -> dict[str, Any]:
        init_config = config.get("init_config", {})
        if hasattr(init_config, "to_dict"):
            init_config = init_config.to_dict()
        return dict(init_config)

    # connection
    def connect(self) -> None:
        if self._is_connected:
            return
        self._do_connect(self.host, self.port)
        self._protocol_init(self.init_config)

    def _do_connect(self, host: str, port: int) -> None:
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._socket.settimeout(self.timeout)
            self._socket.connect((host, port))
            self._reader = self._socket.makefile("r", encoding="utf-8", newline="\n")
            self._is_connected = True
        except Exception as e:
            self._do_disconnect()
            raise ConnectionError(f"Failed to connect to {host}:{port}: {e}")

    def disconnect(self) -> None:
        if self._is_connected:
            try:
                self._protocol_exit()
            except Exception:
                pass
        self._do_disconnect()

    def _do_disconnect(self) -> None:
        for obj in (self._reader, self._socket):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._reader = None
        self._socket = None
        self._is_connected = False
        self._is_initialized = False

    def ensure_connected(self) -> None:
        if not self._is_connected:
            self.connect()

    def is_connection_alive(self) -> bool:
        if self._socket is None or self._reader is None:
            return False
        try:
            self._socket.setblocking(False)
            try:
                if self._socket.recv(1, socket.MSG_PEEK) == b"":
                    return False
            except BlockingIOError:
                pass
            except (ConnectionError, OSError):
                return False
            finally:
                self._socket.setblocking(True)
                self._socket.settimeout(self.timeout)
            return True
        except Exception:
            return False

    def reconnect(self) -> None:
        self._do_disconnect()
        self.connect()

    # transport
    def _send_line(self, line: str) -> None:
        if self._socket is None:
            raise ConnectionError("Not connected")
        self._socket.sendall(f"{line}\n".encode())

    def _send_json(self, data: Any) -> None:
        if hasattr(data, "to_dict"):
            data = data.to_dict()
        self._send_line(json.dumps(data))

    def _read_line(self) -> str:
        if self._reader is None:
            raise ConnectionError("Not connected")
        line = self._reader.readline()
        if line == "":
            raise ConnectionError("Server closed the connection")
        return line.rstrip("\n")

    # protocol
    def _protocol_init(self, init_config: dict[str, Any]) -> None:
        self._send_line("INIT")
        self._send_json(init_config)
        response = self._read_line()
        if response != "INIT_OK":
            raise ConnectionError(f"Initialization failed: {response}")
        self._is_initialized = True

    def _protocol_reset(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._send_line("RESET")
        if params:
            self._send_json(params)
        return json.loads(self._read_line())

    def _protocol_step(self, action: np.ndarray) -> dict[str, Any]:
        self._send_line("STEP")
        self._send_line(" ".join(map(str, action)))
        return json.loads(self._read_line())

    def _protocol_exit(self) -> None:
        self._send_line("EXIT")
        try:
            self._read_line()
        except Exception:
            pass

    # business
    def step(self, action: np.ndarray) -> dict[str, Any]:
        raise NotImplementedError

    def reset(self, **kwargs) -> dict[str, Any]:
        max_retries = 2
        for attempt in range(max_retries):
            try:
                if not self._is_initialized or not self.is_connection_alive():
                    self.reconnect()
                return self._protocol_reset(kwargs if kwargs else None)
            except (ConnectionError, BrokenPipeError, OSError, json.JSONDecodeError):
                if attempt < max_retries - 1:
                    self._do_disconnect()
                    time.sleep(1)
                else:
                    raise
        raise ConnectionError("Reset failed after max retries")

    def close(self) -> None:
        self.disconnect()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
