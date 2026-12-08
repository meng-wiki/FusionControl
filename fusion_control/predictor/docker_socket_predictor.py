#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/1/15
# @maintainer: dingsiqi@enn.cn
#
"""Docker Socket Predictor Base Class.

This module provides a base class for predictors that communicate with Docker
container services via TCP sockets. It encapsulates common capabilities for
Docker container access, allowing subclasses to focus on business logic.

本模块提供与 Docker 容器服务通过 TCP Socket 通信的预测器基类。
它封装了 Docker 容器访问的通用能力，使子类可以专注于业务逻辑。

Current Implementation (Phase 1):
    - Direct port connection (host:port specified in config)
    - TCP transport (connect/send/receive/disconnect/health check)
    - Protocol framework (INIT/RESET/STEP/EXIT hooks for subclass override)
    - Container lifecycle management hooks

当前实现（第一阶段）：
    - 直接端口连接（配置中指定 host:port）
    - TCP 传输（连接/发送/接收/断开/健康检查）
    - 协议框架（INIT/RESET/STEP/EXIT 钩子供子类重写）
    - 容器生命周期管理钩子

TODO (Phase 2 - Future Implementation):
    - Port pool parsing from docker-compose.yml
    - WORKER_INDEXED mode for training workers
    - SEQUENTIAL_PROBE mode for inference port discovery
    - File-based locking for port mutual exclusion

TODO (Phase 3 - Future Implementation):
    - Transport layer abstraction for different protocols

Example:
    Basic subclass implementation::

        class MyDockerPredictor(DockerSocketPredictor):
            def step(self, action: np.ndarray) -> dict[str, Any]:
                self.ensure_connected()
                obs = self._protocol_step(action)
                return self._parse_observation(obs)

    Using with configuration::

        config = {
            'host': '127.0.0.1',
            'port': 5558,
            'timeout': 300.0,
            'auto_connect': False,
        }
        predictor = MyDockerPredictor(config=config)
        predictor.reset()
        obs = predictor.step(action)
        predictor.close()
"""

from __future__ import annotations

import json
import socket
import time
from abc import abstractmethod
from io import BlockingIOError
from typing import Any, TextIO

import numpy as np

from ..utils.logger import init_logger
from ._base import PredictorBase
from .backends import ContainerManager


class DockerSocketPredictor(PredictorBase):
    """Base class for Docker container socket-based predictors.

    This class encapsulates common capabilities for Docker container access. 
    It provides TCP socket connection management, line-based protocol 
    communication, connection health check with auto-reconnect, and container 
    lifecycle management integration.

    此类封装了 Docker 容器访问的通用能力。
    它提供 TCP socket 连接管理、基于行的协议通信、连接健康检查和自动重连，
    以及容器生命周期管理集成。

    Attributes:
        host: Host address for connection. Defaults to '127.0.0.1'.
        port: Port number for connection. Defaults to 5558.
        timeout: Socket timeout in seconds. Defaults to 300.0.
        auto_connect: Whether to connect on construction. Defaults to False.
        init_config: Protocol initialization configuration dictionary.

    Example:
        Creating a predictor with direct port::

            config = {
                'host': '127.0.0.1',
                'port': 5559,
                'timeout': 300.0,
                'init_config': {'param1': 'value1'},
            }
            predictor = MyPredictor(config=config)
    """

    def __init__(
        self, name: str = "DockerSocketPredictor", config: dict[str, Any] | None = None
    ):
        """Initialize the DockerSocketPredictor.

        Sets up connection parameters and optionally establishes the initial
        connection based on auto_connect setting.

        设置连接参数，并根据 auto_connect 设置可选地建立初始连接。

        Args:
            name: Name identifier for this predictor instance.
            config: Configuration dictionary with the following optional keys:
                - host (str): Server host address. Defaults to '127.0.0.1'.
                - port (int): Server port. Defaults to 5558.
                - timeout (float): Socket timeout in seconds. Defaults to 300.0.
                - auto_connect (bool): Connect on init. Defaults to False.
                - init_config (dict): Protocol initialization parameters.

        Raises:
            ConnectionError: If auto_connect is True and connection fails.

        Example:
            >>> config = {'host': '127.0.0.1', 'port': 5559, 'auto_connect': True}
            >>> predictor = DockerSocketPredictor(name='my_predictor', config=config)
        """
        config = config or {}
        super().__init__(name, "DockerSocket", config)

        self.logger = init_logger(__name__)

        # Connection settings
        self.host: str = config.get("host", "127.0.0.1")
        self.port: int = config.get("port", 5558)
        self.timeout: float = config.get("timeout", 300.0)
        self.auto_connect: bool = config.get("auto_connect", False)

        # Transport state
        self._socket: socket.socket | None = None
        self._reader: TextIO | None = None
        self._is_connected: bool = False
        self._is_initialized: bool = False
        self._selected_port: int | None = None

        # Protocol settings
        self.init_config: dict[str, Any] = self._get_init_config(config)

        # Container manager (optional)
        self._container_manager: ContainerManager | None = None

        # Auto connect if configured
        if self.auto_connect:
            self.connect()

    def _get_init_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Extract protocol initialization configuration from config.

        Subclasses can override this method to provide custom initialization
        configuration sources.

        子类可以重写此方法以提供自定义的初始化配置源。

        Args:
            config: The full configuration dictionary.

        Returns:
            Protocol initialization configuration as a dictionary.

        Example:
            >>> config = {'init_config': {'debug': True}}
            >>> init_cfg = predictor._get_init_config(config)
            >>> print(init_cfg)
            {'debug': True}
        """
        init_config = config.get("init_config", {})
        if hasattr(init_config, "to_dict"):
            init_config = init_config.to_dict()
        return dict(init_config)

    # =========================================================================
    # Container Management
    # =========================================================================

    def set_container_manager(self, manager: ContainerManager) -> None:
        """Set the container manager for this predictor.

        The container manager handles starting and stopping Docker containers.

        容器管理器处理 Docker 容器的启动和停止。

        Args:
            manager: ContainerManager instance.

        Example:
            >>> from fusion_control.predictor.backends import ContainerManager
            >>> manager = ContainerManager(base_port=2223)
            >>> predictor.set_container_manager(manager)
        """
        self._container_manager = manager

    def get_container_manager(self) -> ContainerManager | None:
        """Get the container manager for this predictor.

        获取此预测器的容器管理器。

        Returns:
            ContainerManager instance or None if not set.
        """
        return self._container_manager

    def start_containers(
        self,
        num_containers: int,
        cpus_per_container: int = 4,
        memory: str = "6G",
        wait_seconds: float = 60.0,
        image: str | None = None,
        compose_dir: str | None = None,
        project_name: str | None = None,
        **kwargs,
    ) -> list[int]:
        """Start Docker containers.

        If container manager is not set, creates one automatically using the
        provided parameters or defaults.

        如果容器管理器未设置，使用提供的参数或默认值自动创建一个。

        Args:
            num_containers: Number of containers to start.
            cpus_per_container: CPU cores per container.
            memory: Memory limit per container.
            wait_seconds: Seconds to wait after starting.
            image: Docker image name. Defaults to 'hfm-matlab-server:latest'.
            compose_dir: Directory for docker-compose.yml. Defaults to current dir.
            project_name: Docker compose project name.
            **kwargs: Additional arguments passed to ContainerManager.start().

        Returns:
            List of port numbers for started containers.

        Example:
            >>> predictor = MyPredictor(config={'port': 3000})
            >>> ports = predictor.start_containers(num_containers=1)
        """
        if self._container_manager is None:
            self._container_manager = ContainerManager(
                image=image or "hfm-matlab-server:latest",
                base_port=self.port,
                project_name=project_name,
                compose_dir=compose_dir,
                container_port=5558,
            )
        
        ports = self._container_manager.start(
            num_containers=num_containers,
            cpus_per_container=cpus_per_container,
            memory=memory,
            wait_seconds=wait_seconds,
            **kwargs,
        )
        
        # Update port to first started container
        if ports:
            self.port = ports[0]
        
        return ports

    def stop_containers(self) -> None:
        """Stop Docker containers.

        停止 Docker 容器。

        Example:
            >>> predictor.stop_containers()
        """
        if self._container_manager is None:
            self.logger.warning("No containers to stop (manager not initialized).")
            return
        self._container_manager.stop()

    def restart_containers(
        self,
        num_containers: int | None = None,
        cpus_per_container: int = 4,
        memory: str = "6G",
        wait_seconds: float = 60.0,
    ) -> list[int]:
        """Restart Docker containers.

        重启 Docker 容器。

        Args:
            num_containers: Number of containers. If None, uses previous count.
            cpus_per_container: CPU cores per container.
            memory: Memory limit per container.
            wait_seconds: Seconds to wait after starting.

        Returns:
            List of port numbers for started containers.

        Example:
            >>> predictor.restart_containers()
        """
        if self._container_manager is None:
            raise RuntimeError("No containers to restart (manager not initialized).")
        
        ports = self._container_manager.restart(
            num_containers=num_containers,
            cpus_per_container=cpus_per_container,
            memory=memory,
            wait_seconds=wait_seconds,
        )
        
        if ports:
            self.port = ports[0]
        
        return ports

    # =========================================================================
    # Port Selection
    # =========================================================================

    def _select_port(self) -> int:
        """Select a port for connection.

        Current implementation (Phase 1) only supports DIRECT mode,
        which returns the port specified in config.

        当前实现（第一阶段）仅支持 DIRECT 模式，返回配置中指定的端口。

        Returns:
            Selected port number.

        Example:
            >>> port = predictor._select_port()
            >>> print(f"Using port: {port}")
        """
        return self.port

    # =========================================================================
    # Connection Management
    # =========================================================================

    def connect(self) -> None:
        """Establish connection to the Docker container service.

        Selects a port and connects to the service. Sends initialization
        command if init_config is provided.

        选择端口并连接到服务。如果提供了 init_config 则发送初始化命令。

        Raises:
            ConnectionError: If connection or initialization fails.

        Example:
            >>> predictor = DockerSocketPredictor(config={'auto_connect': False})
            >>> predictor.connect()
        """
        if self._is_connected:
            return

        port = self._select_port()
        self._do_connect(self.host, port)
        self._protocol_init(self.init_config)

    def _do_connect(self, host: str, port: int) -> None:
        """Execute the TCP connection to the specified host and port.

        Creates a socket, sets timeout, and establishes the connection.
        Also creates a buffered text reader for line-based communication.

        创建 socket，设置超时，并建立连接。同时创建缓冲文本读取器用于基于行的通信。

        Args:
            host: The server host address.
            port: The server port number.

        Raises:
            ConnectionError: If the connection attempt fails.

        Example:
            >>> predictor._do_connect('127.0.0.1', 5559)
        """
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._socket.settimeout(self.timeout)
            self._socket.connect((host, port))

            # Create text reader for line-based protocol
            self._reader = self._socket.makefile("r", encoding="utf-8", newline="\n")

            self._is_connected = True
            self._selected_port = port
            self.logger.info(f"Connected to {host}:{port}")

        except Exception as e:
            self._do_disconnect()
            raise ConnectionError(f"Failed to connect to {host}:{port}: {e}")

    def disconnect(self) -> None:
        """Disconnect from the service and release all resources.

        Sends the EXIT protocol command if connected, then closes the socket.

        如果已连接则发送 EXIT 协议命令，然后关闭 socket。

        Example:
            >>> predictor.connect()
            >>> # ... use predictor ...
            >>> predictor.disconnect()
        """
        if self._is_connected:
            try:
                self._protocol_exit()
            except Exception as e:
                self.logger.warning(f"Error sending EXIT command: {e}")

        self._do_disconnect()

    def _do_disconnect(self) -> None:
        """Execute disconnection without sending EXIT command.

        Closes the reader and socket, and resets connection state flags.
        This is an internal method used during error recovery.

        关闭读取器和 socket，并重置连接状态标志。这是错误恢复期间使用的内部方法。
        """
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
            self._reader = None

        if self._socket is not None:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None

        self._is_connected = False
        self._is_initialized = False

    def ensure_connected(self) -> None:
        """Ensure the connection is established (lazy connection entry point).

        This method should be called at the beginning of step() and reset()
        to support lazy connection. If not connected, it will call connect().

        此方法应在 step() 和 reset() 开始时调用以支持懒连接。如果未连接，将调用 connect()。

        Example:
            >>> def step(self, action):
            ...     self.ensure_connected()
            ...     return self._protocol_step(action)
        """
        if not self._is_connected:
            self.connect()

    def is_connection_alive(self) -> bool:
        """Check if the current connection is still alive.

        Uses non-blocking socket peek to detect if the connection has been
        closed by the server.

        使用非阻塞 socket peek 检测服务器是否已关闭连接。

        Returns:
            True if connected and alive, False otherwise.

        Example:
            >>> if not predictor.is_connection_alive():
            ...     predictor.reconnect()
        """
        if self._socket is None or self._reader is None:
            return False

        try:
            self._socket.setblocking(False)
            try:
                data = self._socket.recv(1, socket.MSG_PEEK)
                if data == b"":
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
        """Reconnect to the service.

        Disconnects (without cleanup protocol) and establishes a new connection.

        断开连接（不执行清理协议）并建立新连接。

        Example:
            >>> if not predictor.is_connection_alive():
            ...     predictor.reconnect()
        """
        self._do_disconnect()
        self.connect()

    # =========================================================================
    # Transport Layer
    # =========================================================================

    def _send_line(self, line: str) -> None:
        """Send a line of text over the socket.

        Appends a newline character and sends the encoded bytes.

        附加换行符并发送编码的字节。

        Args:
            line: The text line to send (without trailing newline).

        Raises:
            ConnectionError: If not connected.

        Example:
            >>> predictor._send_line("RESET")
        """
        if self._socket is None:
            raise ConnectionError("Not connected")
        self._socket.sendall(f"{line}\n".encode())

    def _send_json(self, data: dict[str, Any] | Any) -> None:
        """Send a JSON object as a single line.

        Serializes the dictionary to JSON and sends it as a line.
        If data has a to_dict() method, it will be called first.

        将字典序列化为 JSON 并作为一行发送。如果 data 有 to_dict() 方法，将首先调用它。

        Args:
            data: The dictionary or object to send as JSON.

        Raises:
            ConnectionError: If not connected.

        Example:
            >>> predictor._send_json({'key': 'value'})
        """
        if hasattr(data, "to_dict"):
            data = data.to_dict()
        self._send_line(json.dumps(data))

    def _read_line(self) -> str:
        """Read a line of text from the socket.

        从 socket 读取一行文本。

        Returns:
            The received line with trailing newline stripped.

        Raises:
            ConnectionError: If not connected or server closed connection.
            TimeoutError: If read operation times out.

        Example:
            >>> response = predictor._read_line()
            >>> print(response)
            'INIT_OK'
        """
        if self._reader is None:
            raise ConnectionError("Not connected")

        try:
            line = self._reader.readline()
            if line == "":
                raise ConnectionError("Server closed the connection")
            return line.rstrip("\n")
        except TimeoutError as e:
            raise TimeoutError(f"Read timeout: {e}")

    # =========================================================================
    # Protocol Layer (Subclass May Override)
    # =========================================================================

    def _protocol_init(self, init_config: dict[str, Any]) -> None:
        """Execute protocol initialization sequence.

        Default behavior: Send INIT command + config JSON, wait for INIT_OK.
        Subclasses can override to adapt to different protocols.

        默认行为：发送 INIT 命令 + 配置 JSON，等待 INIT_OK。子类可以重写以适应不同协议。

        Args:
            init_config: Initialization configuration dictionary.

        Raises:
            ConnectionError: If initialization fails (non-INIT_OK response).

        Example:
            >>> predictor._protocol_init({'debug': True})
        """
        self._send_line("INIT")
        self._send_json(init_config)

        response = self._read_line()
        if response != "INIT_OK":
            raise ConnectionError(f"Initialization failed: {response}")

        self._is_initialized = True
        self.logger.info("Server initialized successfully")

    def _protocol_reset(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute protocol reset sequence.

        Default behavior: Send RESET command + optional params JSON, read obs JSON.
        Subclasses can override to adapt to different protocols.

        默认行为：发送 RESET 命令 + 可选参数 JSON，读取观测 JSON。子类可以重写以适应不同协议。

        Args:
            params: Optional reset parameters dictionary.

        Returns:
            Observation dictionary from the server.

        Example:
            >>> obs = predictor._protocol_reset({'episode': 1})
        """
        self._send_line("RESET")

        if params:
            self._send_json(params)

        response = self._read_line()
        return json.loads(response)

    def _protocol_step(self, action: np.ndarray) -> dict[str, Any]:
        """Execute protocol step sequence.

        Default behavior: Send STEP command + action values, read obs JSON.
        Subclasses can override to adapt to different protocols.

        默认行为：发送 STEP 命令 + 动作值，读取观测 JSON。子类可以重写以适应不同协议。

        Args:
            action: Action array to send to the server.

        Returns:
            Observation dictionary from the server.

        Example:
            >>> obs = predictor._protocol_step(np.array([1.0, 2.0, 3.0]))
        """
        self._send_line("STEP")
        action_str = " ".join(map(str, action))
        self._send_line(action_str)

        response = self._read_line()
        return json.loads(response)

    def _protocol_exit(self) -> None:
        """Execute protocol exit sequence.

        Default behavior: Send EXIT command, read EXIT_OK.
        Subclasses can override to adapt to different protocols.

        默认行为：发送 EXIT 命令，读取 EXIT_OK。子类可以重写以适应不同协议。

        Example:
            >>> predictor._protocol_exit()
        """
        self._send_line("EXIT")
        try:
            self._read_line()
        except Exception:
            pass

    # =========================================================================
    # Business Layer (Subclass Implementation)
    # =========================================================================

    @abstractmethod
    def step(self, action: np.ndarray) -> dict[str, Any]:
        """Execute one step with the given action.

        Subclasses must implement this method. Typical implementation:
            1. self.ensure_connected()
            2. Business processing (e.g., PSM transformation)
            3. obs = self._protocol_step(action)
            4. return self._parse_observation(obs)

        子类必须实现此方法。典型实现：
            1. self.ensure_connected()
            2. 业务处理（如 PSM 变换）
            3. obs = self._protocol_step(action)
            4. return self._parse_observation(obs)

        Args:
            action: Action array to execute.

        Returns:
            Observation dictionary after executing the action.

        Raises:
            ConnectionError: If not connected and connection fails.
        """
        pass

    def reset(self, **kwargs) -> dict[str, Any]:
        """Reset the environment.

        Subclasses can override to add business logic.
        Default behavior: Ensure connected, call protocol reset with retry.

        子类可以重写以添加业务逻辑。默认行为：确保已连接，带重试调用协议重置。

        Args:
            **kwargs: Reset parameters passed to the protocol.

        Returns:
            Observation dictionary after reset.

        Raises:
            ConnectionError: If reset fails after max retries.

        Example:
            >>> obs = predictor.reset(episode=1)
        """
        max_retries = 2

        for attempt in range(max_retries):
            try:
                if not self._is_initialized or not self.is_connection_alive():
                    self.logger.info(
                        f"Connection invalid, reconnecting... (attempt {attempt + 1}/{max_retries})"
                    )
                    self.reconnect()

                return self._protocol_reset(kwargs if kwargs else None)

            except (ConnectionError, BrokenPipeError, OSError, json.JSONDecodeError) as e:
                self.logger.warning(
                    f"Reset failed (attempt {attempt + 1}/{max_retries}): {e}"
                )
                if attempt < max_retries - 1:
                    self._do_disconnect()
                    time.sleep(1)
                else:
                    raise

        raise ConnectionError("Reset failed after max retries")

    def close(self) -> None:
        """Close the connection and release resources.

        关闭连接并释放资源。

        Example:
            >>> predictor.close()
        """
        self.disconnect()
        self.logger.info("Predictor closed")

    # =========================================================================
    # PredictorBase Abstract Method Implementation
    # =========================================================================

    def _parse_config(self) -> None:
        """Parse configuration (required by PredictorBase).

        Extracts common configuration parameters from self.config.

        从 self.config 提取通用配置参数。
        """
        self.time_step = self.config.get("time_step", 0.001)
        self.device = self.config.get("device", "cpu")
        self.state_dim = self.config.get("state_dim")
        self.action_dim = self.config.get("action_dim")
        self.observation_dim = self.config.get("observation_dim")

    def get_model_info(self) -> dict[str, Any]:
        """Get model information (required by PredictorBase).

        获取模型信息（PredictorBase 要求）。

        Returns:
            Dictionary containing model metadata.

        Example:
            >>> info = predictor.get_model_info()
            >>> print(info['host'], info['port'])
        """
        return {
            "name": self.name,
            "host": self.host,
            "port": self._selected_port or self.port,
            "connected": self._is_connected,
            "initialized": self._is_initialized,
        }

    def __del__(self):
        """Destructor to ensure connection cleanup."""
        try:
            self.close()
        except Exception:
            pass
