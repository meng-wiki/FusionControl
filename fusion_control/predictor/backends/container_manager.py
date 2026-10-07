#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/1/15
# @maintainer: dingsiqi@enn.cn
#
"""Docker Container Manager.

This module provides utilities for managing Docker container lifecycle including
starting, stopping, and generating docker-compose.yml files. The ContainerManager
class encapsulates the logic previously in start_container.py and close_container.py,
providing a unified interface for container management.

本模块提供 Docker 容器生命周期管理工具，包括启动、停止和生成 docker-compose.yml 文件。
ContainerManager 类封装了之前在 start_container.py 和 close_container.py 中的逻辑，
提供统一的容器管理接口。

Example:
    Starting containers::

        from fusion_control.predictor.backends import ContainerManager

        manager = ContainerManager(
            image="hfm-matlab-server:latest",
            base_port=2223,
        )
        ports = manager.start(num_containers=8, cpus_per_container=4)
        print(f"Started containers on ports: {ports}")

    Stopping containers::

        manager.stop()
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ...utils.logger import init_logger


class ContainerManager:
    """Docker container lifecycle manager.

    Manages starting and stopping Docker containers using docker-compose.
    This class provides a programmatic interface to manage container lifecycle
    that was previously done through separate shell scripts.

    使用 docker-compose 管理 Docker 容器的启动和停止。此类提供了一个编程接口来管理
    容器生命周期，替代之前独立的 shell 脚本。

    Attributes:
        image: Docker image name to use for containers.
        base_port: Base port for the first container.
        project_name: Docker compose project name for grouping containers.
        compose_dir: Directory where docker-compose.yml will be generated.
        container_port: Internal container port that host ports map to.

    Example:
        Basic usage::

            manager = ContainerManager()
            ports = manager.start(num_containers=4)
            # ... use containers ...
            manager.stop()
    """

    DEFAULT_PROJECT_NAME = "fusioncontrol_service"
    DEFAULT_IMAGE = "hfm-matlab-server:latest"
    DEFAULT_BASE_PORT = 2223
    DEFAULT_CONTAINER_PORT = 5558

    def __init__(
        self,
        image: str | None = None,
        base_port: int | None = None,
        project_name: str | None = None,
        compose_dir: str | None = None,
        container_port: int | None = None,
    ):
        """Initialize ContainerManager.

        初始化 ContainerManager。

        Args:
            image: Docker image name. Defaults to 'hfm-matlab-server:latest'.
            base_port: Base port number for first container. Defaults to 2223.
            project_name: Docker compose project name. Defaults to 'fusioncontrol_service'.
            compose_dir: Directory for docker-compose.yml. Defaults to current directory.
            container_port: Internal container port. Defaults to 5558.

        Example:
            >>> manager = ContainerManager(base_port=3000, image="my-image:latest")
            >>> print(manager.base_port)
            3000
        """
        self.image = image or self.DEFAULT_IMAGE
        self.base_port = base_port or self.DEFAULT_BASE_PORT
        self.project_name = project_name or self.DEFAULT_PROJECT_NAME
        self.compose_dir = compose_dir or os.getcwd()
        self.container_port = container_port or self.DEFAULT_CONTAINER_PORT

        self._compose_file: str | None = None
        self._started_ports: list[int] = []
        self.logger = init_logger(__name__)

    @property
    def compose_file(self) -> str:
        """Get path to the docker-compose.yml file.

        获取 docker-compose.yml 文件路径。

        Returns:
            Full path to the docker-compose.yml file.

        Example:
            >>> manager = ContainerManager(compose_dir="/tmp")
            >>> print(manager.compose_file)
            /tmp/docker-compose.generated.yml
        """
        if self._compose_file is None:
            self._compose_file = os.path.join(
                self.compose_dir, "docker-compose.generated.yml"
            )
        return self._compose_file

    @compose_file.setter
    def compose_file(self, value: str) -> None:
        """Set path to the docker-compose.yml file.

        设置 docker-compose.yml 文件路径。

        Args:
            value: Path to the compose file.
        """
        self._compose_file = value

    @property
    def ports(self) -> list[int]:
        """Get list of ports for started containers.

        获取已启动容器的端口列表。

        Returns:
            List of port numbers.
        """
        return self._started_ports.copy()

    def generate_compose(
        self,
        num_containers: int,
        cpus_per_container: int = 4,
        memory: str = "6G",
        service_prefix: str = "service",
        extra_config: dict[str, Any] | None = None,
    ) -> str:
        """Generate docker-compose.yml file.

        Creates a docker-compose.yml file with the specified number of service
        containers, each with allocated CPU cores and memory limits.

        创建具有指定数量服务容器的 docker-compose.yml 文件，每个容器分配 CPU 核心和内存限制。

        Args:
            num_containers: Number of containers to define.
            cpus_per_container: CPU cores allocated to each container.
            memory: Memory limit per container (e.g., "6G", "512M").
            service_prefix: Prefix for service names (e.g., "hfm_server").
            extra_config: Additional configuration to include in each service.

        Returns:
            Path to the generated compose file.

        Raises:
            ValueError: If num_containers <= 0.

        Example:
            >>> manager = ContainerManager(base_port=5559)
            >>> path = manager.generate_compose(num_containers=4)
            >>> print(f"Generated: {path}")
        """
        if num_containers <= 0:
            raise ValueError(f"num_containers must be positive, got {num_containers}")

        content = [
            "# Auto-generated by FusionControl ContainerManager",
            "version: '3.8'",
            "",
            "services:",
        ]

        for i in range(1, num_containers + 1):
            cpu_start = (i - 1) * cpus_per_container
            cpu_end = cpu_start + cpus_per_container - 1
            cpuset_range = f"{cpu_start}-{cpu_end}"
            port = self.base_port + i - 1
            container_name = f"{self.project_name}_{service_prefix}_{i}"

            service_block = f"""  {service_prefix}_{i}:
    container_name: {container_name}
    image: {self.image}
    ports:
      - "{port}:{self.container_port}"
    deploy:
      resources:
        limits:
          cpus: '{cpus_per_container}.0'
          memory: {memory}
    cpuset: "{cpuset_range}"
    restart: unless-stopped
    environment:
      MATLAB_SOCKET_TIMEOUT: 600
"""
            content.append(service_block)

        content.append("networks:")
        content.append("  default:")
        content.append("    driver: bridge")

        Path(self.compose_dir).mkdir(parents=True, exist_ok=True)

        with open(self.compose_file, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(content))

        self.logger.info(f"Generated compose file: {self.compose_file}")
        return self.compose_file

    def start(
        self,
        num_containers: int,
        cpus_per_container: int = 4,
        memory: str = "6G",
        wait_seconds: float = 60.0,
        service_prefix: str = "service",
        force_recreate: bool = False,
    ) -> list[int]:
        """Start Docker containers.

        Generates docker-compose.yml and starts the specified number of containers.
        Waits for containers to be ready before returning.

        生成 docker-compose.yml 并启动指定数量的容器。在返回前等待容器就绪。

        Args:
            num_containers: Number of containers to start.
            cpus_per_container: CPU cores per container.
            memory: Memory limit per container.
            wait_seconds: Seconds to wait after starting containers.
            service_prefix: Prefix for service/container names.

        Returns:
            List of port numbers for started containers.

        Raises:
            subprocess.CalledProcessError: If docker-compose command fails.
            RuntimeError: If docker compose not found.

        Example:
            >>> manager = ContainerManager(base_port=2223)
            >>> ports = manager.start(num_containers=4, wait_seconds=30)
            >>> print(f"Containers started on ports: {ports}")
        """
        self.generate_compose(
            num_containers=num_containers,
            cpus_per_container=cpus_per_container,
            memory=memory,
            service_prefix=service_prefix,
        )

        compose_cmd = self._get_compose_command()
        if compose_cmd is None:
            raise RuntimeError(
                "Docker compose not found. Please install Docker and Docker Compose."
            )

        if force_recreate:
            self.logger.warning("force_recreate=True: Stopping existing containers...")
            try:
                down_cmd = compose_cmd + [
                    "-p", self.project_name,
                    "-f", self.compose_file,
                    "down", "--remove-orphans",
                ]
                subprocess.run(down_cmd, check=False, capture_output=True)
            except Exception:
                self.logger.error("Failed to stop existing containers")
                pass

        cmd = compose_cmd + [
            "-p", self.project_name,
            "-f", self.compose_file,
            "up", "-d",
        ]

        if force_recreate:
            cmd.extend(["--force-recreate", "--remove-orphans"])

        self.logger.info(f"Starting {num_containers} containers...")
        self.logger.debug(f"Command: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            # 检测是否是容器名称冲突
            error_msg = e.stderr or str(e)
            if "already in use" in error_msg or "Conflict" in error_msg:
                raise RuntimeError(
                    f"Container name conflict detected!\n"
                    f"Error: {error_msg}\n\n"
                    f"Solutions:\n"
                    f"  1. Set force_recreate=True to forcefully recreate containers\n"
                    f"     WARNING: This will stop any running containers with the same name!\n"
                    f"  2. Manually stop the old containers:\n"
                    f"     docker stop <container_name> && docker rm <container_name>\n"
                    f"  3. Use a different project_name or base_port"
                ) from e
            raise

        if wait_seconds > 0:
            self.logger.info(f"Waiting {wait_seconds}s for containers to initialize...")
            time.sleep(wait_seconds)

        self._started_ports = [self.base_port + i for i in range(num_containers)]

        self.logger.info(f"Containers started on ports: {self._started_ports}")
        return self._started_ports

    def stop(self) -> None:
        """Stop all containers managed by this manager.

        Executes docker-compose down to stop and remove all containers
        defined in the compose file.

        执行 docker-compose down 停止并移除 compose 文件中定义的所有容器。

        Example:
            >>> manager = ContainerManager()
            >>> manager.start(num_containers=4)
            >>> manager.stop()
        """
        if not os.path.exists(self.compose_file):
            self.logger.warning(f"Compose file not found: {self.compose_file}")
            return

        compose_cmd = self._get_compose_command()
        if compose_cmd is None:
            self.logger.error("Docker compose not found")
            return

        cmd = compose_cmd + [
            "-p", self.project_name,
            "-f", self.compose_file,
            "down",
        ]

        self.logger.info("Stopping containers...")
        self.logger.debug(f"Command: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True)
            self._started_ports = []
            self.logger.info("Containers stopped successfully")
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to stop containers: {e}")
            raise

    def restart(
        self,
        num_containers: int | None = None,
        cpus_per_container: int = 4,
        memory: str = "6G",
        wait_seconds: float = 60.0,
    ) -> list[int]:
        """Restart containers (stop then start).

        Stops any running containers and starts new ones with the specified
        configuration.

        停止所有正在运行的容器，然后使用指定配置启动新容器。

        Args:
            num_containers: Number of containers. If None, uses previous count.
            cpus_per_container: CPU cores per container.
            memory: Memory limit per container.
            wait_seconds: Seconds to wait after starting.

        Returns:
            List of port numbers for started containers.

        Raises:
            ValueError: If num_containers is None and no previous containers.
        """
        if num_containers is None:
            if not self._started_ports:
                raise ValueError(
                    "num_containers required when no previous containers started"
                )
            num_containers = len(self._started_ports)

        self.stop()
        return self.start(
            num_containers=num_containers,
            cpus_per_container=cpus_per_container,
            memory=memory,
            wait_seconds=wait_seconds,
        )

    def _get_compose_command(self) -> list[str] | None:
        """Get available docker compose command.

        Checks for 'docker compose' (v2) first, then falls back to 'docker-compose' (v1).

        首先检查 'docker compose'（v2），然后回退到 'docker-compose'（v1）。

        Returns:
            List of command parts, or None if docker compose not found.
        """
        try:
            subprocess.run(
                ["docker", "compose", "version"],
                check=True,
                capture_output=True,
            )
            return ["docker", "compose"]
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        if shutil.which("docker-compose"):
            try:
                subprocess.run(
                    ["docker-compose", "version"],
                    check=True,
                    capture_output=True,
                )
                return ["docker-compose"]
            except (subprocess.CalledProcessError, FileNotFoundError):
                pass

        return None

    def get_status(self) -> dict[str, Any]:
        """Get status of managed containers.

        获取管理容器的状态。

        Returns:
            Dictionary with container status information.
        """
        return {
            "project_name": self.project_name,
            "compose_file": self.compose_file,
            "compose_file_exists": os.path.exists(self.compose_file),
            "started_ports": self._started_ports,
            "num_containers": len(self._started_ports),
            "image": self.image,
            "base_port": self.base_port,
        }


def calculate_containers(
    cpus_per_container: int = 4,
    reserve_percentage: int = 10,
    min_containers: int = 2,
) -> tuple[int, int]:
    """Calculate optimal number of containers based on system resources.

    Determines how many containers can be started based on available CPU cores,
    reserving some cores for system processes.

    根据可用 CPU 核心确定可以启动多少容器，为系统进程保留一些核心。

    Args:
        cpus_per_container: CPU cores per container.
        reserve_percentage: Percentage of cores to reserve for system.
        min_containers: Minimum required containers.

    Returns:
        Tuple of (num_containers, available_cores).

    Raises:
        RuntimeError: If not enough cores for minimum containers.

    Example:
        >>> num, cores = calculate_containers(cpus_per_container=4)
        >>> print(f"Can start {num} containers with {cores} available cores")
    """
    total_cores = os.cpu_count()
    if total_cores is None:
        total_cores = 32

    reserved_cores = max(1, int(total_cores * reserve_percentage / 100))
    available_cores = total_cores - reserved_cores
    num_containers = available_cores // cpus_per_container

    if num_containers < min_containers:
        raise RuntimeError(
            f"Insufficient cores: {available_cores} available, "
            f"need {min_containers * cpus_per_container} for {min_containers} containers."
        )

    return num_containers, available_cores
