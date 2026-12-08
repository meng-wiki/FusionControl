#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/1/15
# @maintainer: dingsiqi@enn.cn
#
"""Predictor Backends Module.

This module provides backend capabilities for Docker container service access.
Currently implements container lifecycle management (Phase 1).

本模块提供 Docker 容器服务访问的后端功能。当前实现容器生命周期管理（第一阶段）。

Example:
    Using ContainerManager::

        from fusion_control.predictor.backends import ContainerManager

        manager = ContainerManager(base_port=2223)
        ports = manager.start(num_containers=4)
        # ... use containers ...
        manager.stop()
"""

from .container_manager import ContainerManager, calculate_containers

__all__ = [
    "ContainerManager",
    "calculate_containers",
]
