# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Core module for FusionControl framework.

核心模块 - FusionControl框架的核心组件

This module contains the fundamental base classes and data structures that form
the foundation of the FusionControl framework. It provides abstract base classes
for building control system components and standardized data structures for
state representation and task management.

本模块包含构成FusionControl框架基础的基本基类和数据结构。它提供了用于构建控制系统
组件的抽象基类，以及用于状态表示和任务管理的标准化数据结构。

Example:
    Basic usage of core components::

        from fusion_control.core import ComponentBase, SystemState, TaskConfig

        # Create a system state
        state = SystemState(
            timestamp=0.0,
            vector=np.array([1.0, 2.0, 3.0]),
            names=['x', 'y', 'z']
        )

        # Create a task configuration
        config = TaskConfig(
            task_name='control_task',
            max_steps=1000,
            dt=0.01
        )
"""

from .datatypes import (
    SystemState,
    TaskResult,
    TaskConfig,
    ComponentType,
    ComponentStatus
)

from .base import ComponentBase

__all__ = [
    'ComponentBase',
    'SystemState',
    'TaskResult',
    'TaskConfig',
    'ComponentType',
    'ComponentStatus'
]
