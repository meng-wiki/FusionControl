# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""Base class for system configuration.

系统基类 - 整体系统组态管理

This module defines the abstract base class for systems in the FusionControl framework.
It manages component registration, initialization, and data flow pipelines.

本模块定义了 FusionControl 框架中系统的抽象基类。它管理组件注册、初始化和数据流管道。
"""

from typing import Dict, Any, Optional, List, Tuple
from collections import defaultdict
from abc import abstractmethod
import numpy as np

from ..core import ComponentBase
from ..core import ComponentType, SystemState, ComponentStatus
from ..controller import BaseController
from ..operator import build_operator_pipeline

class SystemBase(ComponentBase):
    """Base class for overall system configuration management.

    系统基类 - 整体系统组态管理

    This class serves as the foundation for defining complex control systems composed of
    multiple interacting components. It handles component lifecycle management,
    state tracking, and data processing pipelines.

    该类作为定义由多个交互组件组成的复杂控制系统的基础。它处理组件生命周期管理、
    状态跟踪和数据处理管道。

    Attributes:
        components: Dictionary of registered components.
        system_state: Current state of the system.
        control_loop_active: Flag indicating if the control loop is running.
        action_pipeline: Pipeline for processing actions.
        observation_pipeline: Pipeline for processing observations.
    """
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        """Initialize the system base.

        初始化系统基类

        Args:
            name: System name.
            config: Configuration dictionary.
        """
        super().__init__(name, ComponentType.SYSTEM, config)
        self.components: Dict[str, ComponentBase] = {}
        self.system_state: Optional[SystemState] = None
        self.control_loop_active = False
        self._history = defaultdict(list)
        self._build_operator_pipelines()

    def initialize(self) -> bool:
        """Initialize the system.

        初始化系统

        Returns:
            True if initialization is successful.
        """
        return True

    def add_component(self, component: ComponentBase):
        """Add a component to the system.

        添加组件到系统

        Args:
            component: Component instance to add.

        Raises:
            ValueError: If a component with the same name already exists.
        """
        if component.name in self.components:
            raise ValueError(f"Component with name '{component.name}' already exists in the system.")
        
        self.components[component.name] = component
        self.logger.info(f"Added component: {component.name} ({component.component_type.value})")
    
    def remove_component(self, component_name: str):
        """Remove a component from the system.

        从系统移除组件

        Args:
            component_name: Name of the component to remove.

        Returns:
            False if component not found, None otherwise.
        """
        if component_name in self.components:
            del self.components[component_name]
            self.logger.info(f"Removed component: {component_name}")
        else: 
            self.logger.warning(f"Component with name '{component_name}' not found in the system.")
            return False
    
    def get_component(self, component_name: str) -> Optional[ComponentBase]:
        """Get a specific component by name.

        获取指定组件

        Args:
            component_name: Name of the component.

        Returns:
            The component instance if found, else None.
        """
        return self.components.get(component_name)
    
    def initialize_all_components(self) -> bool:
        """Initialize all registered components.

        初始化所有组件

        Returns:
            True if all components initialized successfully, False otherwise.
        """
        success = True
        for component in self.components.values():
            if not component.initialize():
                success = False
                self.logger.error(f"Failed to initialize component: {component.name}")
        return success

    def run_train(self, controller: BaseController, data: Dict[str, Any]) -> bool:
        """Run training process.

        运行训练过程

        Args:
            controller: Controller to train.
            data: Training data.

        Returns:
            Status of the operation (NotImplemented).
        """
        pass
    
    def run_valid(self, controller: BaseController, data: Dict[str, Any]) -> bool:
        """Run validation process.

        运行验证过程

        Args:
            controller: Controller to validate.
            data: Validation data.

        Returns:
            Status of the operation (NotImplemented).
        """
        pass
    
    def run_deploy(self, controller: BaseController, data: Dict[str, Any]) -> bool:
        """Run deployment process.

        运行部署过程

        Args:
            controller: Controller to deploy.
            data: Deployment configuration/data.

        Returns:
            Status of the operation (NotImplemented).
        """
        pass


    def record(self, **kwargs):
        """Unified method to record history data.

        统一记录历史数据的方法

        Args:
            **kwargs: Key-value pairs of data to record.
        """
        for k, v in kwargs.items():
            self._history[k].append(v)

    @property
    def history(self) -> Dict[str, np.ndarray]:
        """Get recorded history as numpy arrays.

        获取作为 numpy 数组的历史记录

        Returns:
            Dictionary mapping keys to numpy arrays of history data.
        """
        return {k: np.array(v) for k, v in self._history.items()}

    def reset_history(self):
        """Reset the system history buffer.

        重置系统历史缓冲区
        """
        self._history.clear()

    def _build_operator_pipelines(self):
        """Build operator pipelines for observations and actions.

        构建观测和动作的操作符管道

        Constructs pipelines based on configuration to preprocess data entering
        and leaving the system.
        """
        # 默认操作符
        default_action_operators = [{"name": "extract2numpy", "params": {"keys": self.config.get('action_names', None)}}]
        default_observation_operators = [{"name": "extract2numpy", "params": {"keys": self.config.get('observation_names', None)}}]
        
        # 合并用户配置的操作符
        action_operators = default_action_operators + self.config.get('action_operators', [])
        observation_operators = default_observation_operators + self.config.get('observation_operators', [])
        # 构建 Pipeline
        self.action_pipeline = build_operator_pipeline(action_operators)
        self.observation_pipeline = build_operator_pipeline(observation_operators)
        
        self.logger.debug(f"Observation pipeline: {len(observation_operators)} operators")
        self.logger.debug(f"Action pipeline: {len(action_operators)} operators")
