# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: shiguoyang@enn.cn
#
r"""Base trainer class for FusionControl framework.

训练器基类模块 - 所有训练器的抽象接口

This module defines the abstract base class for all trainers in the FusionControl
framework. It provides a standardized interface for training reinforcement learning
agents, managing training sessions, and handling model persistence.

本模块定义了FusionControl框架中所有训练器的抽象基类。它提供了训练强化学习智能体、
管理训练会话和处理模型持久化的标准化接口。

Directory Structure:
    The trainer automatically creates a structured directory for each training session::
    
        {save_dir}/{name}_{YYYYMMDD_HHMM}/
        ├── checkpoints/       # Training checkpoints
        ├── best/              # Best model (model.zip or checkpoint/)
        ├── latest/            # Latest model (model.zip or checkpoint/)
        ├── exported/          # Exported models (torch/onnx/trt)
        └── logs/              # Training logs

Example:
    Creating a custom trainer by inheriting from TrainerBase

    .. code-block:: python

        from fusion_control.trainer import TrainerBase
        from fusion_control.core import ComponentType
        
        class MyCustomTrainer(TrainerBase):
            def __init__(self, name: str, config: dict):
                super().__init__(name, ComponentType.TRAINER, config)
            
            def setup_environment(self, simulator):
                # Setup training environment
                return env
            
            def setup_algorithm(self, algorithm):
                # Setup RL algorithm
                return model
            
            def train(self, **kwargs):
                # Training logic
                return {'success': True}

"""

from abc import ABC, abstractmethod
from typing import Dict, Any
from datetime import datetime
import os
from ..core import ComponentBase, ComponentType, ComponentStatus


class TrainerBase(ComponentBase, ABC):
    r"""Abstract base class for all trainers in FusionControl framework.
    
    训练器基类 - 所有训练器的根基类
    
    This class provides the foundational interface for training reinforcement learning
    agents. It handles common functionality such as directory management, model
    persistence, and training session management.
    
    本类提供了训练强化学习智能体的基础接口。它处理目录管理、模型持久化和训练
    会话管理等通用功能。
    
    Attributes:
        name: The unique identifier for the trainer instance.
        component_type: The type of the component (TRAINER).
        config: Configuration dictionary for the trainer.
        is_training: Boolean flag indicating if training is in progress.
        total_timesteps: Total number of training timesteps completed.
        save_dir: Directory path for saving training artifacts.
        logger: Logger instance for the trainer.
    
    Example:
        Using TrainerBase in a training pipeline:
        
        .. code-block:: python
        
            trainer = MyCustomTrainer(
                name='ppo_trainer',
                config={
                    'save_dir': './models',
                    'learning_rate': 3e-4,
                    'total_timesteps': 100000
                }
            )
            
            # Train the model
            results = trainer.train()
            
            # Save the model
            trainer.save_model('./models/final_model.zip')
            
            # Get training status
            status = trainer.get_status()

    """
    
    def __init__(self, name: str, component_type: ComponentType.TRAINER, config: Dict[str, Any]):
        """Initialize the trainer base.
        
        Args:
            name: A unique identifier for the trainer instance. This will be
                used as part of the directory name for saving training artifacts.
            component_type: The type category of the component. Should be
                ComponentType.TRAINER for trainer instances.
            config: Configuration dictionary for the trainer. Supports:
            
                - 'save_dir': Base directory for saving training artifacts.
                  Defaults to './models'.
                - Additional trainer-specific configuration options.

        """
        super().__init__(name, component_type, config)
        
        # Initialize training state
        self.is_training = False
        self.total_timesteps = 0
        
        # save_dir_exact keeps the caller-chosen run name (seed and config hash).
        exact = self.config.get("save_dir_exact")
        if exact:
            self.save_dir = str(exact)
        else:
            base_save_dir = self.config.get('save_dir', './models')
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            self.save_dir = os.path.join(base_save_dir, f"{name}_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.logger.info(f"Trainer '{self.name}' initialized, save_dir: {self.save_dir}")


    def initialize(self) -> bool:
        """Initialize the trainer.
        
        初始化训练器
        
        Returns:
            bool: True if initialization is successful.
        """
        return True
        
    #@abstractmethod
    def setup_environment(self, simulator: Any) -> Any:
        """Setup the training environment.
        
        设置训练环境
        
        Args:
            simulator: The simulator or environment instance.
        
        Returns:
            The configured environment for training.
        
        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError

    #@abstractmethod
    def setup_algorithm(self, algorithm: Any) -> Any:
        """Setup the RL algorithm/model.
        
        设置强化学习算法
        
        Args:
            algorithm: The RL algorithm class or instance.
        
        Returns:
            The configured algorithm/model for training.
        
        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError
    
    # @abstractmethod
    def train(self, **kwargs) -> Dict[str, Any]:
        """Execute the training process.
        
        执行训练过程
        
        Args:
            **kwargs: Additional training parameters.
        
        Returns:
            Dict containing training results and metrics.
        
        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError

    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Execute training process (callable interface).
        
        执行训练过程（可调用接口）
        
        Args:
            **kwargs: Additional training parameters.
        
        Returns:
            Dict containing training results and metrics.
        """
        return self.train(**kwargs)


    def evaluate(self, **kwargs) -> Dict[str, Any]:
        """Evaluate the trained model.
        
        评估训练好的模型
        
        Args:
            **kwargs: Evaluation parameters.
        
        Returns:
            Dict containing evaluation metrics.
        """
        pass

    def save_model(self, filepath: str = None) -> bool:
        """Save the trained model to disk.
        
        保存训练好的模型
        
        Args:
            filepath: Path to save the model. If None, uses default save_dir.
        
        Returns:
            bool: True if save is successful.
        """
        pass

    def load_model(self, filepath: str) -> bool:
        """Load a pre-trained model from disk.
        
        加载预训练模型
        
        Args:
            filepath: Path to the saved model.
        
        Returns:
            bool: True if load is successful.
        """
        pass

    def get_status(self) -> Dict[str, Any]:
        """Get current trainer status information.
        
        获取训练器状态信息
        
        Returns:
            Dict containing trainer status and training progress.
        """
        base_status = super().get_status()
        training_status = {
            'is_training': self.is_training,
            'total_timesteps': self.total_timesteps,
        }
        return {**base_status, **training_status} 