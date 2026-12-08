# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
"""Base class for all predictor components.

预测器基类模块 - 定义预测器接口
 
This module defines the abstract base class for all predictors (models) in the
FusionControl framework. Predictors are used to estimate future system states
given current states and actions.

本模块定义了FusionControl框架中所有预测器（模型）的抽象基类。预测器用于在给定
当前状态和动作的情况下估计未来的系统状态。
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, Optional
import numpy as np
import pandas as pd

from ..core import ComponentBase, ComponentType, SystemState

class PredictorBase(ComponentBase):
    """Abstract base class for state predictors.

    预测器基类 - 所有预测器模型的父类
    
    This class defines the standard interface for all prediction models, ensuring
    consistent behavior across different implementation types (e.g., analytical
    models, neural networks).

    本类定义了所有预测模型的标准接口，确保不同实现类型（如解析模型、神经网络）
    之间的行为一致性。

    Attributes:
        predictor_type: String identifier for the specific type of predictor.
        is_trained: Boolean flag indicating if the model has been trained.
    """
    
    def __init__(self, name: str, predictor_type: str, config: Dict[str, Any] = None):
        """Initialize the predictor.

        初始化预测器

        Args:
            name: Unique name for the predictor instance.
            predictor_type: Type identifier for the predictor.
            config: Configuration dictionary.
        """
        super().__init__(name, ComponentType.PREDICTOR, config)
        self.predictor_type = predictor_type
        self.is_trained = False
        self._parse_config()
        
    @abstractmethod
    def step(self, 
             current_state: Union[np.ndarray, pd.DataFrame], 
             action: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame, Tuple[np.ndarray, np.ndarray]]:
        """Execute a single prediction step.

        执行单步预测
        
        Args:
            current_state: Current system state.
            action: Control action applied to the system.

        Returns:
            Predicted next state. If state and observation are the same, returns
            a single array/dataframe. If they differ, returns a tuple of
            (state, observation).
        """
        pass

    def feedforward(self, 
                    observation: np.ndarray, 
                    target: np.ndarray) -> np.ndarray:
        """Calculate feedforward control signal.

        计算前馈控制信号
        
        Predicts the control action required to achieve the target state/observation
        given the current observation.
        
        根据当前观测值和目标值，预测未来单步或多步控制量（前馈信号）。

        Args:
            observation: Current observation.
            target: Target observation.

        Returns:
            Predicted control action (feedforward signal).
        """
        pass
    
    def predict(self, 
                n_steps: int = 1,
                state: Union[np.ndarray, pd.DataFrame] = None, 
                action: Union[np.ndarray, pd.DataFrame] = None,
                observation: Union[np.ndarray, pd.DataFrame] = None,
                known: Union[np.ndarray, pd.DataFrame] = None) -> Union[np.ndarray, pd.DataFrame, Tuple[np.ndarray, np.ndarray]]:
        """Predict future states for multiple steps.

        多步状态预测
        
        Args:
            n_steps: Number of steps to predict. Defaults to 1.
            state: Initial state.
            action: Sequence of control actions.
            observation: Initial observation.
            known: Known future disturbances or external variables.

        Returns:
            Predicted states/observations for the requested number of steps.
        """    
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and metadata.

        获取模型信息
        
        Returns:
            Dictionary containing model details.
        """
        pass 
    
    @abstractmethod
    def _parse_config(self) -> None:
        """Parse configuration parameters.

        解析配置参数
        """
        pass
    
    def save_model(self, filepath: str) -> bool:
        """Save the model to a file.

        保存模型
        
        Args:
            filepath: Path where the model should be saved.

        Returns:
            True if save was successful, False otherwise.
        """
        pass
    
    def load_model(self, filepath: str) -> bool:
        """Load the model from a file.

        加载模型
        
        Args:
            filepath: Path to the model file.

        Returns:
            True if load was successful, False otherwise.
        """
        pass
    
    def reset(self) -> None:
        """Reset the predictor state.

        重置预测器
        """
        pass
    
    def initialize(self) -> bool:
        """Initialize the predictor for operation.

        初始化预测器
        
        Returns:
            True if initialization was successful.
        """
        pass
    
    def get_status(self) -> Dict[str, Any]:
        """Get current predictor status.

        获取预测器状态
        
        Returns:
            Dictionary containing status information.
        """
        pass
    
    def _step(self, current_state: Union[np.ndarray, pd.DataFrame], action: Union[np.ndarray, pd.DataFrame]) -> SystemState:
        """Internal step method returning SystemState.

        内部单步执行方法
        
        Wraps the standard step method to input/output SystemState objects (if needed).

        Args:
            current_state: Current state.
            action: Action applied.

        Returns:
            Predicted next SystemState.
        """
        current_state = SystemState(current_state)
        # action = SystemAction(action)
        return self.step(current_state, action)
        