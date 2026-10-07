# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Type, Union
import os
from collections import deque

try:
    from ._base import PredictorBase
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from _base import PredictorBase

class TimeSeriesPredictor(PredictorBase):
    """Neural network-based time series predictor.

    时序神经网络预测器 - 基于神经网络的序列预测模型

    This predictor maintains a history of states and actions internally and uses
    it to prepare inputs for sequence models (e.g., LSTM, Transformer). It
    automatically handles warm-up periods until sufficient history data is collected.

    该预测器在内部维护一个状态和动作的历史记录，并使用它来为序列模型（如LSTM）
    准备输入。它会自动预热，直到收集到足够的历史数据才开始预测。

    Attributes:
        model: The underlying PyTorch neural network model.
        is_trained: Boolean flag indicating if the model is trained.
        input_len: Length of input sequence history required.
        prediction_len: Length of prediction horizon.
    """
    
    def __init__(self, name: str,  
                 Model: Optional[Union[Type[nn.Module], nn.Module]] = None, 
                 config: Dict[str, Any] = None):
        """Initialize the time series predictor.

        初始化时序预测器

        Args:
            name: Unique name for the predictor.
            Model: PyTorch model class, instance, or path.
            config: Configuration dictionary.
        """
        super().__init__(name, "TimeSeries", config)
        self.model: Optional[nn.Module] = None
        self.Model = Model
        self.reset() # 初始化缓冲区
        
        self.load_model()

    def load_model(self) -> bool:
        """Initialize and load the underlying neural network model.

        初始化，创建或加载 model 模型
        
        Handles various ways of providing the model:
        1. Existing instance
        2. Class to instantiate
        3. Path to saved model
        4. Config-defined path
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            # 确定 model 输入类型
            self.model_type = self._determine_model_type(self.Model)
            
            success = False
            
            if self.model_type == 'instance':
                # 情况1: 直接使用已实例化的模型
                self.logger.info("使用提供的 model 实例。")
                success = self._load_from_instance(self.Model)
                
            elif self.model_type == 'class':
                # 情况2: 从类实例化，可选择性加载权重
                self.logger.info("从提供的 model 类实例化模型。")
                success = self._load_from_class(self.Model, self.model_path)
                
            elif self.model_type == 'path':
                # 情况3: model 参数本身就是路径
                self.logger.info(f"从 model 参数指定的路径加载模型: {self.Model}")
                success = self._load_from_path(self.Model)
                
            elif self.model_type == 'none':
                # 情况4: 从配置中的路径加载
                if self.model_path:
                    self.logger.info(f"从配置中的路径加载模型: {self.model_path}")
                    success = self._load_from_path(self.model_path)
                else:
                    self.logger.error("未提供 model 或模型路径。")
                    success = False
            else:
                self.logger.error(f"不支持的 model 类型: {type(self.Model)}")
                success = False

            if success and self.model is not None:
                try:
                    self.model.eval()
                except Exception as e:
                    self.logger.error(f"启动模型推理模式失败: {e}")
                self.is_initialized = True
                return True
            else:
                self.logger.error(f"RL Controller '{self.name}' 初始化失败。")
                self.is_initialized = False
                return False

        except Exception as e:
            self.logger.error(f"初始化 RL Controller '{self.name}' 失败: {e}")
            self.is_initialized = False
            return False
        
    def _determine_model_type(self, model_input) -> str:
        """Determine the type of model input provided.
        
        确定 model 输入的类型
        
        Args:
            model_input: The model input argument.
            
        Returns:
            One of 'class', 'instance', 'path', or 'none'.
        """
        if model_input is None:
            return 'none'
        elif isinstance(model_input, str):
            return 'path'
        elif isinstance(model_input, nn.Module):
            return 'instance'
        elif isinstance(model_input, type) and issubclass(model_input, nn.Module):
            return 'class'
        else: #处理其他类型的实例
            return 'instance'
        
    def _load_from_path(self, model_path: str) -> bool:
        """Load model from a file path.

        从文件路径加载模型
        
        Args:
            model_path: Path to the model file.
            
        Returns:
            True if successful.
        """
        if not os.path.exists(model_path):
            self.logger.error(f"模型文件未找到: {model_path}")
            return False
        
        try:
            # PyTorch 模型文件 (weights_only=False for full model objects)
            self.model = torch.load(model_path, map_location=self.device, weights_only=False)
            self.logger.info(f"成功从 '{model_path}' 加载完整模型。")
            return True
                
        except Exception as e:
            self.logger.error(f"从 {model_path} 加载模型失败: {e}")
            return False

    def _load_from_class(self, model_class: Type[nn.Module], weights_path: Optional[Union[str, list]] = None) -> bool:
        """Instantiate model from class and optionally load weights.

        从 model 类实例化模型
        
        Args:
            model_class: The model class.
            weights_path: Path to weights file (optional).
            
        Returns:
            True if successful.
        """
        # 1. 实例化模型
        try:
            self.model = model_class(self.model_config)
            # 优先尝试直接加载 PyTorch 模型状态
            self.logger.info(f"尝试从检查点直接加载模型状态: {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
            self.is_trained = True
            self.logger.info(f"成功从 '{weights_path}' 加载权重。")
            self.reset()
            return True
        except Exception as e_load_dict:
            self.logger.warning(f"直接加载权重失败或路径为列表: {e_load_dict}。将尝试使用模型的自定义 'load_model' 方法。")

            # 如果直接加载失败，并且模型有自定义的load_model方法，则尝试该方法
            if hasattr(self.model, 'load_model') and callable(getattr(self.model, 'load_model')):
                self.logger.info(f"正在使用模型的自定义 'load_model' 方法。")
                try:
                    # 假设模型的load_model方法会处理所有加载逻辑
                    if self.model.load_model():
                        self.is_trained = True
                        self.logger.info(f"模型成功使用自定义 'load_model' 方法从 {weights_path} 加载。")
                        self.reset()
                        return True
                    else:
                        self.logger.error(f"模型自定义的 'load_model' 方法返回失败。")
                        return False
                except Exception as e_custom_load:
                    self.logger.error(f"调用模型自定义的 'load_model' 方法时出错: {e_custom_load}", exc_info=True)
                    return False
            else:
                self.logger.error("直接加载失败，且未找到可用的自定义 'load_model' 方法。模型加载失败。")
                return False
            
    def _load_from_instance(self, model_instance: nn.Module) -> bool:
        """Use an existing model instance.

        使用已经实例化的 model 模型
        
        Args:
            model_instance: The existing model instance.
            
        Returns:
            True if successful.
        """
        try:
            self.model = model_instance
            self.logger.info(f"成功使用提供的 model 实例: {type(model_instance).__name__}")
            return True
        except Exception as e:
            self.logger.error(f"使用 model 实例失败: {e}")
            return False
        
    def _parse_config(self):
        """Parse configuration parameters.

        解析配置
        """
        self.model_path = self.config.get('model_path')
        self.device = torch.device(self.config.get('device', 'cpu'))
        
        # 模型相关配置，可以被加载的模型文件覆盖
        self.model_config = self.config.get('model_config', {})
        self.state_dim = self.model_config.get('state_dim')
        self.action_dim = self.model_config.get('action_dim')
        self.output_dim = self.model_config.get('output_dim')
        self.observation_dim = self.model_config.get('observation_dim')
        self.known_dim = self.model_config.get('known_dim')
        self.input_len = self.model_config.get('input_len', 1)
        self.prediction_len = self.model_config.get('prediction_len', 1)

    def _initialize_buffers(self):
        """Initialize history buffers.

        根据输入长度初始化数据缓冲区
        """
        self.state_history = deque(maxlen=self.input_len)
        self.action_history = deque(maxlen=self.input_len)
        self.observation_history = deque(maxlen=self.input_len)
        self.known_history = deque(maxlen=self.input_len)


    def update_history(self, 
                       state: np.ndarray, 
                       action: Optional[np.ndarray] = None,
                       observation: Optional[np.ndarray] = None,
                       known: Optional[np.ndarray] = None):
        """Update internal history buffers with new data.

        手动更新状态、动作、观察和知识的历史记录
        
        Args:
            state: State array.
            action: Action array.
            observation: Observation array.
            known: Known external variables array.
        """
        # 保证 state 是 2D array 以便统一处理
        if state.ndim == 1:
            state = state.reshape(1, -1)
        if observation is not None and observation.ndim == 1:
            observation = observation.reshape(1, -1)
        if known is not None and known.ndim == 1:
            known = known.reshape(1, -1)
        

        if action is not None:
            if action.ndim == 1:
                action = action.reshape(1, -1)
            # 验证 state 和 action 的步数是否匹配
            if state.shape[0] != action.shape[0]:
                self.logger.warning(
                    f"State steps ({state.shape[0]}) and action steps ({action.shape[0]}) do not match. "
                    "Action history might be misaligned."
                )

        # 逐行添加到 deque 中，这样 len() 就能正确反映步数
        for i in range(state.shape[0]):
            self.state_history.append(state[i])
            if self.action_history is not None and action is not None:
                self.action_history.append(action[i])
            if self.observation_history is not None and observation is not None:
                self.observation_history.append(observation[i])
            if self.known_history is not None and known is not None:
                self.known_history.append(known[i])
        

    def save_model(self, filepath: str) -> bool:
        """Save model state to a file.

        保存模型状态（权重和配置）
        
        Args:
            filepath: Path to save the model.
            
        Returns:
            True if successful.
        """
        if not self.model or not self.is_trained:
            self.logger.warning("No trained model to save.")
            return False
        try:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'model_config': self.model_config
            }, filepath)
            self.logger.info(f"Model saved to {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save model to {filepath}: {e}", exc_info=True)
            return False

    def step(self, 
             state: np.ndarray, 
             action: Optional[np.ndarray] = None,
             observation: Optional[np.ndarray] = None,
             known: Optional[np.ndarray] = None) -> np.ndarray:
        """Perform multi-step prediction using the model.

        使用模型进行多步预测
        
        Receives current state and action, uses internal history for prediction.
        Returns zeros during warm-up phase when history is insufficient.
        
        接收当前状态和动作，使用内部历史数据进行预测。
        在历史数据不足时，会进行预热，返回零值。
        
        Args:
            state: Current state.
            action: Current action.
            observation: Current observation.
            known: Known future information.
            
        Returns:
            Predicted next state(s) and observation(s).
        """
        if not self.model:
            raise ValueError("Model is not loaded, cannot perform step. Returning zeros.")
        
        if state is not None and state.shape[-1] != self.state_dim:
            raise ValueError(f"State dimension mismatch. Expected {self.state_dim}, but got {state.shape[-1]}.")
        if action is not None and action.shape[-1] != self.action_dim:
            raise ValueError(f"Action dimension mismatch. Expected {self.action_dim}, but got {action.shape[-1]}.")
        if observation is not None and observation.shape[-1] != self.observation_dim:
            raise ValueError(f"Observation dimension mismatch. Expected {self.observation_dim}, but got {observation.shape[-1]}.")
        if known is not None and known.shape[-1] != self.known_dim:
            raise ValueError(f"known dimension mismatch. Expected {self.known_dim}, but got {known.shape[-1]}.")
            
        # 更新历史记录
        self.update_history(state, action, observation, known)

        # 检查是否有足够的历史数据来进行预测
        if len(self.state_history) < self.input_len:
            raise ValueError(f"Warming up... {len(self.state_history)}/{self.input_len} steps collected.")

        try:
            model_input = [self.state_history, self.action_history, self.observation_history, self.known_history]
            
            with torch.no_grad():
                # 模型输出的维度是 (batch, prediction_steps, output_size)
                next_states,observation = self.model.infer(model_input)
            
            # 返回 (prediction_steps, state_dim) 的numpy数组
            if next_states is not None:
                return next_states, observation
            else:
                return observation, observation
            
        except Exception as e:
            raise ValueError(f"TS inference failed: {e}")
    
    def feedforward(self, observation: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Calculate steady-state control action (feedforward signal).

        根据当前观测值和目标值，预测稳态控制量（前馈信号）
        
        Args:
            observation: Current observation.
            target: Target value.
            
        Returns:
            Predicted feedforward action.
        """
        if not self.model:
            raise ValueError("Model is not loaded, cannot perform feedforward. Returning zeros.")

        if observation.shape[-1] != self.observation_dim:
            raise ValueError(f"Observation dimension mismatch. Expected {self.observation_dim}, but got {observation.shape[-1]}.")
        if target.shape[-1] != self.action_dim:
            raise ValueError(f"Target dimension mismatch. Expected {self.action_dim}, but got {target.shape[-1]}.")
        
        model_input = [self.state_history, self.action_history, self.observation_history, self.known_history]

        try:
            model_input = [self.state_history, self.action_history, self.observation_history, self.known_history]
            
            with torch.no_grad():
                # 模型输出的维度是 (batch, prediction_steps, output_size)
                feedforward = self.model.feedforward(model_input)
            
            # 返回 (prediction_steps, action_dim) 的numpy数组
            return feedforward
        except Exception as e:
            raise ValueError(f"TS feedforward failed: {e}")
    
    def reset(self):
        """Reset internal state and history buffers.

        重置内部状态，清空历史记录，为新一轮预测做准备
        """
        self._initialize_buffers()
        self.logger.info("TimeSeriesPredictor has been reset.")

    def get_model_info(self) -> Dict[str, Any]:
        """Get model configuration information.

        获取模型信息
        """
        return {"config": self.model_config}
