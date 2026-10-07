# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/29
# @maintainer: liutianyuan@enn.cn
#
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
import pickle

from ._base import PredictorBase
from ..utils.common import default

class StateSpacePredictor(PredictorBase):
    """Dynamic predictor based on state-space methods with delay support.
    
    状态空间预测器 - 支持延迟效应的动力学模型

    This predictor implements a state-space model that supports instantaneous
    dynamics, delayed control inputs, delayed state feedback, and disturbances.

    本预测器实现了支持瞬时动力学、延迟控制输入、延迟状态反馈和扰动的状态空间模型。

    Model Form:
        dx/dt = A*x(t) + B*u(t) + Σ E_i*u(t-τ_i) + Σ F_j*x(t-δ_j) + G*w(t)
        y(t)  = C*x(t) + D*u(t)
    
    Attributes:
        A, B, C, D, G: System matrices.
        E, F: Delay matrices for control and state respectively.
        control_delays: List of time delays for control inputs.
        state_delays: List of time delays for state feedback.
    """
    def __init__(self, name: str, config: Dict[str, Any]):
        """Initialize the state space predictor.

        初始化状态空间预测器

        Args:
            name: Unique name for the predictor.
            config: Configuration dictionary containing system matrices and
                delay parameters.
        """
        super().__init__(name, "state_space", config)
        self._parse_config()
        self._initialize_buffers()
        
        self.input_dim = self.A.shape[1]
        self.output_dim = self.config.get('output_dim', self.C.shape[0])
        self.state_dim = self.config.get('state_dim', self.A.shape[0])
        self.action_dim = self.config.get('action_dim', self.B.shape[1])
        self.disturbance_dim = self.config.get('disturbance_dim', 0)
        

    def _parse_config(self):
        """Parse configuration matrices and parameters.
        
        解析配置中的矩阵和参数
        """
        
        self.dtype = self.config.get('dtype', np.float32)
        
        # 矩阵
        self.A = np.array(self.config['A'], dtype=self.dtype)
        self.B = np.array(self.config.get('B', np.zeros((self.A.shape[0], 0))), dtype=self.dtype)
        self.C = np.array(self.config.get('C', np.eye(self.A.shape[0])), dtype=self.dtype)
        self.D = np.array(self.config.get('D', np.zeros((self.C.shape[0], self.B.shape[1]))), dtype=self.dtype)
        self.G = np.array(self.config.get('G', np.zeros((self.A.shape[0], self.A.shape[1]))), dtype=self.dtype)

        # 延迟项
        self.E = [np.array(m, dtype=self.dtype) for m in self.config.get('E', [])]
        self.F = [np.array(m, dtype=self.dtype) for m in self.config.get('F', [])]
        
        self.control_delays = self.config.get('control_delays', [])
        self.state_delays = self.config.get('state_delays', [])
        self.dt = self.config.get('dt', 0.01)
        
        # 验证维度
        if len(self.E) != len(self.control_delays) or len(self.F) != len(self.state_delays):
            raise ValueError("Delay matrices must correspond to delay time lists.")

    def _initialize_buffers(self):
        """Initialize history buffers based on maximum delay.
        
        根据最大延迟初始化历史数据缓冲区
        """
        max_control_delay = max(self.control_delays) if self.control_delays else 0
        max_state_delay = max(self.state_delays) if self.state_delays else 0
        
        max_delay = max(max_control_delay, max_state_delay)
        self.history_steps = int(np.ceil(max_delay / self.dt)) + 2

        self.state_history = deque([None] * self.history_steps, maxlen=self.history_steps)
        self.control_history = deque([None] * self.history_steps, maxlen=self.history_steps)
        self.disturbance_history = deque([None] * self.history_steps, maxlen=self.history_steps)
        
    def step(self, state: np.ndarray, action: np.ndarray, disturbances: Optional[np.ndarray] = None, bias: Optional[np.ndarray] = None):
        """Execute a single dynamic update step.

        执行一步动力学更新

        Args:
            state: Current state vector x(t).
            action: Control input vector u(t).
            disturbances: Optional disturbance vector w(t).
            bias: Optional bias vector added to the output.

        Returns:
            Tuple containing (next_state, next_output).
        """
        self._update_history(state, action, disturbances=disturbances)
        
        x_t = state
        u_t = action
        w_t = disturbances if disturbances is not None else np.zeros_like(x_t)
        
        # --- 计算状态导数 dx/dt ---
        # 瞬时项
        dx_dt = self.A @ x_t + self.G @ w_t
        if self.B.shape[1] > 0:
            dx_dt += self.B @ u_t
            
        # 延迟控制项
        for i, delay in enumerate(self.control_delays):
            u_delayed = self._get_delayed_value(self.control_history, delay)
            if u_delayed is not None:
                dx_dt += self.E[i] @ u_delayed
                
        # 延迟状态项
        for i, delay in enumerate(self.state_delays):
            x_delayed = self._get_delayed_value(self.state_history, delay)
            if x_delayed is not None:
                dx_dt += self.F[i] @ x_delayed

        # --- 欧拉积分 ---
        x_next = x_t + dx_dt * self.dt
        
        # --- 计算输出 y(t+dt) ---
        # bias 缺省保护：若未提供 bias，则默认 0（输出维度对齐）
        bias_vec = default(bias, np.zeros((self.C.shape[0],), dtype=self.dtype))
        bias_vec = np.asarray(bias_vec, dtype=self.dtype).reshape(-1)
        if bias_vec.size == 1:
            bias_vec = np.full((self.C.shape[0],), float(bias_vec.item()), dtype=self.dtype)
        if bias_vec.size != self.C.shape[0]:
            raise ValueError(f"bias 维度不匹配：收到 {bias_vec.size}，期望 {self.C.shape[0]}")

        y_next = self.C @ x_next + bias_vec
        if self.D.shape[1] > 0:
            y_next += self.D @ u_t
            
        return x_next, y_next

    def _update_history(self, state: np.ndarray, action: np.ndarray, disturbances: Optional[np.ndarray] = None):
        """Update state and control history buffers.
        
        更新状态和控制历史缓冲区
        """
        self.state_history.append(state)
        self.control_history.append(action)
        self.disturbance_history.append(disturbances)

    def _get_delayed_value(self, history: deque, delay: float) -> Optional[np.ndarray]:
        """Retrieve delayed value from history buffer.

        从历史缓冲区中获取延迟值
        
        Args:
            history: The history buffer (deque).
            delay: The time delay in seconds.

        Returns:
            The delayed value, or None if delay is invalid or history insufficient.
        """
        if delay <= 0: return None
        
        steps_ago = int(round(delay / self.dt))
        if 1 <= steps_ago < len(history):
            return history[-(steps_ago + 1)]
        return None

    def get_model_info(self) -> Dict[str, Any]:
        """Get model configuration information.
        
        获取模型信息
        """
        return {"config": self.config}

    @property
    def delta_time(self) -> float:
        """Get the time step interval.
        
        获取时间步长
        """
        return self.dt
    
    
    def save_model(self, filepath: str) -> bool:
        """Save model parameters to a file.

        保存模型
        
        Args:
            filepath: Target file path.

        Returns:
            True if successful.
        """
        state_dict = {
            'A': self.A,
            'B': self.B,
            'C': self.C,
            'D': self.D,
            'G': self.G,
            'E': self.E,
            'F': self.F,
            'control_delays': self.control_delays,
            'state_delays': self.state_delays,
            'dt': self.dt,
            'dtype': self.dtype,
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state_dict, f)
        return True
    
    def load_model(self, filepath: str) -> bool:
        """Load model parameters from a file.

        加载模型
        
        Args:
            filepath: Source file path.

        Returns:
            True if successful.
        """
        with open(filepath, 'rb') as f: 
            state_dict = pickle.load(f)
        for key, value in state_dict.items():
            setattr(self, key, value)
        # self._initialize_buffers()

        return True
    
    def get_status(self) -> Dict[str, Any]:
        """Get current model matrices.

        获取预测器状态
        
        Returns:
            Dictionary containing model matrices.
        """
        return {
            'A': self.A,
            'B': self.B,
            'C': self.C,
            'D': self.D,
            'G': self.G,
        }