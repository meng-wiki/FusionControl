"""
FusionControl
=============

一个用于控制系统设计、仿真、评估和部署的集成框架。

核心模块:
- core: 定义了系统的核心基类和数据结构
- controller: 包含各种控制器实现
- simulator: 包含仿真器和仿真环境
- predictor: 包含用于系统辨识和预测的模型
- processor: 用于信号处理和特征提取
- estimator: 用于状态估计和性能评估
- system: 用于组装和管理整个集成系统
- tuner: 用于自动化参数调优

核心基类:
- ComponentBase: 所有组件的根基类
- ControllerBase: 控制器基类
- SimulatorBase: 仿真器基类和仿真环境
- PredictorBase: 预测器基类（模型）
- ProcessorBase: 处理器基类（信号处理）
- FilterBase: 滤波器基类
- AIAgentBase: AI智能体基类
- TunerBase: 调优器基类
- SystemBase: 系统组态基类
"""

from .core.base import ComponentBase
from .core.datatypes import (
    SystemState,
    ComponentType,
    ComponentStatus
)
from .controller._base import ControllerBase
from .simulator._base import SimulatorBase
from .predictor._base import PredictorBase
from .filter._base import FilterBase
from .agents._base import AIAgentBase
from .system._base import SystemBase


__all__ = [
    # Core
    'SystemState',
    'ComponentBase',
    'ComponentType',
    'ComponentStatus',
    # Base Classes
    'ControllerBase', 
    'SimulatorBase', 
    'PredictorBase',
    'FilterBase',
    'AIAgentBase',
    'SystemBase',
    'TunerBase',
]

# 设置matplotlib字体
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DengXian']
plt.rcParams['axes.unicode_minus'] = False


# 控制器
from .controller import PositionPID, MIMO_PositionPID, DeltaPID, MIMO_DeltaPID, LQRController, CEMController, SimpleMPCController, StandardMPCController, MPPIController, MPPIWilliamsController, ShootingController

# 仿真器
from .simulator import UniversalSimulator

# 预测器（原建模模块）
from .predictor import StateSpacePredictor, TimeSeriesPredictor

# 滤波器
from .filter import KalmanFilter, NoisyFilter

# 系统组态
from .system import UnitSystem

# 测量系统
# from .measurement import MeasurementSystem

# AI智能体
# from .agents import AIAgent

# 设置matplotlib字体
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DengXian']
plt.rcParams['axes.unicode_minus'] = False

__all__ = [
    # 核心基类
    'ComponentBase', 'SystemBase',
    'ControlBase', 'SimulatorBase', 'PredictorBase',
    'ProcessorBase', 'FilterBase', 'MeasurementBase', 'AIAgentBase',
    'SystemState',
    'ComponentType', 'ComponentStatus',
    
    # 系统组态
    'IntegratedControlSystem',
    
    # 控制器
    'PositionPID', 'MIMO_PositionPID', 'DeltaPID', 'MIMO_DeltaPID', 'LQRController', 'RLController',
    
    # 仿真器
    'UniversalSimulator',
    
    # 预测器
    'DynamicsPredictor', 'TimeSeriesPredictor',
    
    # 处理器
    'SignalProcessor',
    
    # 滤波器
    'KalmanFilter', 'NoisyFilter',
    
    # 测量系统
    'UnitSystem',
    
    # AI智能体
    'AIAgent',
] 