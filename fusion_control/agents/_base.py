from ..core.base import ComponentBase
from ..core.datatypes import ComponentType, SystemState
from typing import Dict, Any, List
from abc import abstractmethod

from ..predictor._base import PredictorBase
from ..controller._base import ControllerBase

class AIAgentBase(ComponentBase):
    """AI智能体基类"""
    
    def __init__(self, name: str, agent_type: str, config: Dict[str, Any] = None):
        super().__init__(name, ComponentType.AI_AGENT, config)
        self.agent_type = agent_type
        self.llm_backend = config.get('llm_backend') if config else None
        self.knowledge_base = {}
        
    @abstractmethod
    def auto_modeling(self, system_description: str, historical_data: List[SystemState]) -> PredictorBase:
        """自动建模"""
        pass
        
    @abstractmethod
    def auto_tuning(self, controller: ControllerBase, performance_requirements: Dict[str, Any]) -> Dict[str, Any]:
        """自动调参"""
        pass
        
    @abstractmethod
    def generate_control_strategy(self, system_analysis: Dict[str, Any]) -> str:
        """生成控制策略"""
        pass
    
    @abstractmethod
    def system_diagnosis(self, system_data: Dict[str, Any]) -> Dict[str, Any]:
        """系统诊断"""
        pass