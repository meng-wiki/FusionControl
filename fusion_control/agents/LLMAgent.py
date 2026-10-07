from typing import Dict, Any, List
from ..core.datatypes import SystemState
from ..predictor._base import PredictorBase
from ..controller._base import ControllerBase

from ._base import AIAgentBase


class AIAgent(AIAgentBase):
    """LLM智能体"""
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        super().__init__(name, "LLM", config)
        
    def auto_modeling(self, system_description: str, historical_data: List[SystemState]) -> PredictorBase:
        """自动建模"""
        pass
        
    def auto_tuning(self, controller: ControllerBase, performance_requirements: Dict[str, Any]) -> Dict[str, Any]:
        """自动调参"""
        pass