#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Sum (weighted fusion) controller for FusionControl framework.

融合控制器（Sum Controller）- FusionControl 框架中的控制器融合实现

This module implements a simple controller fusion strategy: it queries multiple
sub-controllers and fuses their outputs by a weighted sum.

本模块实现一种简单的控制器融合策略：对多个子控制器分别计算动作，然后按权重加权求和得到最终动作。

Supported action formats:
    - numpy array actions: element-wise weighted sum (requires consistent shapes; otherwise uses min length)
    - dict actions: fuses only common keys, and sums numeric/array values by weights

Example:
    Create a fusion controller::

        from fusion_control.controller import PositionPID, Sb3Controller, SumController

        pid_ctrl = PositionPID(name="pid", config={...})
        rl_ctrl = Sb3Controller(name="rl", config={...})

        sum_ctrl = SumController(
            name="sum_ctrl",
            controllers=[pid_ctrl, rl_ctrl],
            config={
                "controller_weights": [0.7, 0.3],
                "clip_output": True,
                "action_low": -2.0,
                "action_high": 2.0,
            },
        )
        action = sum_ctrl.step(observation, target)
"""
from typing import Dict, Any, Optional, List, Union
import numpy as np

from .base_controller import BaseController
from ..utils.logger import init_logger


class SumController(BaseController):
    """Sum (weighted fusion) controller.

    融合控制器：按权重将多个子控制器的动作相加/融合。
    
    Features:
        - Fuse an arbitrary number of sub-controllers
        - Per-controller weights
        - Supports numpy-array actions and dict actions (common keys)
        - Optional output clipping

    配置要点（config）:
        - controller_weights: list/array of weights (length must match number of controllers)
        - clip_output: whether to clip fused numpy-array action (default True)
        - action_low/action_high: clipping bounds when `clip_output` is True
        - dtype: numeric dtype for internal computations (default np.float32)
    """
    
    def __init__(
        self, 
        name: str, 
        controllers: List[BaseController],
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize SumController.

        初始化融合控制器。
        
        Args:
            name: Controller instance name.
            controllers: List of sub-controllers to fuse.
            config: Optional configuration dictionary. Common keys:
                - controller_weights: list/array of per-controller weights
                - clip_output: whether to clip fused numpy-array actions (default True)
                - action_low/action_high: clip bounds
                - dtype: numpy dtype

        Raises:
            ValueError: If number of controllers and number of weights mismatch.
        """
        
        # 融合特定配置
        self.name = name
        self.config = config
        self.controllers = []
        self.dtype = self.config.get('dtype', np.float32)
        self.controller_weights = np.array(self.config.get('controller_weights', [1.0] * len(controllers)), dtype=self.dtype)
        self.clip_output = self.config.get('clip_output', True)
        self.action_low = np.array(self.config.get('action_low', -np.inf), dtype=self.dtype)
        self.action_high = np.array(self.config.get('action_high', np.inf), dtype=self.dtype)
        
        # 
        if len(controllers) != len(self.controller_weights):
            raise ValueError("控制器数量和权重数量不一致")

        # 添加传入的控制器
        for ctrl in controllers:
            self.controllers.append(ctrl)
        
        self.logger = init_logger(f"{self.__class__.__name__}.{self.name}")
        self.logger.info(f"SumController '{self.name}' initialized with {len(self.controllers)} controllers")
    
    
    def policy(self, observation: np.ndarray, target: np.ndarray, 
               info: Optional[Dict[str, Any]] = None) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Compute fused control action.
        
        计算融合后的控制动作（对子控制器输出按权重求和）。
        
        Args:
            observation: Current observation.
            target: Target/reference.
            info: Optional extra information.
            
        Returns:
            fused_action: Fused action. Type depends on sub-controllers:
                - np.ndarray if sub-actions are arrays
                - dict if sub-actions are dicts (common keys fused)
        """
        if not self.controllers:
            self.logger.warning("没有子控制器，返回零动作")
            return np.zeros(self.action_dim, dtype=self.dtype)
        
        # 收集所有子控制器的动作
        actions = []
        for ctrl in self.controllers:
            try:
                action = ctrl.policy(observation, target, info)
                actions.append(action)
            except Exception as e:
                self.logger.error(f"控制器 '{ctrl.name}' 计算失败: {e}")
                actions.append(None)
        
        # 融合动作
        fused_action = self._fuse_actions(actions, self.controller_weights)
        
        # 限幅
        if self.clip_output and isinstance(fused_action, np.ndarray):
            fused_action = np.clip(
                fused_action,
                self.action_low,
                self.action_high
            )
        
        return fused_action
    
    def _fuse_actions(
        self, 
        actions: List[Union[np.ndarray, Dict[str, Any], None]], 
        weights: List[float]
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Fuse multiple actions by weights.

        融合多个动作（按权重）。
        
        Args:
            actions: List of actions (np.ndarray / dict / None).
            weights: List/array of weights.
            
        Returns:
            Fused action (np.ndarray or dict).
        """
        # 过滤掉 None
        valid_pairs = [(a, w) for a, w in zip(actions, weights) if a is not None]
        
        first_action = valid_pairs[0][0]
        
        # 判断动作类型
        if isinstance(first_action, dict):
            return self._fuse_dict_actions(valid_pairs)
        else:
            return self._fuse_array_actions(valid_pairs)
    
    def _fuse_array_actions(
        self, 
        action_weight_pairs: List[tuple]
    ) -> np.ndarray:
        """Fuse numpy-array actions.

        融合数组类型的动作（逐元素加权求和）。
        
        Args:
            action_weight_pairs: List of (action, weight) tuples.
            
        Returns:
            result: Fused numpy array action.

        Note:
            If action shapes mismatch, this implementation fuses only up to the minimum length.
        """
        result = None
        
        for action, weight in action_weight_pairs:
            action_array = np.atleast_1d(np.array(action, dtype=self.dtype))
            weighted_action = action_array * weight
            
            if result is None:
                result = weighted_action
            else:
                # 检查维度是否一致
                if result.shape != weighted_action.shape:
                    self.logger.warning(
                        f"动作维度不一致: {result.shape} vs {weighted_action.shape}，"
                        f"取较小维度进行融合"
                    )
                    min_len = min(len(result), len(weighted_action))
                    result = result[:min_len] + weighted_action[:min_len]
                else:
                    result = result + weighted_action
        
        return result if result is not None else np.zeros(self.action_dim, dtype=self.dtype)
    
    def _fuse_dict_actions(
        self, 
        action_weight_pairs: List[tuple]
    ) -> Dict[str, np.ndarray]:
        """Fuse dict actions by common keys.

        融合字典类型的动作：只融合所有动作共有的键（common keys）。
        
        Args:
            action_weight_pairs: List of (action_dict, weight) tuples.
            
        Returns:
            result: Fused dict action.

        Note:
            - Only numeric/array-like values are summed by weights.
            - For non-numeric values, the first non-None value is kept.
        """
        # 找出所有动作的共同键
        all_keys = [set(a.keys()) for a, _ in action_weight_pairs]
        common_keys = set.intersection(*all_keys) if all_keys else set()
        
        if not common_keys:
            self.logger.warning("字典动作没有共同键，返回空字典")
            return {}
        
        result = {}
        
        for key in common_keys:
            fused_value = None
            
            for action, weight in action_weight_pairs:
                value = action[key]
                
                # 处理数值或数组
                if isinstance(value, (int, float, np.ndarray)):
                    weighted_value = np.atleast_1d(np.array(value, dtype=self.dtype)) * weight
                    
                    if fused_value is None:
                        fused_value = weighted_value
                    else:
                        # 维度检查
                        if fused_value.shape == weighted_value.shape:
                            fused_value = fused_value + weighted_value
                        else:
                            min_len = min(len(fused_value), len(weighted_value))
                            fused_value = fused_value[:min_len] + weighted_value[:min_len]
                else:
                    # 非数值类型，取第一个有效值
                    if fused_value is None:
                        fused_value = value
            
            result[key] = fused_value
        
        return result
    
    def reset(self):
        """Reset controller and all sub-controllers.

        重置融合控制器与所有子控制器状态。
        """
        super().reset()
        for ctrl in self.controllers:
            try:
                ctrl.reset()
            except Exception as e:
                self.logger.warning(f"重置控制器 '{ctrl.name}' 失败: {e}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get status of fusion controller.

        获取融合控制器状态（包含子控制器列表与权重等信息）。
        """
        # 基类 get_status 可能返回 None，需要处理
        base_status = super().get_status() or {}
        
        controllers_status = []
        for ctrl, weight in zip(self.controllers, self.controller_weights):
            controllers_status.append({
                'name': ctrl.name,
                'weight': weight,
                'type': type(ctrl).__name__,
            })
        
        sum_status = {
            'name': self.name,
            'num_controllers': len(self.controllers),
            'controllers': controllers_status,
            'controller_weights': self.controller_weights,
            'clip_output': self.clip_output,
        }
        
        return {**base_status, **sum_status}
    

    @property
    def num_controllers(self) -> int:
        """Get number of sub-controllers.

        获取子控制器数量。
        """
        return len(self.controllers)
