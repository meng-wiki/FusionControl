# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Stable-Baselines3 (SB3) inference controller for FusionControl framework.

Stable-Baselines3 强化学习控制器（仅推理）- FusionControl 框架 RL 控制器之一

This module provides an inference controller for policies trained with Stable-Baselines3.
It supports common SB3 algorithms such as PPO, SAC, TD3, A2C, DDPG, and DQN, and exposes
a unified controller interface for FusionControl.

本模块提供 Stable-Baselines3 训练策略的推理控制器封装：支持 PPO/SAC/TD3/A2C/DDPG/DQN 等
常见算法，并对外提供统一接口，便于在框架内替换与集成。

Supported model formats:
    - native: SB3 native zip format (.zip)
    - onnx: ONNX format (.onnx) via ONNX Runtime
    - trt: TensorRT engine (.engine) via `fusion_control.tools.trt10.TensorRTIO`

Example:
    Create a controller from a native SB3 model::

        config = {
            "model_path": "./models/ppo_pendulum.zip",
            "model_type": "native",  # "native" | "onnx" | "trt"
            "algorithm": "PPO",
            "device": "cpu",
            "deterministic": True,
            "observation_dim": 3,
            "action_dim": 1,
            "action_low": -2.0,
            "action_high": 2.0,
        }
        ctrl = Sb3Controller(name="sb3_ctrl", config=config)
        action = ctrl.policy(observation)
"""
from typing import Dict, Any, Optional, Union
import numpy as np
import os

from fusion_control.controller.base_controller import BaseController

# SB3 依赖（需要安装 stable-baselines3 与 torch）
import torch
from stable_baselines3 import PPO, SAC, TD3, A2C, DDPG, DQN
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import BasePolicy
SB3_AVAILABLE = True

# 延迟导入 ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

# 延迟导入 TensorRT
try:
    from fusion_control.tools.trt10 import TensorRTIO
    TRT_AVAILABLE = True
except Exception:
    # 无cuda时，TensorRTIO 会报错
    TRT_AVAILABLE = False


class OnnxableSB3Policy(torch.nn.Module):
    """Wrapper of an SB3 policy to support ONNX export.

    包装 SB3 Policy 以支持 ONNX 导出。

    This module adapts an SB3 policy to a simple `forward(observation) -> action`
    signature so it can be exported via `torch.onnx.export`.

    本类将 SB3 的 policy 适配为标准的 PyTorch `forward`，便于导出 ONNX 模型。

    Args:
        policy: SB3 policy instance.
    """
    def __init__(self, policy: BasePolicy):
        super().__init__()
        self.policy = policy

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        # PPO/A2C/SAC 等算法的 policy 对象通常返回 (actions, values, log_probs)
        # 对于推理，我们只需要 actions。
        # 注意：deterministic=True
        return self.policy(observation, deterministic=True)[0]



# SB3 算法映射 (与 TrainerRLSB3.algorithm_mapping 保持一致)
SB3_ALGORITHM_MAPPING = {
    'PPO': PPO if SB3_AVAILABLE else None,
    'SAC': SAC if SB3_AVAILABLE else None,
    'TD3': TD3 if SB3_AVAILABLE else None,
    'A2C': A2C if SB3_AVAILABLE else None,
    'DDPG': DDPG if SB3_AVAILABLE else None,
    'DQN': DQN if SB3_AVAILABLE else None,
}


class Sb3Controller(BaseController):
    """Stable-Baselines3 强化学习控制器。
    
    与 TrainerRLSB3 配合使用，加载其训练保存的模型进行推理。
    
    支持特性:
    - 加载 SB3 训练的模型 (PPO, SAC, TD3, A2C, DDPG, DQN)
    - 支持 ONNX 和 TensorRT 格式模型
    - 继承 BaseController 的 Operator Pipeline 处理
    - 确定性/随机策略选择
    
    配置示例:

    .. code-block:: python

        # 方式1: 原生 SB3 模型
        config = {
            'model_path': './models/ppo_pendulum.zip',
            'model_type': 'native',  # 'native', 'onnx', 'trt'
            'algorithm': 'PPO',
            'device': 'cpu',
            'deterministic': True,
            'observation_dim': 3,
            'action_dim': 1,
            'action_low': -2.0,
            'action_high': 2.0,
        }
        
        # 方式2: ONNX 模型
        config = {
            'model_path': './models/policy.onnx',
            'model_type': 'onnx',
            'observation_dim': 3,
            'action_dim': 1,
        }
        
        # 方式3: TensorRT 引擎
        config = {
            'model_path': './models/policy.engine',
            'model_type': 'trt',
            'observation_dim': 3,
            'action_dim': 1,
            'trt_buffer_size': 1000,  # TensorRT 缓冲区大小
        }
        
        controller = Sb3Controller(name="sb3_ctrl", config=config)

    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """Initialize the Stable-Baselines3 controller (inference only).

        初始化 Stable-Baselines3 推理控制器。
        
        Args:
            name: Controller instance name.
            config: Configuration dictionary. Common keys:
            
                - model_path (str): model path (.zip/.onnx/.engine)
                - model_type (str): "native" | "onnx" | "trt" (default "native")
                - algorithm (str): "PPO" | "SAC" | "TD3" | "A2C" | "DDPG" | "DQN"
                  (required for native mode)
                - device (str): "cpu" or "cuda"
                - deterministic (bool): whether to use deterministic policy
                - trt_buffer_size (int): TensorRT buffer size (default 1000)
                - observation_operators (list): observation preprocessing operators
                - action_operators (list): action postprocessing operators

        """
        # 调用基类构造函数 (会调用 initialize 和 _build_operator_pipelines)
        super().__init__(name, config)
        
        # 模型类型和路径
        self.model_path = self.config.get('model_path', None)
        self.model_type = self.config.get('model_type', 'native').lower()
        
        # SB3 特定配置 (仅 native 模式)
        self.algorithm = self.config.get('algorithm', 'PPO').upper()
        self.device = self.config.get('device', 'cpu')
        self.deterministic = self.config.get('deterministic', True)
        
        # TensorRT 配置
        self.trt_buffer_size = self.config.get('trt_buffer_size', 1000)
        
        # 模型实例 (根据类型不同)
        self.model: Optional[BaseAlgorithm] = None  # native SB3 模型
        self._onnx_session: Optional[Any] = None    # ONNX Runtime session
        self._trt_io: Optional[Any] = None          # TensorRT IO
        self.is_initialized = False
        
        # 加载模型
        self._load_model_if_path_provided()
    
    
    def policy(self, observation: np.ndarray, target: np.ndarray = None, 
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action by running model inference.

        计算控制动作（模型推理）。
        
        Note:
            This method assumes `observation` has already been processed by the operator
            pipeline. If you need the full processing flow, use `step()` from the base
            controller interface.
        
        Args:
            observation: Current observation (already preprocessed).
            target: Unused (kept for interface compatibility).
            info: Optional extra information (unused).
            
        Returns:
            action: Control action clipped to action bounds, shape (action_dim,).
        """
        if not self.is_initialized:
            self.logger.warning("模型未初始化，返回随机动作")
            return self.action_space.sample()
        
        try:
            if self.model_type == 'native':
                action = self._infer_native(observation)
            elif self.model_type == 'onnx':
                action = self._infer_onnx(observation)
            elif self.model_type == 'trt':
                action = self._infer_trt(observation)
            else:
                self.logger.error(f"不支持的模型类型: {self.model_type}")
                action = self.action_space.sample()
            return np.clip(action, self.action_space.low, self.action_space.high)
        except Exception as e:
            self.logger.error(f"模型推理失败: {e}")
            return self.action_space.sample()
    
    def _infer_native(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using native SB3 model.

        使用原生 SB3 模型推理。

        Args:
            observation: Observation array.

        Returns:
            action: Action array.

        Raises:
            RuntimeError: If native SB3 model is not loaded.
        """
        if self.model is None:
            raise RuntimeError("SB3 模型未加载")
        action, _states = self.model.predict(observation, deterministic=self.deterministic)
        return action
    
    def _infer_onnx(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using ONNX Runtime.

        使用 ONNX Runtime 推理。

        Args:
            observation: Observation array.

        Returns:
            action: Action array.

        Raises:
            RuntimeError: If ONNX session is not loaded.
        """
        if self._onnx_session is None:
            raise RuntimeError("ONNX 模型未加载")
        
        # 确保输入形状正确
        obs = observation.reshape(1, -1).astype(np.float32) if observation.ndim == 1 else observation.astype(np.float32)
        input_name = self._onnx_session.get_inputs()[0].name
        outputs = self._onnx_session.run(None, {input_name: obs})
        action = outputs[0].flatten()
        
        # 裁剪到动作空间
        return action
    
    def _infer_trt(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using TensorRT engine.

        使用 TensorRT 引擎推理。

        Args:
            observation: Observation array.

        Returns:
            action: Action array.

        Raises:
            RuntimeError: If TensorRT engine is not loaded.
        """
        if self._trt_io is None:
            raise RuntimeError("TensorRT 模型未加载")
        
        # 确保输入形状正确
        obs = observation.reshape(1, -1).astype(np.float32) if observation.ndim == 1 else observation.astype(np.float32)
        
        result = self._trt_io.infer((obs,), need_returns=True)
        self._trt_io.clear()
        
        if result is not None:
            action = result[0].flatten()
            return action
        else:
            raise RuntimeError("TensorRT 推理返回空结果")
    
    def load_model(self, model_path: str, model_type: Optional[str] = None, 
                   algorithm: Optional[str] = None) -> bool:
        """Load a model dynamically for inference.
        
        动态加载新模型（用于加载 SB3 原生模型或导出的 ONNX/TRT 模型）。
        
        Args:
            model_path: Model path (.zip/.onnx/.engine).
            model_type: "native" | "onnx" | "trt". If None, inferred from suffix or uses current config.
            algorithm: Algorithm name for native mode (PPO/SAC/TD3/A2C/DDPG/DQN). If None, uses current config.
            
        Returns:
            True if load succeeds, otherwise False.
        """
        if algorithm:
            self.algorithm = algorithm.upper()
        
        # 自动推断模型类型
        if model_type:
            self.model_type = model_type.lower()
        elif model_path.endswith('.onnx'):
            self.model_type = 'onnx'
        elif model_path.endswith('.engine') or model_path.endswith('.trt'):
            self.model_type = 'trt'
        elif model_path.endswith('.zip'):
            self.model_type = 'native'
        
        self.model_path = model_path
        success = self._load_model(model_path)
        self.is_initialized = success
        
        return success
    
    def reset(self):
        """Reset controller state.

        重置控制器状态（保持与 BaseController 接口一致）。
        """
        super().reset()
        
        # 如果模型未加载，尝试加载
        if self.model is None and self.model_path:
            self._load_model_if_path_provided()
    
    def get_status(self) -> Dict[str, Any]:
        """Get controller status snapshot.

        获取控制器状态信息（包含模型类型、加载状态、算法等）。
        """
        base_status = super().get_status() or {}
        sb3_status = {
            'name': self.name,
            'is_initialized': self.is_initialized,
            'model_path': self.model_path,
            'model_type': self.model_type,
            'algorithm': self.algorithm,
            'device': self.device,
            'deterministic': self.deterministic,
            'onnx_loaded': self._onnx_session is not None,
            'trt_loaded': self._trt_io is not None,
        }
        return {**base_status, **sb3_status}
    
    def set_deterministic(self, deterministic: bool):
        """Set deterministic inference mode.

        设置是否使用确定性策略进行推理。
        """
        self.deterministic = deterministic
        self.logger.info(f"确定性策略设置为: {deterministic}")
    

    def export_policy(self, save_dir: str, name: str = "policy", 
                       formats: list = None) -> Dict[str, str]:
        """Export policy network to multiple formats.

        导出策略网络为多种格式：torch -> onnx -> trt
        
        Args:
            save_dir: Output directory.
            name: File prefix (without extension).
            formats: Export formats list, default ["torch", "onnx"].
                Supported: "torch", "onnx", "trt".
            
        Returns:
            Exported file paths dict, e.g. {"torch": "...", "onnx": "...", "trt": "..."}.
        """
        if not self.is_initialized or self.model is None:
            self.logger.error("模型未初始化，无法导出")
            return {}
        
        if formats is None:
            formats = ["torch", "onnx"]
        
        os.makedirs(save_dir, exist_ok=True)
        results = {}
        
        # 1. 导出 PyTorch
        if "torch" in formats or "onnx" in formats or "trt" in formats:
            torch_path = os.path.join(save_dir, f"{name}.pt")
            torch.save(self.model.policy.state_dict(), torch_path)
            results["torch"] = torch_path
            self.logger.info(f"[1/3] PyTorch 权重: {torch_path}")
        
        # 2. 导出 ONNX (依赖 PyTorch 模型)
        if "onnx" in formats or "trt" in formats:
            onnx_path = os.path.join(save_dir, f"{name}.onnx")
            onnx_policy = OnnxableSB3Policy(self.model.policy)
            dummy_input = torch.randn(1, *self.model.observation_space.shape).to(self.device)
            torch.onnx.export(
                onnx_policy, dummy_input, onnx_path,
                opset_version=17,
                input_names=["observation"],
                output_names=["action"]
            )
            results["onnx"] = onnx_path
            self.logger.info(f"[2/3] ONNX 模型: {onnx_path}")
        
        # 3. 导出 TensorRT (依赖 ONNX)
        if "trt" in formats:
            try:
                from fusion_control.tools.trt10 import TensorRTIO
                trt_path = os.path.join(save_dir, f"{name}.engine")
                trt_io = TensorRTIO()
                trt_io.trtexec(source=results["onnx"], target=trt_path)
                results["trt"] = trt_path
                self.logger.info(f"[3/3] TensorRT 引擎: {trt_path}")
            except ImportError:
                self.logger.warning("TensorRT 未安装，跳过 .engine 导出")
            except Exception as e:
                self.logger.error(f"TensorRT 导出失败: {e}")
        
        return results
    
    
    def _load_model_if_path_provided(self):
        """Load model automatically if `model_path` is provided in config.

        如果配置了模型路径，则自动尝试加载模型。
        """
        if self.model_path:
            success = self.load_model(self.model_path)
            self.is_initialized = success
        else:
            self.logger.warning("未指定模型路径，请调用 load_model() 加载模型")
            self.is_initialized = False
    
    def _load_model(self, model_path: str) -> bool:
        """Load model according to current `model_type`.

        加载模型（根据 model_type 选择加载方式）。
        
        Args:
            model_path: Model path.
            
        Returns:
            True if load succeeds, otherwise False.
        """
        if not os.path.exists(model_path):
            self.logger.error(f"模型文件不存在: {model_path}")
            return False
        
        if self.model_type == 'native':
            return self._load_native_model(model_path)
        elif self.model_type == 'onnx':
            return self._load_onnx_model(model_path)
        elif self.model_type == 'trt':
            return self._load_trt_model(model_path)
        else:
            self.logger.error(f"不支持的模型类型: {self.model_type}")
            return False
    
    def _load_native_model(self, model_path: str) -> bool:
        """Load native SB3 model (.zip).

        加载原生 SB3 模型（.zip）。
        """
        if not SB3_AVAILABLE:
            self.logger.error("Stable-Baselines3 未安装。请运行: pip install stable-baselines3")
            return False
        
        try:
            # 支持直接传入 .zip 文件或目录路径
            if model_path.endswith('.zip') and os.path.isfile(model_path):
                zip_path = model_path
            else:
                # 从目录中查找 model.zip
                dir_path = self._find_module_path(model_path)
                if dir_path is None:
                    self.logger.error(f"未找到 SB3 模型文件: {model_path}")
                    return False
                zip_path = os.path.join(dir_path, "model.zip")
            
            algo_class = SB3_ALGORITHM_MAPPING.get(self.algorithm)
            if algo_class is None:
                supported = [k for k, v in SB3_ALGORITHM_MAPPING.items() if v is not None]
                self.logger.error(f"不支持的算法: {self.algorithm}。支持的算法: {supported}")
                return False
            
            self.model = algo_class.load(zip_path, device=self.device)
            self.logger.info(f"成功加载 SB3 {self.algorithm} 模型: {zip_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"加载 SB3 模型失败: {e}")
            return False
    
    def _load_onnx_model(self, model_path: str) -> bool:
        """Load ONNX model (.onnx) for inference.

        加载 ONNX 模型用于推理（依赖 onnxruntime）。
        """
        if not ONNX_AVAILABLE:
            self.logger.error("ONNX Runtime 未安装。请运行: pip install onnxruntime 或 pip install onnxruntime-gpu")
            return False
        
        try:
            # 选择执行提供者
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.device == 'cuda' else ['CPUExecutionProvider']
            self._onnx_session = ort.InferenceSession(model_path, providers=providers)
            self.logger.info(f"成功加载 ONNX 模型: {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"加载 ONNX 模型失败: {e}")
            return False
    
    def _load_trt_model(self, model_path: str) -> bool:
        """Load TensorRT engine (.engine) for inference.

        加载 TensorRT 引擎用于推理（依赖 TensorRT 环境）。
        """
        if not TRT_AVAILABLE:
            self.logger.error("TensorRT 未安装。请安装 tensorrt 和 pycuda")
            return False
        
        try:
            self._trt_io = TensorRTIO()
            self._trt_io.compile(model_path, buffer_size=self.trt_buffer_size, batch_size=1)
            self.logger.info(f"成功加载 TensorRT 引擎: {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"加载 TensorRT 引擎失败: {e}")
            return False
        
    def _find_module_path(self, checkpoint_path: str) -> Optional[str]:
        """Find SB3 model directory that contains `model.zip`.

        查找包含 `model.zip` 的目录路径。
        """
        candidates = [
            os.path.join(checkpoint_path),
            os.path.join(checkpoint_path, "best"),
            os.path.join(checkpoint_path, "latest"),
        ]
        
        for path in candidates:
            if os.path.exists(path) and os.path.exists(os.path.join(path, "model.zip")):
                return path
        return None