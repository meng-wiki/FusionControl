#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""Ray RLlib inference controller for FusionControl framework.

Ray RLlib 策略控制器（仅推理）- FusionControl 框架 RL 控制器之一

This module provides an inference-only controller that loads a trained Ray RLlib policy
from a checkpoint (new API stack: `learner_group/rl_module` or legacy `policies/`) and
computes actions without registering an environment.

本模块提供仅推理（inference-only）的 Ray RLlib 控制器：直接加载 checkpoint 中的策略权重，
无需注册环境即可进行动作推理；同时兼容新旧两种 checkpoint 结构。

Supported model formats:
    - native: Ray RLlib checkpoint (RLModule/Policy)
    - onnx: ONNX file (.onnx) via ONNX Runtime
    - trt: TensorRT engine (.engine) via `fusion_control.tools.trt10.TensorRTIO`

Optional dependencies:
    - Ray RLlib + PyTorch: required for `model_type="native"` and for exporting to ONNX/TensorRT
    - onnxruntime: required for `model_type="onnx"`
    - TensorRT: required for `model_type="trt"`

Example:
    Create a controller from a native Ray checkpoint::

        config = {
            "model_path": "./results/PPO_xxx/checkpoint_000100",
            "model_type": "native",  # "native" | "onnx" | "trt"
            "policy_id": "default_policy",
            "observation_dim": 4,
            "action_dim": 2,
            "action_low": -1.0,
            "action_high": 1.0,
        }
        ctrl = RayController(name="ray_ctrl", config=config)
        action = ctrl.policy(observation)
"""
from typing import Dict, Any, Optional
import numpy as np
import os

from fusion_control.controller.base_controller import BaseController

try:
    import torch
    from ray.rllib.core.rl_module.rl_module import RLModule
    from ray.rllib.policy.policy import Policy
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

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


class OnnxableRayModule(torch.nn.Module):
    """Wrapper of Ray RLModule to support ONNX export.

    包装 Ray RLModule 以支持 ONNX 导出。

    This module adapts Ray RLlib's `RLModule` inference API to a pure `torch.nn.Module`
    forward signature so it can be exported via `torch.onnx.export`.

    本类将 Ray RLlib 的 `RLModule` 推理接口适配为标准的 PyTorch `forward(obs) -> action`
    形式，便于通过 `torch.onnx.export` 导出为 ONNX。

    Args:
        rl_module: A loaded Ray RLModule instance.
        action_dim: Action dimension (used when output provides distribution parameters).

    Forward:
        Input:
            obs: Observation tensor with shape (batch, observation_dim).
        Output:
            action: Action tensor with shape (batch, action_dim).

    Notes:
        - `RLModule.forward_inference` expects a dict input: {"obs": obs}.
        - Depending on the model, output may contain:
            - "actions": direct actions
            - "action_dist_inputs": distribution parameters (for continuous actions),
              where the first half is typically interpreted as mean.
    """
    def __init__(self, rl_module: RLModule, action_dim: int):
        super().__init__()
        self.rl_module = rl_module
        self.action_dim = action_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # RLModule.forward_inference 期望一个 dict
        output = self.rl_module.forward_inference({"obs": obs})
        
        if "actions" in output:
            return output["actions"]
        elif "action_dist_inputs" in output:
            # 连续动作: 取均值部分
            action_dim = output["action_dist_inputs"].shape[1]//2
            action = output["action_dist_inputs"][:, :action_dim]
            return action
        else:
            raise ValueError(f"Unknown output format: {output}")


class RayController(BaseController):
    """Ray RLlib policy controller (inference only).

    Ray RLlib 策略控制器（仅推理）。
    
    This controller loads one of the supported model formats and provides `policy()`
    to compute an action. The action will be clipped to the controller action bounds.

    Config keys:
        - model_path (str): checkpoint directory or model file (.onnx/.engine)
        - model_type (str): "native" | "onnx" | "trt" (default "native")
        - policy_id (str): policy id for legacy stack (default "default_policy")
        - observation_dim (int), action_dim (int)
        - action_low, action_high: action bounds
        - device (str): "cpu" or "cuda" (only affects ONNX providers selection)
        - trt_buffer_size (int): TensorRT buffer size (when model_type="trt")

    Example:
        Load a policy for inference::

    config = {
                "model_path": "./results/PPO_xxx/checkpoint_000100",
                "model_type": "native",
                "policy_id": "default_policy",
                "observation_dim": 4,
                "action_dim": 2,
                "action_low": -1.0,
                "action_high": 1.0,
    }
    controller = RayController(name="ray_ctrl", config=config)
            action = controller.policy(observation)
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """Initialize the controller and optionally load a model.

        初始化控制器并（如提供 model_path）自动加载模型。

        Args:
            name: Controller instance name.
            config: Configuration dictionary.
        """
        super().__init__(name, config)
        
        # 模型类型和路径
        self.model_path = self.config.get('model_path')
        self.model_type = self.config.get('model_type', 'native').lower()
        self.policy_id = self.config.get('policy_id', 'default_policy')
        
        # TensorRT 配置
        self.trt_buffer_size = self.config.get('trt_buffer_size', 1000)
        self.device = self.config.get('device', 'cpu')
        
        # 模型实例 (根据类型不同)
        self._model: Optional[RLModule] = None      # native Ray 模型
        self._policy: Optional[Policy] = None       # 旧 API stack 模型
        self._onnx_session: Optional[Any] = None    # ONNX Runtime session
        self._trt_io: Optional[Any] = None          # TensorRT IO
        self.is_initialized = False
        self._policy: Optional[Policy] = None
        
        if self.model_path:
            self.load_model(self.model_path)
        
    def policy(self, observation: np.ndarray, target: np.ndarray = None, 
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute control action by running model inference.

        计算控制动作（模型推理）。

        Args:
            observation: Current observation, shape (observation_dim,) or (batch, observation_dim).
            target: Unused (kept for interface compatibility).
            info: Optional extra information (unused).

        Returns:
            action: Clipped action, shape (action_dim,).

        Note:
            If model is not initialized, returns zeros.
        """
        if not self.is_initialized:
            self.logger.warning("模型未加载，返回零动作")
            return np.zeros(self.action_dim, dtype=self.dtype)
        
        try:
            if self.model_type == 'native':
                action = self._infer_native(observation)
            elif self.model_type == 'onnx':
                action = self._infer_onnx(observation)
            elif self.model_type == 'trt':
                action = self._infer_trt(observation)
            else:
                self.logger.error(f"不支持的模型类型: {self.model_type}")
                action = np.zeros(self.action_dim, dtype=self.dtype)
            return np.clip(action, self.action_space.low, self.action_space.high)
        except Exception as e:
            self.logger.error(f"推理失败: {e}")
            return np.zeros(self.action_dim, dtype=self.dtype)
    
    def load_model(self, model_path: str, model_type: Optional[str] = None) -> bool:
        """Load a model for inference.

        加载模型用于推理。
        
        Args:
            model_path: Path to model (checkpoint dir / .onnx / .engine).
            model_type: "native" | "onnx" | "trt". If None, inferred from file suffix
                or uses current configuration.
        
        Returns:
            True if model is loaded successfully, otherwise False.
        """
        if not os.path.exists(model_path):
            self.logger.error(f"模型路径不存在: {model_path}")
            return False
        
        # 自动推断模型类型
        if model_type:
            self.model_type = model_type.lower()
        elif model_path.endswith('.onnx'):
            self.model_type = 'onnx'
        elif model_path.endswith('.engine') or model_path.endswith('.trt'):
            self.model_type = 'trt'
        
        self.model_path = model_path
        
        if self.model_type == 'native':
            success = self._load_native_model(model_path)
        elif self.model_type == 'onnx':
            success = self._load_onnx_model(model_path)
        elif self.model_type == 'trt':
            success = self._load_trt_model(model_path)
        else:
            self.logger.error(f"不支持的模型类型: {self.model_type}")
            success = False
        
        self.is_initialized = success
        if success:
            self._check_observation_dim()
        return success

    def _check_observation_dim(self) -> None:
        """Refuse a checkpoint whose observation width does not match the config."""
        expected = self.config.get("observation_dim")
        if expected is None:
            return
        space = None
        if self._policy is not None:
            space = getattr(self._policy, "observation_space", None)
        elif self._model is not None:
            space = getattr(self._model, "observation_space", None)
        shape = getattr(space, "shape", None)
        if not shape:
            return
        actual = int(shape[0])
        if actual != int(expected):
            self.is_initialized = False
            raise RuntimeError(
                f"策略观测维度是 {actual}，配置是 {int(expected)}，拒绝加载"
            )
    
    def _load_native_model(self, model_path: str) -> bool:
        """Load native Ray checkpoint (RLModule or legacy Policy).

        加载原生 Ray checkpoint（优先 RLModule，新 API stack；回退到旧 API Policy）。
        """
        if not RAY_AVAILABLE:
            self.logger.error("Ray RLlib 未安装。请运行: pip install 'ray[rllib]'")
            return False
        
        try:
            module_path = self._find_module_path(model_path)
            if module_path:
                self._model = RLModule.from_checkpoint(module_path)
                self.logger.info(f"加载 RLModule 成功: {module_path}")
                return True

            # 2. 旧 API：检查点根目录下的 policies/<id>，或直接给出的策略目录。
            from ray.rllib.policy.policy import Policy

            candidates = [
                os.path.join(model_path, "policies", self.policy_id),
                model_path,
            ]
            for policy_path in candidates:
                if os.path.isfile(os.path.join(policy_path, "policy_state.pkl")):
                    self._policy = Policy.from_checkpoint(policy_path)
                    self._model = None
                    self.model_path = model_path
                    self.logger.info(f"加载旧 API Policy 成功: {policy_path}")
                    return True

            self.logger.error(f"未找到有效的模型路径: {model_path}")
            return False
            
        except Exception as e:
            self.logger.error(f"加载 Ray checkpoint 失败: {e}")
            return False
    
    def _load_onnx_model(self, model_path: str) -> bool:
        """Load ONNX model (.onnx) for inference.

        加载 ONNX 模型用于推理（依赖 onnxruntime）。
        """
        if not ONNX_AVAILABLE:
            self.logger.error("ONNX Runtime 未安装。请运行: pip install onnxruntime 或 pip install onnxruntime-gpu")
            return False
        
        try:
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


    def _infer_native(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using native Ray model.

        使用原生 Ray RLModule/Policy 推理得到动作。

        Args:
            observation: Observation array, shape (observation_dim,) or (batch, observation_dim).

        Returns:
            action: Action array, shape (action_dim,).

        Raises:
            RuntimeError: If model is not loaded or output format is unknown.
        """
        if self._model is None and self._policy is None:
            raise RuntimeError("Ray 模型未加载")
        
        # 准备输入
        obs = observation.reshape(1, -1) if observation.ndim == 1 else observation

        # 旧 API stack
        if hasattr(self, '_policy') and self._policy is not None:
            action = self._policy.compute_single_action(obs[0], explore=False)[0]
            action = np.array(action, dtype=self.dtype).flatten()[:self.action_dim]
            return action

        obs_tensor = torch.FloatTensor(obs)
        
        # 推理
        self._model.eval()
        with torch.no_grad():
            output = self._model.forward_inference({"obs": obs_tensor})
        
        # 提取动作
        if "actions" in output:
            action = output["actions"].squeeze(0).numpy()
        elif "action_dist_inputs" in output:
            # 连续动作: 取前 action_dim 个值作为均值
            action_dim = output["action_dist_inputs"].shape[1]//2
            action = output["action_dist_inputs"][:, :action_dim].squeeze(0).numpy()
        else:
            raise RuntimeError("未知输出格式")
        
        action = np.array(action, dtype=self.dtype).flatten()
        return action
    
    def _infer_onnx(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using ONNX Runtime.

        使用 ONNX Runtime 推理得到动作。

        Args:
            observation: Observation array, shape (observation_dim,) or (batch, observation_dim).

        Returns:
            action: Action array, shape (action_dim,) (may be longer depending on model output).
        """
        if self._onnx_session is None:
            raise RuntimeError("ONNX 模型未加载")
        
        # 确保输入形状正确
        obs = observation.reshape(1, -1).astype(np.float32) if observation.ndim == 1 else observation.astype(np.float32)
        input_name = self._onnx_session.get_inputs()[0].name
        outputs = self._onnx_session.run(None, {input_name: obs})
        action = outputs[0].flatten()
        
        return action
    
    def _infer_trt(self, observation: np.ndarray) -> np.ndarray:
        """Infer action using TensorRT engine.

        使用 TensorRT 引擎推理得到动作。

        Args:
            observation: Observation array, shape (observation_dim,) or (batch, observation_dim).

        Returns:
            action: Action array, shape (action_dim,) (may be longer depending on model output).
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
    
    def reset(self):
        """Reset controller state.

        重置控制器状态（保持与 BaseController 接口一致）。
        """
        super().reset()
    
    def get_status(self) -> Dict[str, Any]:
        """Get controller status snapshot.

        获取控制器状态信息（加载情况、模型类型等）。
        """
        return {
            'name': self.name,
            'model_path': self.model_path,
            'model_type': self.model_type,
            'is_initialized': self.is_initialized,
            'policy_id': self.policy_id,
            'native_loaded': self._model is not None,
            'onnx_loaded': self._onnx_session is not None,
            'trt_loaded': self._trt_io is not None,
        }
    
    def cleanup(self):
        """Release loaded model resources.

        清理资源（释放已加载的模型会话/句柄）。
        """
        self._model = None
        self._onnx_session = None
        self._trt_io = None
        self.is_initialized = False


    def export_policy(self, save_dir: str, name: str = "policy",
                       formats: list = None) -> Dict[str, str]:
        """Export the loaded policy to multiple formats.

        导出策略网络为多种格式：torch -> onnx -> trt
        
        Args:
            save_dir: Output directory.
            name: File prefix (without extension).
            formats: Export formats list, default ["torch", "onnx"].
                Supported: "torch", "onnx", "trt".
            
        Returns:
            A dict of exported file paths, e.g. {"torch": "...", "onnx": "...", "trt": "..."}.

        Note:
            Export requires a native Ray RLModule loaded and PyTorch available.
        """
        if self._model is None:
            self.logger.error("模型未加载，无法导出")
            return {}
        
        if formats is None:
            formats = ["torch", "onnx"]
        
        os.makedirs(save_dir, exist_ok=True)
        results = {}
        
        # 1. 导出 PyTorch
        if "torch" in formats or "onnx" in formats or "trt" in formats:
            torch_path = os.path.join(save_dir, f"{name}.pt")
            torch.save(self._model.state_dict(), torch_path)
            results["torch"] = torch_path
            self.logger.info(f"[1/3] PyTorch 权重: {torch_path}")
        
        # 2. 导出 ONNX (依赖 PyTorch 模型)
        if "onnx" in formats or "trt" in formats:
            onnx_path = os.path.join(save_dir, f"{name}.onnx")
            onnx_module = OnnxableRayModule(self._model, self.action_dim)
            dummy_input = torch.randn(1, self.observation_dim)
            torch.onnx.export(
                onnx_module, dummy_input, onnx_path,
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
    
    def _find_module_path(self, model_path: str) -> Optional[str]:
        """Find RLModule path inside a Ray checkpoint directory.

        查找 Ray checkpoint 中 RLModule 的路径（新 API stack）。
        """
        # 新 API stack 路径
        candidates = [
            os.path.join(model_path, "learner_group", "learner", "rl_module", self.policy_id),
            os.path.join(model_path, "learner_group", "learner", "rl_module", "default_policy"),
            os.path.join(model_path, "learner_group", "learner", "rl_module"),
        ]
        
        for path in candidates:
            if os.path.exists(path) and os.path.exists(os.path.join(path, "module_state.pkl")):
                return path
        return None