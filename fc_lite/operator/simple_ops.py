"""extract2numpy, error_penalty, merge_target, rescale, voltage_mapping (fusion_control.operator.simple_ops)."""
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .base_operators import BaseOperator, register_operator


def _to_numpy(data: Union[np.ndarray, Dict], keys: Optional[Sequence[str]] = None) -> np.ndarray:
    """ndarray is returned as is; dict values are flattened to one float32 vector."""
    if isinstance(data, np.ndarray):
        return data
    selected = keys if keys else list(data.keys())
    parts = [np.asarray(data[key], dtype=np.float32).reshape(-1) for key in selected]
    return np.concatenate(parts, axis=0) if parts else np.array([], dtype=np.float32)


@register_operator("extract2numpy")
class Extract2numpyOperator(BaseOperator):
    def __init__(self, keys: Optional[Sequence[str]] = None, channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        super().__init__(name=name, channels=channels, operator_type="extract2numpy", **kwargs)
        self.keys = keys

    def step(self, data, context: Optional[Dict] = None) -> np.ndarray:
        if isinstance(data, (np.ndarray, dict)):
            return _to_numpy(data, self.keys)
        raise ValueError(f"Unsupported data type: {type(data)}")


@register_operator("error_penalty")
class ErrorPenaltyOperator(BaseOperator):
    """(data - target) / (target + eps); target from context["target"] if given, else the static one."""

    def __init__(self, target: Sequence[float], penalty_flag: Optional[bool] = True,
                 channels: Optional[Sequence[int]] = None, name: Optional[str] = None,
                 eps_value: float = 1e-10, **kwargs):
        super().__init__(name=name, channels=channels, operator_type="error_penalty", **kwargs)
        target_arr = np.array(target, dtype=np.float32)
        self.default_target = target_arr[list(self.channels)] if self.channels is not None else target_arr
        self.penalty_flag = penalty_flag
        self.eps_value = eps_value

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        if context and "target" in context and context["target"] is not None:
            target = _to_numpy(context["target"])
            if self.channels is not None:
                target = target[list(self.channels)] if target.ndim == 1 else target[..., list(self.channels)]
        else:
            target = self.default_target
        error = data - target
        if self.penalty_flag:
            return error / (target + self.eps_value)
        return error


@register_operator("merge_target")
class MergeTargetOperator(BaseOperator):
    """mode "default": observation only (flattened); "concat": [obs, target]; "dict": both."""

    _VALID_MODES = ("concat", "dict", "default")

    def __init__(self, mode: str = "default", target_key: str = "target", name: Optional[str] = None, **kwargs):
        kwargs.pop("channels", None)
        super().__init__(name=name, channels=None, operator_type="merge_target", **kwargs)
        if mode not in self._VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {self._VALID_MODES}")
        self.mode = mode
        self.target_key = target_key

    def step(self, data: np.ndarray, context: Optional[Dict] = None):
        obs_arr = np.asarray(data)
        raw = None
        if context:
            raw = context.get("target")
            if raw is None:
                raw = context.get(self.target_key)
        target_arr = None if raw is None else np.asarray(raw)
        if target_arr is None:
            return {"observation": obs_arr} if self.mode == "dict" else obs_arr
        if self.mode == "concat":
            return np.concatenate([obs_arr.ravel(), target_arr.ravel()]).astype(obs_arr.dtype, copy=False)
        if self.mode == "dict":
            return {"observation": obs_arr, self.target_key: target_arr}
        return obs_arr.ravel()


@register_operator("rescale")
class RescaleOperator(BaseOperator):
    """float32. forward: [min_value, max_value] -> [min_scale, max_scale]; forward_mode=False is the inverse."""

    def __init__(self, min_value: Sequence[float], max_value: Sequence[float],
                 min_scale: Sequence[float] = (-1.0,), max_scale: Sequence[float] = (1.0,),
                 forward_mode: Optional[bool] = True, eps_value: float = 1e-10,
                 channels: Optional[Sequence[int]] = None, name: Optional[str] = None, **kwargs):
        super().__init__(name=name, channels=channels, operator_type="rescale", **kwargs)
        self.min_value = np.array(min_value, dtype=np.float32)
        self.max_value = np.array(max_value, dtype=np.float32)
        self.data_range = self.max_value - self.min_value
        self.forward_mode = forward_mode
        self.min_scale = np.array(min_scale, dtype=np.float32)
        self.max_scale = np.array(max_scale, dtype=np.float32)
        self.scale_range = self.max_scale - self.min_scale
        self.eps_value = eps_value
        if len(self.min_value) != len(self.max_value):
            raise ValueError("min_value and max_value must have the same length")

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        data = np.array(data, dtype=np.float32)
        if self.forward_mode:
            norm_data = (data - self.min_value) / (self.data_range + self.eps_value)
            return norm_data * self.scale_range + self.min_scale
        norm_data = (data - self.min_scale) / (self.scale_range + self.eps_value)
        return norm_data * self.data_range + self.min_value


@register_operator("voltage_mapping")
class VoltageMappingOperator(BaseOperator):
    """7 supply groups -> 12 EXL-50U UOUT: CS, PS1..PS10 (pairs share a group), VS."""

    DEFAULT_MAPPING = [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6]

    def __init__(self, mapping_indices: List[int] = None, name: Optional[str] = None):
        super().__init__(name=name, operator_type="voltage_mapping")
        self.mapping_indices = mapping_indices

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        if self.mapping_indices is None:
            return data[self.DEFAULT_MAPPING] if len(data) == 7 else data
        return data[self.mapping_indices]
