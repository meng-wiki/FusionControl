"""Operator base, pipeline and registry (fusion_control.operator.base_operators)."""
from copy import deepcopy
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


class BaseOperator:
    """Channel-selecting operator: ``__call__`` runs ``step`` on ``data[channels]`` and writes it back."""

    def __init__(self, name: Optional[str] = None, channels: Optional[Sequence[int]] = None,
                 clip: Optional[Tuple[float, float]] = None, operator_type: str = "base", **kwargs):
        if channels is not None and len(channels) == 0:
            raise ValueError("channels must be a non-empty sequence")
        self.name = name or operator_type
        self.operator_type = operator_type
        self.channels = channels
        self.clip = clip

    def reset(self) -> None:
        pass

    def _extract_channels(self, data: np.ndarray) -> np.ndarray:
        if self.channels is None:
            return data
        if data.ndim == 1:
            return data[list(self.channels)]
        return data[..., list(self.channels)]

    def _insert_channels(self, full_data: np.ndarray, processed_data: np.ndarray) -> np.ndarray:
        output = full_data.copy()
        if full_data.ndim == 1:
            output[list(self.channels)] = processed_data
        else:
            output[..., list(self.channels)] = processed_data
        return output

    def __call__(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        processed_data = self.step(self._extract_channels(data), context)
        if self.clip is not None and isinstance(processed_data, np.ndarray):
            processed_data = np.clip(processed_data, self.clip[0], self.clip[1])
        if self.channels is None:
            return processed_data
        return self._insert_channels(data, processed_data)

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        raise NotImplementedError


class OperatorPipeline:
    """Apply operators in order; the input is deep-copied first."""

    def __init__(self, operators: Optional[Sequence[BaseOperator]] = None):
        self.operators: List[BaseOperator] = list(operators or [])

    def reset(self) -> None:
        for op in self.operators:
            op.reset()

    def __call__(self, data: Any, context: Optional[Dict] = None) -> Any:
        output = deepcopy(data)
        for op in self.operators:
            output = op(output, context)
        return output


OPERATOR_REGISTRY: Dict[str, Callable[..., BaseOperator]] = {}


def register_operator(name: str):
    def decorator(cls):
        OPERATOR_REGISTRY[name] = cls
        return cls
    return decorator


def build_operator(cfg: Any) -> Optional[BaseOperator]:
    """``{"name": <registered name>, "params": {...}}`` -> operator instance."""
    if isinstance(cfg, BaseOperator):
        return cfg
    name = cfg["name"]
    if name not in OPERATOR_REGISTRY:
        raise KeyError(f"operator {name!r} is not available in fc_lite; known: {sorted(OPERATOR_REGISTRY)}")
    params = cfg.get("params") or {}
    params = dict(params.to_dict() if hasattr(params, "to_dict") else params)
    return OPERATOR_REGISTRY[name](**params)


def build_operator_pipeline(config_list: Optional[Iterable]) -> Optional[OperatorPipeline]:
    if not config_list:
        return None
    operators = [op for op in (build_operator(c) for c in config_list) if op is not None]
    return OperatorPipeline(operators) if operators else None
