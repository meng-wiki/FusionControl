"""Read the latest value of a field from an operator ``context`` (fusion_control.utils.context_info).

    context = {"target": ..., "info": {"info": [{"observation": {...}, "target": ...}, ...],
                                       "actions": [...], ...}}
"""
from collections import deque
from typing import Any, Dict, Optional

import numpy as np

_SEQUENCES = (list, tuple, deque, np.ndarray)


def _latest(value: Any) -> Any:
    if isinstance(value, _SEQUENCES):
        return value[-1] if len(value) else None
    return value


def get_step_info(context: Optional[Dict]) -> Dict[str, Any]:
    """context["info"]["info"][-1]."""
    history = (context or {}).get("info")
    if not isinstance(history, dict):
        return {}
    latest = _latest(history.get("info"))
    return latest if isinstance(latest, dict) else history


def get_observation_info(context: Optional[Dict]) -> Dict[str, Any]:
    """context["info"]["info"][-1]["observation"]."""
    observation = get_step_info(context).get("observation")
    return observation if isinstance(observation, dict) else {}


def get_info_value(context: Optional[Dict], key: str, default: Any = None) -> Any:
    """Look up ``key`` in info[-1], then info[-1]["observation"], then context["info"][key][-1]."""
    step_info = get_step_info(context)
    if key in step_info:
        return step_info[key]
    observation = get_observation_info(context)
    if key in observation:
        return observation[key]
    history = (context or {}).get("info")
    if isinstance(history, dict) and key in history:
        value = _latest(history[key])
        return default if value is None else value
    return default
