"""gaussian_noise, uout_to_urec, delay (fusion_control.operator.signal_ops)."""
from collections import deque
from typing import Dict, Optional, Sequence

import numpy as np

from .base_operators import BaseOperator, register_operator
from ..utils.context_info import get_info_value


@register_operator("gaussian_noise")
class GaussianNoise(BaseOperator):
    """data + float32(np.random.normal(mean, std)); draws from the global numpy RNG."""

    def __init__(self, mean: float = 0.0, std: float = 0.01, channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        super().__init__(name=name, channels=channels, operator_type="gaussian_noise", **kwargs)
        self.mean = mean
        self.std = std

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        noise = np.random.normal(self.mean, self.std, size=data.shape).astype(np.float32)
        return data + noise


@register_operator("uout_to_urec")
class UoutToUrecOperator(BaseOperator):
    """UOUT -> rate-limited UREC.

    theta = arcsin(clip(u / Um, -1, 1)); UREC = Um * sin(theta_prev + clip(theta - theta_prev, +-rate)).
    theta_prev comes from the previous UREC, read from the context history under
    ``previous_voltage_key``; on the first step it is clip(UOUT, +-Um).
    """

    def __init__(self, um_values: Sequence[float], rate_deg: float = 7.2,
                 previous_voltage_key: str = "processed_action", name: Optional[str] = None, **kwargs):
        super().__init__(name=name, operator_type="uout_to_urec", **kwargs)
        self.um_values = np.asarray(um_values, dtype=np.float64).reshape(-1)
        if self.um_values.size == 0 or np.any(self.um_values <= 0):
            raise ValueError("um_values must contain positive voltage limits")
        self.rate_rad = np.deg2rad(float(rate_deg))
        if self.rate_rad <= 0:
            raise ValueError("rate_deg must be positive")
        self.previous_voltage_key = previous_voltage_key

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        uout = np.asarray(data, dtype=np.float64)
        if uout.ndim != 1 or uout.size != self.um_values.size:
            raise ValueError(f"uout_to_urec expects {self.um_values.size} channels, got shape {uout.shape}")
        previous_urec = get_info_value(context, self.previous_voltage_key)
        if previous_urec is None:
            previous_urec = np.clip(uout, -self.um_values, self.um_values)
        else:
            previous_urec = np.asarray(previous_urec, dtype=np.float64).reshape(-1)
            if previous_urec.size != self.um_values.size:
                raise ValueError(f"previous voltage has {previous_urec.size} channels, "
                                 f"expected {self.um_values.size}")
        theta_target = np.arcsin(np.clip(uout / self.um_values, -1.0, 1.0))
        theta_previous = np.arcsin(np.clip(previous_urec / self.um_values, -1.0, 1.0))
        delta = np.clip(theta_target - theta_previous, -self.rate_rad, self.rate_rad)
        return self.um_values * np.sin(theta_previous + delta)


@register_operator("delay")
class DelaySignal(BaseOperator):
    """Fixed n-step delay; the buffer is filled with the first input (or fill_value) after reset."""

    def __init__(self, delay_steps: int = 1, delay_steps_range: Optional[Sequence[int]] = None,
                 fill_value: Optional[float] = None, channels: Optional[Sequence[int]] = None,
                 name: Optional[str] = None, **kwargs):
        super().__init__(name=name, channels=channels, operator_type="delay", **kwargs)
        self.delay_steps_fixed = max(int(delay_steps), 0)
        self.delay_steps_range = delay_steps_range
        self.delay_steps = self.delay_steps_fixed
        self.fill_value = fill_value
        self.buffer: Optional[deque] = None

    def reset(self) -> None:
        self.buffer = None
        if self.delay_steps_range is not None and len(self.delay_steps_range) == 2:
            self.delay_steps = np.random.randint(self.delay_steps_range[0], self.delay_steps_range[1] + 1)
        else:
            self.delay_steps = self.delay_steps_fixed

    def step(self, data: np.ndarray, context: Optional[Dict] = None) -> np.ndarray:
        if self.delay_steps == 0:
            return data
        if self.buffer is None:
            if self.fill_value is None:
                self.buffer = deque([np.array(data, copy=True) for _ in range(self.delay_steps)],
                                    maxlen=self.delay_steps)
            else:
                fill_arr = np.full_like(data, self.fill_value, dtype=data.dtype)
                self.buffer = deque([np.array(fill_arr, copy=True) for _ in range(self.delay_steps)],
                                    maxlen=self.delay_steps)
        output = np.array(self.buffer.popleft(), copy=True)
        self.buffer.append(np.array(data, copy=True))
        return output
