"""Critic-only block appended after the 22-d v3 error observation.

The policy reads ``obs[..., :POLICY_DIM]`` and never sees this block. Scales
are the constants below plus ``ipf_scale_A`` and v3 ``err_scale`` already in
``obs_scales.json``. Nothing here is fitted to a run.
"""
from __future__ import annotations

import numpy as np

from .obs_v2 import load_ipf_scale
from .obs_v3 import OBS_V3_DIM, load_v3_scales
from .start_bias import START_OFFSET_V, box_normalized

POLICY_DIM = OBS_V3_DIM
TIME_ORIGIN_MS = 700.0
TIME_SPAN_MS = 500.0
# Full-level half-widths. The start-voltage offset dominates five channels;
# PF3-4 has no offset, so that channel stays the client-bias half-width.
ACT_GAIN_SCALE = 0.1
ACT_BIAS_SCALE_V = (
    float(START_OFFSET_V[0]), float(START_OFFSET_V[1]), 5.0,
    float(START_OFFSET_V[3]), float(START_OFFSET_V[4]), float(START_OFFSET_V[5]),
)
ACT_DELAY_SCALE = 2.0
NOISE_MULT_SCALE = 0.5
VS_PID_SCALE = 0.2
CLIP = 5.0

CRITIC_BLOCKS = (
    ("ipf_abs", 11),
    ("ipf_delta", 11),
    ("true_err", 4),
    ("time_norm", 1),
    ("remain_frac", 1),
    ("curriculum", 1),
    ("act_gain", 6),
    ("act_bias", 6),
    ("act_delay", 1),
    ("noise_mult", 1),
    ("vs_pid", 2),
    ("start_bias", 6),
)
CRITIC_DIM = int(sum(width for _, width in CRITIC_BLOCKS))
OBS_WITH_CRITIC_DIM = POLICY_DIM + CRITIC_DIM
VF_HIDDENS = (128, 128)
# Absolute target is critic-only on v4. Nominal 500 kA / 0.31 m / 1.25 m / 1.9
# keeps the four numbers near 1; the policy never sees them.
ABS_TARGET_SCALE = (500.0, 0.31, 1.25, 1.9)


def critic_offset(name: str) -> tuple[int, int]:
    """Half-open index range of one block inside the critic vector (not the full obs)."""
    start = 0
    for key, width in CRITIC_BLOCKS:
        if key == name:
            return start, start + width
        start += width
    raise KeyError(name)


def critic_obs_spec() -> dict:
    """JSON-stable description stored on the simulator and in the config fingerprint."""
    return {
        "enabled": True,
        "model": "dina_asymmetric_critic",
        "policy_dim": POLICY_DIM,
        "vf_hiddens": list(VF_HIDDENS),
        "vf_activation": "tanh",
        "vf_share_layers": False,
        "privileged_init": "zero",
        "blocks": [name for name, _ in CRITIC_BLOCKS],
        "dims": {name: width for name, width in CRITIC_BLOCKS},
        "scales": {
            "time_origin_ms": TIME_ORIGIN_MS,
            "time_span_ms": TIME_SPAN_MS,
            "act_gain": ACT_GAIN_SCALE,
            "act_bias_v": list(ACT_BIAS_SCALE_V),
            "act_delay": ACT_DELAY_SCALE,
            "noise_mult": NOISE_MULT_SCALE,
            "vs_pid": VS_PID_SCALE,
            "clip": CLIP,
            "nonfinite": "nan_to_num",
            "ipf": "ipf_scale_A",
            "true_err": "v3.err_scale",
            "start_bias": "voltage_box",
        },
    }


def absolute_target_block(target) -> np.ndarray:
    """Four absolute targets for the critic, scaled by the nominal flat-top."""
    raw = np.asarray(target, dtype=float).ravel()
    values = np.zeros(4, dtype=float)
    values[:min(4, raw.size)] = raw[:4]
    scale = np.asarray(ABS_TARGET_SCALE, dtype=float)
    return saturate_critic(values / scale)


def saturate_critic(values) -> np.ndarray:
    """Put a scaled critic block on the fixed clip.

    Non-finite inputs are replaced before the clip: NaN becomes 0, +inf sits
    on +CLIP and -inf sits on -CLIP.
    """
    data = np.asarray(values, dtype=np.float32).ravel()
    data = np.nan_to_num(data, nan=0.0, posinf=np.float32(CLIP), neginf=np.float32(-CLIP))
    return np.clip(data, -CLIP, CLIP)


def saturate_critic_tensor(priv):
    """Torch version of ``saturate_critic`` for the privileged slice only."""
    import torch

    rail = torch.full_like(priv, CLIP)
    finite = torch.isfinite(priv)
    return torch.where(finite, priv, rail).clamp(-CLIP, CLIP)


def _pad(values, width: int, fill: float = 0.0) -> np.ndarray:
    data = np.asarray(values, dtype=float).ravel()
    if data.size < width:
        data = np.pad(data, (0, width - data.size), constant_values=fill)
    return data[:width]


def compose_critic(ipf, ipf0, true_err, time_ms: float, step: int, max_steps: int,
                   curriculum: float, physics: dict | None, bias_volts, action_min,
                   action_max, ipf_scale=None, err_scale=None) -> np.ndarray:
    """Fixed-scale critic block. ``true_err`` is target − measurement with no noise and no delay."""
    scale = np.maximum(_pad(ipf_scale if ipf_scale is not None else load_ipf_scale(), 11, 1.0), 1.0)
    coils = _pad(ipf, 11)
    origin = _pad(ipf0, 11)
    err_scale = _pad(err_scale if err_scale is not None else load_v3_scales()["err_scale"], 4, 1.0)
    err_scale = np.maximum(np.abs(err_scale), 1e-9)
    spec = physics or {}
    gain = _pad(spec.get("gain", np.ones(6)), 6, 1.0)
    bias = _pad(spec.get("bias", np.zeros(6)), 6, 0.0) + _pad(
        spec.get("start_offset", np.zeros(6)), 6, 0.0)
    vs = spec.get("vs_pid_scale") or {}
    if not isinstance(vs, dict):
        vs = {}
    kp = float(vs.get("kp", 1.0))
    kd = float(vs.get("kd", 1.0))
    horizon = max(float(max_steps), 1.0)
    parts = [
        np.clip(coils / scale, -CLIP, CLIP),
        np.clip((coils - origin) / scale, -CLIP, CLIP),
        np.clip(_pad(true_err, 4) / err_scale, -CLIP, CLIP),
        [(float(time_ms) - TIME_ORIGIN_MS) / TIME_SPAN_MS],
        [(horizon - float(step)) / horizon],
        [float(curriculum)],
        (gain - 1.0) / ACT_GAIN_SCALE,
        bias / np.asarray(ACT_BIAS_SCALE_V, dtype=float),
        [float(spec.get("act_delay", 0) or 0) / ACT_DELAY_SCALE],
        [(float(spec.get("noise_mult", 1.0)) - 1.0) / NOISE_MULT_SCALE],
        [(kp - 1.0) / VS_PID_SCALE, (kd - 1.0) / VS_PID_SCALE],
        box_normalized(bias_volts, action_min, action_max),
    ]
    out = np.concatenate([np.ravel(part) for part in parts]).astype(np.float32)
    if out.size != CRITIC_DIM:
        raise RuntimeError(f"critic block is {out.size}, expected {CRITIC_DIM}")
    return saturate_critic(out)
