# -*- coding: utf-8 -*-
"""PPO callback: keep exploration, log errors, and stop a stalled segment."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np

from ray.rllib.callbacks.callbacks import RLlibCallback

from .curriculum import CurriculumState, GatedState, gated_next_level, next_level
from .monitor import EVAL_INTERVAL, SCORE_PER_REWARD, _num, eval_interval, format_monitor_line

LOG_STD_INIT = math.log(0.2)
LOG_STD_MAX = math.log(0.35)
LOG_STD_MIN = math.log(0.05)
LOG_STD_RESET = math.log(0.15)
KL_COEFF_MIN = 0.01
ERR_KEYS = ("err_ip", "err_rmin", "err_rmax", "err_kappa")
PHASES = ("ramp", "flat")
# Training-env settings the in-training validation episode must share with the
# policy; obs_version/obs_blocks/apply_obs_delay are passed separately.
EVAL_SIM_KEYS = ("residual", "pf34_enabled", "pf34_res_ohm", "dref_tau_ms",
                 "init_cs_volt", "obs_delay_steps", "action_operators",
                 "action_bias", "cutoff_ms", "int_mode", "int_clip", "tau_int_ms",
                 "tau_leak_ms")


class DinaTrainCallback(RLlibCallback):
    """Clamp log_std, record channel errors, and request a segment stop."""

    def __init__(self):
        super().__init__()
        self.eval_scores: list[float] = []
        self.early_history: list[tuple[int, float]] = []
        self.best_eval = float("-inf")
        self.curriculum = CurriculumState()
        self.gated = GatedState()
        self._hold_until = -1
        self._last_lifetime_steps = None
        self.monitor_rows: list[dict] = []
        start = os.environ.get("DINA_CURRICULUM_START", "").strip()
        if start:
            self.curriculum.level = float(start)
            self.gated.level = float(start)
        restore_gated_state(self.gated, os.environ.get("DINA_CURRICULUM_RESUME", "").strip())

    def on_algorithm_init(self, *, algorithm, **kwargs):
        install_clip_fraction_stat()
        bc_path = str(_env_config(algorithm).get("init_from_bc") or "").strip()
        if bc_path:
            # BC student already carries the coupled CS/PF prior; do not move its mean.
            from .bc_pretrain import load_student_into_algorithm
            load_student_into_algorithm(algorithm, bc_path)
            return
        try:
            _set_mean_bias(algorithm)
        except Exception as exc:
            print(f"mean bias init failed: {exc}", flush=True)
        try:
            _set_log_std(algorithm, fill_if_wide=True)
        except Exception as exc:
            print(f"log_std init failed: {exc}", flush=True)

    def on_checkpoint_loaded(self, *, algorithm, **kwargs):
        # Restore overwrites the fresh init. Reset std and the KL floor after that.
        try:
            _set_log_std(algorithm, fill_if_wide=False, reset_to=warm_start_log_std())
        except Exception as exc:
            print(f"warm-start log_std reset failed: {exc}", flush=True)
        try:
            _floor_kl(algorithm)
        except Exception as exc:
            print(f"kl floor after restore failed: {exc}", flush=True)
        try:
            _apply_env_lr(algorithm)
        except Exception as exc:
            print(f"learning-rate override failed: {exc}", flush=True)
        try:
            _apply_policy_hparams(algorithm, log=True)
        except Exception as exc:
            print(f"policy hparam override failed: {exc}", flush=True)

    def on_postprocess_trajectory(self, *, postprocessed_batch=None, **kwargs):
        try:
            _attach_prev_policy_obs(postprocessed_batch)
        except Exception as exc:
            print(f"temporal pair failed: {exc}", flush=True)

    def on_episode_step(self, *, episode, **kwargs):
        try:
            absorb_rel_err(episode)
            absorb_step_metrics(episode)
        except Exception as exc:
            print(f"rel_err step failed: {exc}", flush=True)

    def on_episode_end(self, *, episode, **kwargs):
        try:
            commit_rel_err(episode)
            commit_group_metrics(episode)
        except Exception as exc:
            print(f"rel_err commit failed: {exc}", flush=True)

    def on_train_result(self, *, algorithm, result, **kwargs):
        iteration = segment_iteration(result)
        try:
            _set_log_std(algorithm, fill_if_wide=False)
        except Exception as exc:
            print(f"log_std clamp failed: {exc}", flush=True)
        try:
            _floor_kl(algorithm)
        except Exception as exc:
            print(f"kl floor failed: {exc}", flush=True)
        try:
            _apply_policy_hparams(algorithm)
        except Exception as exc:
            print(f"policy hparam override failed: {exc}", flush=True)
        eval_return = None
        try:
            eval_return = _monitor_and_store(self, algorithm, result, iteration)
        except Exception as exc:
            print(f"monitor line failed: {exc}", flush=True)
        try:
            _push_curriculum(self, algorithm, result, iteration)
        except Exception as exc:
            print(f"curriculum update failed: {exc}", flush=True)
        try:
            reason = _apply_stop(self, algorithm, result, iteration, eval_return)
        except Exception as exc:
            print(f"stop check failed: {exc}", flush=True)
            result["dina_stop"] = 0
            reason = ""
        if reason:
            print(f"dina_stop=1 reason={reason}", flush=True)
        try:
            _set_completed_iters(algorithm, iteration)
        except Exception as exc:
            print(f"temporal coeff schedule failed: {exc}", flush=True)
        try:
            _append_diagnostics(algorithm, result, iteration)
        except Exception as exc:
            print(f"diagnostics row failed: {exc}", flush=True)


def segment_iteration(result: dict) -> int:
    """Number of iterations in this segment, not the restored lifetime count.

    A warm start reloads Algorithm._iteration. Tune still counts
    iterations_since_restore from 1. Progress plots and the stop rules use
    that segment counter, written back into training_iteration.
    """
    segment = result.get("iterations_since_restore")
    if segment not in (None, ""):
        iteration = int(segment)
        result["training_iteration"] = iteration
        return iteration
    return int(result.get("training_iteration") or 0)


def warm_start_log_std() -> float | None:
    """log std applied when a checkpoint is loaded. DINA_RESET_STD overrides it."""
    raw = os.environ.get("DINA_RESET_STD", "").strip()
    if raw.lower() in ("off", "none", "skip"):
        return None
    if raw == "":
        return LOG_STD_RESET
    value = float(raw)
    if value <= 0.0:
        return None
    return math.log(value)


def min_iters() -> int:
    raw = os.environ.get("DINA_MIN_ITERS", "").strip()
    if not raw:
        return 40
    return max(int(raw), 1)


def apply_mean_bias_(bias, target) -> None:
    """Set the action-mean bias. Used only for a fresh policy."""
    import torch

    values = torch.as_tensor(list(target), dtype=bias.dtype, device=bias.device)
    with torch.no_grad():
        bias.copy_(values)


def mean_init_target(env_config: dict) -> list[float]:
    """Initial action mean. With the start bias, action 0 already is the bias voltage."""
    residual = env_config.get("residual") or {}
    bias = env_config.get("action_bias") or {}
    if residual.get("enabled") or (isinstance(bias, dict) and bias.get("enabled")):
        width = int(env_config.get("action_dim", 6))
        return [0.0] * width
    target = list(env_config.get("zero_volt_action") or [])
    init_cs = env_config.get("init_cs_volt")
    if target and init_cs is not None and math.isfinite(float(init_cs)):
        from .default_ray import volt_to_normalized
        target[0] = volt_to_normalized(float(init_cs))
    return target


def _set_mean_bias(algorithm) -> None:
    env_config = _env_config(algorithm)
    if not env_config.get("init_policy_mean"):
        return
    target = mean_init_target(env_config)
    if not target:
        return
    bias = _logits_bias(algorithm)
    if bias is None:
        print("mean bias skipped: logits bias not found", flush=True)
        return
    apply_mean_bias_(bias, target)
    _sync_weights(algorithm)


def _logits_bias(algorithm):
    policy = algorithm.get_policy()
    model = getattr(policy, "model", None)
    logits = getattr(model, "_logits", None)
    if logits is None:
        return None
    linear = logits._model[0]
    return getattr(linear, "bias", None)


def apply_log_std_(param, fill_if_wide: bool, reset_to: float | None = None) -> None:
    """Clamp log_std to [log(0.05), log(0.35)]. Optionally fill or reset it."""
    import torch

    with torch.no_grad():
        if reset_to is not None:
            param.fill_(float(reset_to))
        elif fill_if_wide and float(param.detach().max()) > LOG_STD_MAX:
            param.fill_(LOG_STD_INIT)
        param.clamp_(min=LOG_STD_MIN, max=LOG_STD_MAX)


def _set_log_std(algorithm, fill_if_wide: bool, reset_to: float | None = None) -> None:
    param = _log_std_parameter(algorithm)
    if param is None:
        return
    apply_log_std_(param, fill_if_wide, reset_to=reset_to)
    _sync_weights(algorithm)


def apply_kl_coeff_floor_(policy, minimum: float = KL_COEFF_MIN) -> float:
    """Keep the KL penalty from decaying to zero."""
    current = float(getattr(policy, "kl_coeff", minimum))
    if current < minimum:
        current = float(minimum)
        policy.kl_coeff = current
    return current


def _floor_kl(algorithm) -> None:
    policy = algorithm.get_policy()
    if policy is None:
        return
    apply_kl_coeff_floor_(policy)


def apply_policy_hparams_(policy, grad_clip=None, vf_loss_coeff=None) -> bool:
    """Write this run's clip and value-loss weight onto a restored policy.

    Checkpoint restore replaces policy.config with the old run's config, which
    puts grad_clip back to 0.5. The algorithm config is the one for this run.
    """
    changed = False
    updates = {"grad_clip": grad_clip, "vf_loss_coeff": vf_loss_coeff}
    for key, value in updates.items():
        if value is None:
            continue
        current = policy.config.get(key)
        try:
            same = float(current) == float(value)
        except (TypeError, ValueError):
            same = current == value
        if not same:
            policy.config[key] = value
            changed = True
    return changed


def policy_hparams_from_config(config) -> dict:
    """Read grad_clip and vf_loss_coeff from an algorithm config."""
    found = {}
    for key in ("grad_clip", "vf_loss_coeff"):
        value = _lookup_config(config, key)
        if value is not None:
            found[key] = value
    return found


def _lookup_config(config, key):
    if config is None:
        return None
    try:
        if key in config:
            return config[key]
    except Exception:
        pass
    value = getattr(config, key, None)
    if value is not None:
        return value
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, None)
        except Exception:
            return None
    return None


def _apply_policy_hparams(algorithm, log: bool = False) -> None:
    policy = algorithm.get_policy()
    if policy is None or not hasattr(policy, "config"):
        return
    updates = policy_hparams_from_config(algorithm.config)
    changed = apply_policy_hparams_(policy, **updates)
    if changed or log:
        print(
            f"policy_hparams grad_clip={policy.config.get('grad_clip')} "
            f"vf_loss_coeff={policy.config.get('vf_loss_coeff')}",
            flush=True,
        )


def apply_learning_rate_(policy, lr: float) -> None:
    """Write lr onto the policy and its optimizer groups."""
    policy.cur_lr = float(lr)
    for opt in getattr(policy, "_optimizers", []) or []:
        for group in opt.param_groups:
            group["lr"] = float(lr)


def _apply_env_lr(algorithm) -> None:
    raw = os.environ.get("DINA_LR", "").strip()
    if not raw:
        return
    policy = algorithm.get_policy()
    if policy is None:
        return
    apply_learning_rate_(policy, float(raw))


def _sync_weights(algorithm) -> None:
    group = getattr(algorithm, "env_runner_group", None)
    if group is not None and hasattr(group, "sync_weights"):
        group.sync_weights(timeout_seconds=120.0)


def _log_std_parameter(algorithm):
    policy = algorithm.get_policy()
    model = getattr(policy, "model", None)
    if model is None:
        return None
    layer = getattr(model, "_append_free_log_std", None)
    if layer is not None and hasattr(layer, "log_std"):
        return layer.log_std
    for name, param in model.named_parameters():
        if name.endswith("log_std"):
            return param
    return None


def absorb_rel_err(episode) -> None:
    """Add this step's absolute relative error into the episode accumulator."""
    if not hasattr(episode, "last_info_for") or not hasattr(episode, "user_data"):
        return
    info = episode.last_info_for()
    if not isinstance(info, dict):
        return
    rel = info.get("rel_err")
    if rel is None:
        return
    values = [abs(float(value)) for value in list(rel)[:4]]
    if len(values) < 4 or not all(math.isfinite(value) for value in values):
        return
    acc = episode.user_data.setdefault("rel_abs_sum", [0.0, 0.0, 0.0, 0.0])
    count = int(episode.user_data.get("rel_abs_n", 0))
    for index, value in enumerate(values):
        acc[index] += value
    episode.user_data["rel_abs_n"] = count + 1


def _attach_prev_policy_obs(batch) -> None:
    """Store the previous policy observation on each row so a shuffled minibatch
    can still penalize adjacent policy means. Episode boundaries are masked."""
    if batch is None or "obs" not in batch:
        return
    obs = np.asarray(batch["obs"])
    if obs.ndim != 2 or obs.shape[0] == 0:
        return
    from .obs_v3 import OBS_V3_DIM
    width = min(int(OBS_V3_DIM), int(obs.shape[1]))
    prev = np.zeros((obs.shape[0], width), dtype=np.float32)
    if obs.shape[0] > 1:
        prev[1:] = obs[:-1, :width]
    mask = np.ones(obs.shape[0], dtype=np.float32)
    mask[0] = 0.0
    dones = batch["dones"] if "dones" in batch else None
    if dones is not None:
        flags = np.asarray(dones).astype(np.float32).reshape(-1)
        if flags.shape[0] == obs.shape[0] and obs.shape[0] > 1:
            mask[1:] = 1.0 - flags[:-1]
    batch["prev_policy_obs"] = prev
    batch["temporal_mask"] = mask


def _set_completed_iters(algorithm, iteration: int) -> None:
    policy = algorithm.get_policy()
    model = getattr(policy, "model", None)
    if model is not None and hasattr(model, "completed_iters"):
        model.completed_iters = int(iteration)


def _absorb_voltage(data: dict, info: dict) -> None:
    volts = info.get("total_volts")
    if volts is None:
        return
    from .default_ray import ACTION_MAX, ACTION_MIN
    from .obs_v3 import VOLT_HALF_RANGE_V
    volts = np.asarray(volts, dtype=float).ravel()[:6]
    if volts.size < 6:
        return
    prev = data.get("prev_total_volts")
    if prev is not None:
        du = (volts - np.asarray(prev, dtype=float).ravel()[:6]) / VOLT_HALF_RANGE_V
        data["du2_sum"] = float(data.get("du2_sum", 0.0)) + float(np.mean(du ** 2))
        data["du_n"] = int(data.get("du_n", 0)) + 1
    lo = np.asarray(ACTION_MIN, dtype=float)
    hi = np.asarray(ACTION_MAX, dtype=float)
    near = (np.abs(volts - lo) < 1.0) | (np.abs(volts - hi) < 1.0)
    sat = data.setdefault("sat_sum", [0.0] * 6)
    for index in range(6):
        sat[index] = float(sat[index]) + float(near[index])
    data["sat_n"] = int(data.get("sat_n", 0)) + 1
    data["prev_total_volts"] = [float(value) for value in volts]


def _absorb_kappa_bucket(data: dict, info: dict, phase) -> None:
    if phase not in PHASES or info.get("failure"):
        return
    target = info.get("target")
    rel = info.get("rel_err")
    if target is None or rel is None:
        return
    try:
        kappa = float(np.asarray(target, dtype=float).ravel()[3])
        error = abs(float(list(rel)[3]))
    except (TypeError, ValueError, IndexError):
        return
    if not math.isfinite(kappa) or not math.isfinite(error):
        return
    if kappa < 1.5:
        bucket = "lo"
    elif kappa < 1.7:
        bucket = "mid"
    else:
        bucket = "hi"
    key = f"kappa_{phase}_{bucket}"
    data[f"{key}_sum"] = float(data.get(f"{key}_sum", 0.0)) + error
    data[f"{key}_n"] = int(data.get(f"{key}_n", 0)) + 1


def _learner_stat(result: dict, name: str) -> float:
    return _metric(result, f"info/learner/default_policy/learner_stats/{name}")


def _append_diagnostics(algorithm, result: dict, iteration: int) -> None:
    from .diagnostics import append_row
    run_dir = os.environ.get("DINA_RUN_DIR", "").strip()
    if not run_dir:
        return
    stds = [float("nan")] * 6
    try:
        param = _log_std_parameter(algorithm)
        if param is not None:
            values = np.exp(param.detach().cpu().numpy()).ravel()
            for index, value in enumerate(values[:6]):
                stds[index] = float(value)
    except Exception:
        pass
    model = getattr(algorithm.get_policy(), "model", None)
    temporal_penalty = float("nan")
    temporal_coeff = float("nan")
    smooth_penalty = float("nan")
    if model is not None and hasattr(model, "metrics"):
        stats = model.metrics() or {}
        temporal_penalty = float(stats.get("temporal_penalty", float("nan")))
        temporal_coeff = float(stats.get("temporal_coeff", float("nan")))
        smooth_penalty = float(stats.get("smooth_penalty", float("nan")))
    if not math.isfinite(temporal_coeff) and model is not None and hasattr(model, "temporal_coeff_now"):
        temporal_coeff = float(model.temporal_coeff_now())
    sat_channels = [_mean_metric(result, f"sat_{index}") for index in range(6)]
    finite_sat = [value for value in sat_channels if math.isfinite(value)]
    coil_peaks = [_mean_metric(result, f"coil_util_max_{index}") for index in range(11)]
    finite_coil = [value for value in coil_peaks if math.isfinite(value)]
    row = {
        "iteration": int(iteration),
        "env_steps": _metric(result, "num_env_steps_sampled_lifetime"),
        "time_s": _metric(result, "time_this_iter_s"),
        "return_mean": _metric(result, "env_runners/episode_return_mean"),
        "len_mean": _metric(result, "env_runners/episode_len_mean"),
        "per_step": _mean_metric(result, "per_step_clean"),
        "kl": _learner_stat(result, "kl"),
        "kl_coeff": _learner_stat(result, "cur_kl_coeff"),
        "entropy": _learner_stat(result, "entropy"),
        "explained_var": _learner_stat(result, "vf_explained_var"),
        "policy_loss": _learner_stat(result, "policy_loss"),
        "vf_loss": _learner_stat(result, "vf_loss"),
        "grad_gnorm": _metric(result, "info/learner/default_policy/learner_stats/grad_gnorm"),
        "clip_frac": _learner_stat(result, "clip_frac"),
        "temporal_coeff": temporal_coeff,
        "temporal_penalty": temporal_penalty,
        "smooth_penalty": smooth_penalty,
        "curriculum_level": _metric(result, "dina/curriculum_level"),
        "early_frac": early_fraction_from_result(result),
        "early_disrupt": _mean_metric(result, "end_early_disrupt"),
        "mid_disrupt": _mean_metric(result, "end_mid_disrupt"),
        "overlimit": _mean_metric(result, "end_overlimit"),
        "err_ip_ramp": _mean_metric(result, "err_ip_ramp"),
        "err_ip_flat": _mean_metric(result, "err_ip_flat"),
        "err_rmin_ramp": _mean_metric(result, "err_rmin_ramp"),
        "err_rmin_flat": _mean_metric(result, "err_rmin_flat"),
        "err_rmax_ramp": _mean_metric(result, "err_rmax_ramp"),
        "err_rmax_flat": _mean_metric(result, "err_rmax_flat"),
        "err_kappa_ramp": _mean_metric(result, "err_kappa_ramp"),
        "err_kappa_flat": _mean_metric(result, "err_kappa_flat"),
        "err_kappa_flat_two_phase": _mean_metric(result, "err_kappa_flat_two_phase"),
        "err_kappa_flat_table": _mean_metric(result, "err_kappa_flat_table"),
        "err_kappa_flat_table_variant": _mean_metric(result, "err_kappa_flat_table_variant"),
        "err_kappa_flat_lo": _mean_metric(result, "err_kappa_flat_lo"),
        "err_kappa_flat_mid": _mean_metric(result, "err_kappa_flat_mid"),
        "err_kappa_flat_hi": _mean_metric(result, "err_kappa_flat_hi"),
        "du_rms": _mean_metric(result, "du_rms"),
        "sat_mean": float(np.mean(finite_sat)) if finite_sat else float("nan"),
        "coil_util_max": float(np.max(finite_coil)) if finite_coil else float("nan"),
        "int_ip_mean_flat": _mean_metric(result, "int_ip_mean_flat"),
        "int_ip_sat_flat": _mean_metric(result, "int_ip_sat_flat"),
        "int_pause_flat": _mean_metric(result, "int_pause_flat"),
        "flat_wall_frac": _mean_metric(result, "flat_wall_frac"),
        "kappa_overshoot": _mean_metric(result, "kappa_overshoot"),
        "wall_leave_ms": _mean_metric(result, "wall_leave_ms"),
        "wall_leave_disrupt": _mean_metric(result, "wall_leave_disrupt"),
        "death_ramp": _mean_metric(result, "death_ramp"),
        "death_flat_early": _mean_metric(result, "death_flat_early"),
        "death_flat_late": _mean_metric(result, "death_flat_late"),
    }
    for index, value in enumerate(stds):
        row[f"std_{index}"] = value
    append_row(run_dir, row)


def absorb_step_metrics(episode) -> None:
    """Accumulate non-terminal reward, ramp CS voltage, and coil-norm peaks."""
    info = episode.last_info_for() if hasattr(episode, "last_info_for") else None
    if not isinstance(info, dict) or not hasattr(episode, "user_data"):
        return
    data = episode.user_data
    if not info.get("failure") and info.get("reward_scaled") is not None:
        data["reward_clean_sum"] = float(data.get("reward_clean_sum", 0.0)) + float(info["reward_scaled"])
        data["reward_clean_n"] = int(data.get("reward_clean_n", 0)) + 1
    params = info.get("target_params") if isinstance(info.get("target_params"), dict) else {}
    t0 = float(params.get("t0_ms", info.get("start_ms", 0.0)) or 0.0)
    ramp = float(params.get("ip_ramp_ms") or 0.0)
    time_ms = float(info.get("time_ms") or 0.0)
    phase = info.get("phase")
    if phase in PHASES:
        in_ramp = phase == "ramp"
    else:
        in_ramp = ramp <= 0.0 or time_ms <= t0 + ramp
    rel = info.get("rel_err")
    if phase in PHASES and rel is not None and not info.get("failure"):
        values = [abs(float(value)) for value in list(rel)[:4]]
        if len(values) == 4 and all(math.isfinite(value) for value in values):
            acc = data.setdefault(f"rel_{phase}_sum", [0.0, 0.0, 0.0, 0.0])
            for index, value in enumerate(values):
                acc[index] += value
            data[f"rel_{phase}_n"] = int(data.get(f"rel_{phase}_n", 0)) + 1
    if phase == "flat" and not info.get("failure"):
        data["reached_flat"] = 1.0
    if in_ramp and not info.get("failure") and info.get("cs_command_v") is not None:
        data["cs_v_sum"] = float(data.get("cs_v_sum", 0.0)) + float(info["cs_command_v"])
        data["cs_v_n"] = int(data.get("cs_v_n", 0)) + 1
    peaks = data.setdefault("ipf_absmax", [0.0] * 11)
    for index, value in enumerate(list(info.get("ipf_norm_abs") or [])[:11]):
        peaks[index] = max(float(peaks[index]), float(value))
    util_peak = data.setdefault("coil_util_max", [0.0] * 11)
    for index, value in enumerate(list(info.get("coil_util") or [])[:11]):
        util_peak[index] = max(float(util_peak[index]), abs(float(value)))
    if info.get("current_overlimit"):
        data["current_overlimit"] = 1.0
    _absorb_voltage(data, info)
    _absorb_kappa_bucket(data, info, phase)
    _absorb_r8(data, info, phase)
    data["ip_end_kA"] = float(info.get("Ip", data.get("ip_end_kA", float("nan"))) or 0.0) / 1000.0
    data["disrupted"] = 1.0 if info.get("failure") else 0.0
    if "replayed" in info:
        data["replayed"] = 1.0 if info["replayed"] else 0.0
    if info.get("terminal_reward") is not None:
        data["terminal_reward"] = float(info["terminal_reward"])
    data["target_mode"] = str(params.get("mode") or data.get("target_mode") or "table")
    scale = params.get("ip_scale")
    data["ip_scale"] = None if scale is None else float(scale)


def _absorb_r8(data: dict, info: dict, phase) -> None:
    """Integral state, wall contact, kappa overshoot, and the leave-wall time."""
    time_ms = float(info.get("time_ms") or 0.0)
    if math.isfinite(time_ms):
        data["end_ms"] = time_ms
    if info.get("on_wall"):
        data["was_on_wall"] = 1.0
        data["on_wall"] = 1.0
    elif data.get("was_on_wall") and data.get("on_wall") and data.get("wall_leave_ms") is None:
        data["on_wall"] = 0.0
        data["wall_leave_ms"] = time_ms
    alive = not info.get("failure")
    if phase == "flat" and alive:
        data["flat_n"] = int(data.get("flat_n", 0)) + 1
        if info.get("wall_contact"):
            data["flat_wall_n"] = int(data.get("flat_wall_n", 0)) + 1
        e_int = list(info.get("e_int") or [])
        paused = list(info.get("int_paused") or [])
        at_clip = list(info.get("int_at_clip") or [])
        if e_int:
            data["int_abs_sum"] = float(data.get("int_abs_sum", 0.0)) + abs(float(e_int[0]))
            data["int_n"] = int(data.get("int_n", 0)) + 1
        if at_clip and bool(at_clip[0]):
            data["int_sat_n"] = int(data.get("int_sat_n", 0)) + 1
        if paused and bool(paused[0]):
            data["int_pause_n"] = int(data.get("int_pause_n", 0)) + 1
    if alive and info.get("kappa_meas") is not None and info.get("kappa_ref") is not None:
        try:
            over = float(info["kappa_meas"]) - float(info["kappa_ref"])
        except (TypeError, ValueError):
            over = float("nan")
        if math.isfinite(over):
            prev = data.get("kappa_overshoot")
            data["kappa_overshoot"] = over if prev is None else max(float(prev), over)


def _commit_r8(episode, data: dict) -> None:
    from .wall import WALL_LEAVE_WINDOW_MS

    flat_n = int(data.get("flat_n", 0))
    if flat_n > 0:
        episode.custom_metrics["flat_wall_frac"] = float(data.get("flat_wall_n", 0)) / flat_n
        episode.custom_metrics["int_ip_sat_flat"] = float(data.get("int_sat_n", 0)) / flat_n
        episode.custom_metrics["int_pause_flat"] = float(data.get("int_pause_n", 0)) / flat_n
    int_n = int(data.get("int_n", 0))
    if int_n > 0:
        episode.custom_metrics["int_ip_mean_flat"] = float(data.get("int_abs_sum", 0.0)) / int_n
    if data.get("kappa_overshoot") is not None:
        episode.custom_metrics["kappa_overshoot"] = float(data["kappa_overshoot"])
    if data.get("wall_leave_ms") is not None:
        episode.custom_metrics["wall_leave_ms"] = float(data["wall_leave_ms"])
    leave = data.get("wall_leave_ms")
    disrupted = float(data.get("disrupted", 0.0)) >= 0.5
    if disrupted and leave is not None:
        dt = float(data.get("end_ms", leave)) - float(leave)
        episode.custom_metrics["wall_leave_disrupt"] = float(0.0 <= dt <= WALL_LEAVE_WINDOW_MS)
    else:
        episode.custom_metrics["wall_leave_disrupt"] = 0.0
    end_ms = float(data.get("end_ms", float("nan")))
    over = float(data.get("current_overlimit", 0.0)) >= 0.5
    ramp = flat_early = flat_late = 0.0
    if disrupted and not over and math.isfinite(end_ms):
        if end_ms < 800.0:
            ramp = 1.0
        elif end_ms < 1000.0:
            flat_early = 1.0
        else:
            flat_late = 1.0
    episode.custom_metrics["death_ramp"] = ramp
    episode.custom_metrics["death_flat_early"] = flat_early
    episode.custom_metrics["death_flat_late"] = flat_late


def commit_group_metrics(episode) -> None:
    """Split tracking error by target mode and Ip scale, plus clean reward."""
    if not hasattr(episode, "user_data") or not hasattr(episode, "custom_metrics"):
        return
    data = episode.user_data
    count = int(data.get("rel_abs_n", 0))
    acc = data.get("rel_abs_sum") or []
    mode = str(data.get("target_mode") or "table")
    if count > 0 and len(acc) >= 4:
        for key, total in zip(ERR_KEYS, acc):
            episode.custom_metrics[f"{key}_{mode}"] = float(total) / count
        scale = data.get("ip_scale")
        if scale is not None and math.isfinite(float(scale)):
            bucket = int(round(float(scale) * 10.0))
            episode.custom_metrics[f"err_ip_s{bucket:02d}"] = float(acc[0]) / count
    for phase in PHASES:
        n_phase = int(data.get(f"rel_{phase}_n", 0))
        acc_phase = data.get(f"rel_{phase}_sum") or []
        if n_phase > 0 and len(acc_phase) >= 4:
            for key, total in zip(ERR_KEYS, acc_phase):
                value = float(total) / n_phase
                episode.custom_metrics[f"{key}_{phase}"] = value
                episode.custom_metrics[f"{key}_{phase}_{mode}"] = value
    if "disrupted" in data:
        episode.custom_metrics["survive_800"] = float(data.get("reached_flat", 0.0))
    clean_n = int(data.get("reward_clean_n", 0))
    if clean_n > 0:
        episode.custom_metrics["per_step_clean"] = 100.0 * float(data.get("reward_clean_sum", 0.0)) / clean_n
    cs_n = int(data.get("cs_v_n", 0))
    if cs_n > 0:
        episode.custom_metrics["cs_v_mean"] = float(data.get("cs_v_sum", 0.0)) / cs_n
    if data.get("ip_end_kA") is not None:
        episode.custom_metrics["ip_end_kA"] = float(data["ip_end_kA"])
    if "disrupted" in data:
        episode.custom_metrics["disrupted"] = float(data["disrupted"])
    if "replayed" in data:
        replayed = float(data["replayed"])
        episode.custom_metrics["replayed"] = replayed
        length = getattr(episode, "length", None)
        if not replayed and length is not None:
            # early_frac counts replays too; these keep the fresh-draw rates visible.
            n_steps = int(length)
            episode.custom_metrics["early_fresh"] = float(n_steps < 80)
            if "disrupted" in data:
                disrupted = float(data["disrupted"])
                episode.custom_metrics["disrupted_fresh"] = disrupted
                # 80–400 steps, the band early replay does not touch.
                episode.custom_metrics["mid_fresh"] = float(
                    disrupted >= 0.5 and 80 <= n_steps <= 400)
    # Ratio of means below gives a step-weighted clean score across episodes.
    episode.custom_metrics["clean_sum"] = 100.0 * float(data.get("reward_clean_sum", 0.0))
    episode.custom_metrics["clean_n"] = float(clean_n)
    if data.get("terminal_reward") is not None:
        episode.custom_metrics["terminal_reward"] = float(data["terminal_reward"])
    for index, value in enumerate(list(data.get("ipf_absmax") or [])[:11]):
        episode.custom_metrics[f"obs_ipf_absmax_{index}"] = float(value)
    for index, value in enumerate(list(data.get("coil_util_max") or [])[:11]):
        episode.custom_metrics[f"coil_util_max_{index}"] = float(value)
    episode.custom_metrics["current_overlimit"] = float(data.get("current_overlimit", 0.0))
    du_n = int(data.get("du_n", 0))
    if du_n > 0:
        episode.custom_metrics["du_rms"] = math.sqrt(float(data.get("du2_sum", 0.0)) / du_n)
    sat_n = int(data.get("sat_n", 0))
    if sat_n > 0:
        sat = list(data.get("sat_sum") or [])
        for index, total in enumerate(sat[:6]):
            episode.custom_metrics[f"sat_{index}"] = float(total) / sat_n
    length = getattr(episode, "length", None)
    over = float(data.get("current_overlimit", 0.0))
    disrupted = float(data.get("disrupted", 0.0))
    if length is not None:
        n_steps = int(length)
        episode.custom_metrics["end_early_disrupt"] = float(
            disrupted >= 0.5 and over < 0.5 and n_steps < 80)
        episode.custom_metrics["end_mid_disrupt"] = float(
            disrupted >= 0.5 and over < 0.5 and 80 <= n_steps <= 400)
        episode.custom_metrics["end_overlimit"] = over
    for bucket in ("lo", "mid", "hi"):
        for phase in PHASES:
            key = f"kappa_{phase}_{bucket}"
            count = int(data.get(f"{key}_n", 0))
            if count > 0:
                episode.custom_metrics[f"err_kappa_{phase}_{bucket}"] = (
                    float(data.get(f"{key}_sum", 0.0)) / count)
    _commit_r8(episode, data)


def commit_rel_err(episode) -> None:
    """Write the episode-mean absolute relative error into custom metrics."""
    if not hasattr(episode, "user_data") or not hasattr(episode, "custom_metrics"):
        return
    count = int(episode.user_data.get("rel_abs_n", 0))
    if count <= 0:
        return
    acc = episode.user_data.get("rel_abs_sum") or []
    if len(acc) < 4:
        return
    for key, total in zip(ERR_KEYS, acc):
        episode.custom_metrics[key] = float(total) / count


def decide_dina_stop(iteration: int, eval_scores: list[float],
                     early_history: list[tuple[int, float]], stop_file: bool,
                     min_iters_required: int = 40, hold: bool = False) -> str:
    """Return why this segment should stop, or "" to keep training."""
    if stop_file:
        return "STOP 文件"
    if hold:
        return ""
    if _early_disruption_streak(early_history):
        return "连续 10 轮早期破裂比例高于 0.3"
    if (iteration >= int(min_iters_required) and len(eval_scores) >= 5
            and _eval_plateau(eval_scores)):
        return "最近 4 次验证没有超过历史最好的 1%"
    return ""


def _early_disruption_streak(history: list[tuple[int, float]]) -> bool:
    if len(history) < 10:
        return False
    last = history[-10:]
    iters = [item[0] for item in last]
    if iters[-1] <= 30 or iters[-1] - iters[0] != 9:
        return False
    return all(value > 0.3 for _, value in last)


def _eval_plateau(scores: list[float]) -> bool:
    prior = max(scores[:-4])
    recent = max(scores[-4:])
    return recent <= prior * 1.01


def _push_curriculum(callback, algorithm, result: dict, iteration: int) -> None:
    """Raise the shared difficulty and tell every env, with a file as backup."""
    env_config = _env_config(algorithm)
    mode = str(env_config.get("curriculum_mode", "perf"))
    if mode == "fixed":
        level = float(env_config.get("curriculum_level", callback.curriculum.level))
        callback.curriculum.level = level
    elif mode == "gated":
        previous = float(callback.gated.level)
        steps = _iteration_env_steps(callback, result)
        level = gated_next_level(
            callback.gated, steps, early_fraction_from_result(result),
            _mean_metric(result, "err_ip_ramp_two_phase"),
            _mean_metric(result, "err_ip_flat_two_phase"),
            _mean_metric(result, "end_mid_disrupt"))
        callback.curriculum.level = level
        callback.curriculum.forced = int(callback.gated.forced)
        if level > previous + 1e-9:
            callback._hold_until = int(iteration) + 10
            print(f"curriculum gated level {previous:.2f} -> {level:.2f} "
                  f"forced={callback.gated.forced}", flush=True)
    else:
        returns = _metric(result, "env_runners/episode_return_mean")
        length = _metric(result, "env_runners/episode_len_mean")
        fallback = float(returns) / max(float(length), 1.0) * 100.0
        dina_now = result.get("dina") if isinstance(result.get("dina"), dict) else {}
        clean = float(dina_now.get("per_step_clean", float("nan")))
        if not math.isfinite(clean):
            clean = _mean_metric(result, "per_step_clean")
        per_step = clean if math.isfinite(clean) else fallback
        previous = float(callback.curriculum.level)
        level = next_level(
            callback.curriculum, per_step, early_fraction_from_result(result),
            mode=mode, iteration=int(iteration),
            ramp_iters=int(env_config.get("curriculum_ramp_iters", 60)),
            step=float(env_config.get("curriculum_step", 0.25)),
            score_gate=float(env_config.get("curriculum_score_gate", 65.0)),
            early_gate=float(env_config.get("curriculum_early_gate", 0.10)),
        )
        if level > previous + 1e-9:
            callback._hold_until = int(iteration) + 10
    extra = gated_state_payload(callback.gated) if mode == "gated" else None
    _broadcast_curriculum(algorithm, level, env_config, extra)
    dina = result.setdefault("dina", {})
    if isinstance(dina, dict):
        dina["curriculum_level"] = float(level)
        if mode == "gated":
            dina["curriculum_passes"] = int(callback.gated.passes)
            dina["curriculum_steps_at_level"] = int(callback.gated.steps_at_level)
            for phase in PHASES:
                dina[f"err_ip_{phase}_two_phase"] = _mean_metric(result, f"err_ip_{phase}_two_phase")
        dina["curriculum_forced"] = int(callback.curriculum.forced)
        dina["early_frac"] = early_fraction_from_result(result)
        dina["early_frac_fresh"] = _mean_metric(result, "early_fresh")
        dina["disrupted_fresh"] = _mean_metric(result, "disrupted_fresh")
        dina["mid_frac_fresh"] = _mean_metric(result, "mid_fresh")
        dina["replay_frac"] = _mean_metric(result, "replayed")
        dina["per_step_clean"] = _mean_metric(result, "per_step_clean")


def _iteration_env_steps(callback, result: dict) -> int:
    """Environment steps sampled in this iteration (gates count env steps, plan 6)."""
    for key in ("num_env_steps_sampled_this_iter", "env_runners/num_env_steps_sampled"):
        value = _metric(result, key)
        if math.isfinite(value) and value > 0:
            return int(value)
    lifetime = _metric(result, "num_env_steps_sampled_lifetime")
    if not math.isfinite(lifetime):
        lifetime = _metric(result, "num_env_steps_sampled")
    if not math.isfinite(lifetime):
        return 0
    previous = callback._last_lifetime_steps
    callback._last_lifetime_steps = int(lifetime)
    return int(lifetime) - int(previous) if previous is not None else int(lifetime)


def gated_state_payload(state: GatedState) -> dict:
    return {"gated": {"level": float(state.level), "passes": int(state.passes),
                      "steps_at_level": int(state.steps_at_level),
                      "steps_since_check": int(state.steps_since_check),
                      "forced": int(state.forced), "history": list(state.history)}}


def restore_gated_state(state: GatedState, path: str) -> bool:
    """Resume the gated curriculum from a previous segment's curriculum.json."""
    if not path or not Path(path).is_file():
        return False
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    saved = payload.get("gated") or {"level": payload.get("level", state.level)}
    state.level = float(saved.get("level", state.level))
    state.passes = int(saved.get("passes", 0))
    state.steps_at_level = int(saved.get("steps_at_level", 0))
    state.steps_since_check = int(saved.get("steps_since_check", 0))
    state.forced = int(saved.get("forced", 0))
    state.history = list(saved.get("history") or [])
    return True


def _broadcast_curriculum(algorithm, level: float, env_config: dict,
                          extra: dict | None = None) -> None:
    body = {"level": float(level)}
    body.update(extra or {})
    payload = json.dumps(body)
    path = env_config.get("curriculum_file") or ""
    if not path:
        run_dir = os.environ.get("DINA_RUN_DIR", "").strip()
        if run_dir:
            path = str(Path(run_dir) / "curriculum.json")
    if path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload, encoding="utf-8")
    for name in ("env_runner_group", "workers"):
        group = getattr(algorithm, name, None)
        foreach = getattr(group, "foreach_env", None) if group is not None else None
        if foreach is None:
            continue
        try:
            foreach(lambda env, value=level: env.set_curriculum_level(value))
        except Exception as exc:
            print(f"curriculum foreach_env via {name} failed: {exc}", flush=True)


def _quiz_at(iteration: int) -> tuple[float, float]:
    """Latest 4-episode quiz at or before this iteration: (survivals, score)."""
    run_dir = os.environ.get("DINA_RUN_DIR", "").strip()
    if not run_dir:
        return float("nan"), float("nan")
    path = Path(run_dir) / "eval_node" / "val_history.csv"
    if not path.is_file():
        return float("nan"), float("nan")
    survive = float("nan")
    score = float("nan")
    try:
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                done = _finite_metric(row.get("iteration"))
                if done is None or int(done) > int(iteration):
                    continue
                got_s = _finite_metric(row.get("val_survive_full"))
                got_q = _finite_metric(row.get("val_mean_step_score"))
                if got_s is not None:
                    survive = got_s
                if got_q is not None:
                    score = got_q
    except OSError:
        return float("nan"), float("nan")
    return survive, score


def _finite_metric(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _apply_stop(callback, algorithm, result: dict, iteration: int,
                eval_return) -> str:
    frac = early_fraction_from_result(result)
    if math.isfinite(frac):
        callback.early_history.append((int(iteration), float(frac)))
    if eval_return is not None and math.isfinite(float(eval_return)):
        callback.eval_scores.append(float(eval_return) * SCORE_PER_REWARD)
    quiz_survive, quiz_score = _quiz_at(int(iteration))
    dina_now = result.get("dina") if isinstance(result.get("dina"), dict) else {}
    level = float(dina_now.get("curriculum_level", callback.curriculum.level))
    callback.monitor_rows.append({
        "iteration": int(iteration),
        "curriculum_level": level,
        "score": _mean_metric(result, "per_step_clean"),
        "mid": _mean_metric(result, "end_mid_disrupt"),
        "quiz_survive": quiz_survive,
        "quiz_score": quiz_score,
    })
    env_config = _env_config(algorithm)
    rules_on = bool(env_config.get("stop_rules", True))
    hold = int(iteration) < int(getattr(callback, "_hold_until", -1))
    reason = decide_dina_stop(
        iteration, callback.eval_scores, callback.early_history,
        _stop_requested(algorithm), min_iters(),
        hold=hold or not rules_on)
    if not reason and rules_on:
        from .stagnation import stagnation_reason
        reason = stagnation_reason(callback.monitor_rows)
    result["dina_stop"] = 1 if reason else 0
    return reason


def early_fraction_from_result(result: dict) -> float:
    lengths = _lengths_from_result(result)
    if not lengths:
        return float("nan")
    return sum(1 for value in lengths if value < 80) / len(lengths)


def _lengths_from_result(result: dict) -> list[float]:
    runners = result.get("env_runners") if isinstance(result.get("env_runners"), dict) else {}
    hist = runners.get("hist_stats") if isinstance(runners.get("hist_stats"), dict) else {}
    lengths = hist.get("episode_lengths")
    if lengths is None:
        lengths = result.get("env_runners/hist_stats/episode_lengths")
    if isinstance(lengths, str):
        import ast
        try:
            lengths = ast.literal_eval(lengths)
        except (ValueError, SyntaxError):
            return []
    if lengths is None:
        return []
    try:
        return [float(value) for value in lengths]
    except TypeError:
        return []


def _monitor_and_store(callback, algorithm, result: dict, iteration: int):
    eval_return = None
    eval_steps = float("nan")
    eval_errors = None
    ip_plateau = float("nan")
    offline = str(_env_config(algorithm).get("eval_mode", "sync")) in ("offline", "off")
    if not offline and (iteration == 1 or (iteration > 0 and iteration % eval_interval() == 0)):
        eval_return, eval_steps, eval_errors, ip_plateau = _maybe_evaluate(algorithm)
        _maybe_save_best(callback, algorithm, iteration, eval_return, eval_errors, ip_plateau)
    _store_eval(result, float("nan") if eval_return is None else eval_return, eval_steps)
    _store_errors(result, eval_errors, ip_plateau)
    line = format_monitor_line(
        iteration,
        _metric(result, "env_runners/episode_return_mean"),
        _metric(result, "env_runners/episode_len_mean"),
        _metric(result, "info/learner/default_policy/learner_stats/entropy"),
        _metric(result, "info/learner/default_policy/learner_stats/vf_explained_var"),
        _metric(result, "num_env_steps_sampled_throughput_per_sec"),
        eval_return,
    )
    line += (
        f" per_step_clean={_num(_mean_metric(result, 'per_step_clean'))}"
        f" cs_v_mean={_num(_mean_metric(result, 'cs_v_mean'))}"
        f" err_ip_anchored_random={_num(_mean_metric(result, 'err_ip_anchored_random'))}"
        f" err_ip_ramp_two_phase={_num(_mean_metric(result, 'err_ip_ramp_two_phase'))}"
        f" err_ip_flat_two_phase={_num(_mean_metric(result, 'err_ip_flat_two_phase'))}"
        f" survive_800={_num(_mean_metric(result, 'survive_800'))}"
    )
    print(line, flush=True)
    path = _monitor_log_path(algorithm)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return eval_return


def _maybe_evaluate(algorithm) -> tuple[float, float, list[float] | None, float]:
    port = _evaluation_port(algorithm)
    if port is None:
        return float("nan"), float("nan"), None, float("nan")
    from .eval_episode import run_validation_episode

    env_config = _env_config(algorithm)
    outcome = run_validation_episode(
        port, _policy_action(algorithm.get_policy()),
        observation_dim=int(env_config.get("observation_dim", 8)),
        obs_version=str(env_config.get("obs_version", "v1")),
        obs_blocks=env_config.get("obs_blocks"),
        apply_obs_delay=bool(env_config.get("apply_obs_delay", True)),
        sim_overrides={key: env_config[key] for key in EVAL_SIM_KEYS if key in env_config},
    )
    value = float(outcome["return"])
    steps = float(outcome["steps"])
    errors = [float(item) for item in outcome.get("rel_err_mean") or []]
    ip_plateau = float(outcome.get("ip_800_900", float("nan")))
    shown = value * SCORE_PER_REWARD
    err_text = " ".join(
        f"{key}={errors[index]:.4f}" for index, key in enumerate(ERR_KEYS)
        if index < len(errors)
    )
    print(
        f"eval_return={shown:.6f} steps={int(steps)} "
        f"shot={outcome['shot']} port={outcome['port']} {err_text} "
        f"ip_800_900={ip_plateau:.3f}",
        flush=True,
    )
    return value, steps, errors, ip_plateau


def _maybe_save_best(callback, algorithm, iteration: int, eval_return,
                     errors, ip_plateau: float) -> None:
    if eval_return is None or not math.isfinite(float(eval_return)):
        return
    shown = float(eval_return) * SCORE_PER_REWARD
    if shown <= callback.best_eval:
        return
    callback.best_eval = shown
    _save_best_eval(algorithm, iteration, shown, errors, ip_plateau)


def _save_best_eval(algorithm, iteration: int, score: float, errors,
                    ip_plateau: float) -> None:
    save_dir = _save_dir(algorithm)
    if save_dir is None:
        return
    staging = save_dir / "_best_monitor_staging"
    dest = save_dir / "best_monitor"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    algorithm.save_checkpoint(str(staging))
    if dest.exists():
        shutil.rmtree(dest)
    staging.rename(dest)
    payload = {
        "iteration": int(iteration),
        "eval_return_percent": float(score),
        "rel_err_mean": list(errors or []),
        "ip_800_900": None if not math.isfinite(ip_plateau) else float(ip_plateau),
    }
    (save_dir / "best_monitor_meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best_monitor updated iter={iteration} score={score:.4f}", flush=True)


def _store_eval(result: dict, value: float, steps: float) -> None:
    evaluation = result.setdefault("evaluation", {})
    if not isinstance(evaluation, dict):
        evaluation = {}
        result["evaluation"] = evaluation
    runners = evaluation.setdefault("env_runners", {})
    runners["episode_return_mean"] = value
    runners["episode_len_mean"] = steps


def _store_errors(result: dict, eval_errors, ip_plateau: float) -> None:
    dina = result.setdefault("dina", {})
    if not isinstance(dina, dict):
        dina = {}
        result["dina"] = dina
    for key in ERR_KEYS:
        dina[key] = _mean_metric(result, key)
    for index, key in enumerate(ERR_KEYS):
        if eval_errors is None or index >= len(eval_errors):
            dina[f"eval_{key}"] = float("nan")
        else:
            dina[f"eval_{key}"] = float(eval_errors[index])
    dina["eval_ip_800_900"] = float(ip_plateau)
    for key in ("per_step_clean", "cs_v_mean", "err_ip_anchored_random", "ip_end_kA",
                "disrupted", "disrupted_fresh", "terminal_reward", "survive_800",
                "err_ip_ramp", "err_ip_flat",
                "err_ip_ramp_two_phase", "err_ip_flat_two_phase"):
        dina[key] = _mean_metric(result, key)
    dina["mid_frac_fresh"] = _mean_metric(result, "mid_fresh")
    clean_sum = _mean_metric(result, "clean_sum")
    clean_n = _mean_metric(result, "clean_n")
    if math.isfinite(clean_sum) and math.isfinite(clean_n) and clean_n > 0:
        dina["per_step_clean_episode_mean"] = dina["per_step_clean"]
        dina["per_step_clean"] = clean_sum / clean_n
    for index in range(11):
        dina[f"obs_ipf_absmax_{index}"] = _mean_metric(result, f"obs_ipf_absmax_{index}")


def _mean_metric(result: dict, name: str) -> float:
    sources = []
    runners = result.get("env_runners")
    if isinstance(runners, dict):
        sources.append(runners.get("custom_metrics") or {})
    sources.append(result.get("custom_metrics") or {})
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in (f"{name}_mean", name):
            if key in source and source[key] is not None:
                try:
                    return float(source[key])
                except (TypeError, ValueError):
                    continue
    return float("nan")


def _policy_action(policy):
    def fn(obs):
        action = policy.compute_single_action(np.asarray(obs, dtype=np.float32), explore=False)
        if isinstance(action, tuple):
            action = action[0]
        return np.asarray(action, dtype=np.float32).ravel()
    return fn


def _env_config(algorithm) -> dict:
    config = algorithm.config
    env_config = getattr(config, "env_config", None) or {}
    if not isinstance(env_config, dict):
        env_config = dict(env_config)
    return env_config


def _evaluation_port(algorithm) -> int | None:
    env_config = _env_config(algorithm)
    socket = env_config.get("socket_config") or {}
    port = socket.get("evaluation_port")
    if port is None:
        return None
    return int(port)


def _save_dir(algorithm) -> Path | None:
    # Ray's local trial directory lives under /tmp and is deleted at shutdown.
    # DINA_RUN_DIR is the timestamped experiment directory on disk.
    raw = os.environ.get("DINA_RUN_DIR", "").strip()
    if raw and Path(raw).is_dir():
        return Path(raw)
    logdir = getattr(algorithm, "logdir", None)
    if not logdir:
        return None
    trial = Path(logdir)
    if trial.name.startswith("trial"):
        return trial.parent.parent.parent
    return trial


def _stop_requested(algorithm) -> bool:
    candidates = []
    save_dir = _save_dir(algorithm)
    if save_dir is not None:
        candidates.append(save_dir / "STOP")
    logdir = getattr(algorithm, "logdir", None)
    if logdir:
        candidates.append(Path(logdir) / "STOP")
    return any(path.is_file() for path in candidates)


def _monitor_log_path(algorithm) -> Path:
    save_dir = _save_dir(algorithm)
    if save_dir is not None:
        return save_dir / "figures" / "monitor.log"
    return Path("figures") / "monitor.log"


def _metric(result: dict, path: str, default=float("nan")):
    if path in result:
        return _as_float(result[path], default)
    current = result
    for part in path.split("/"):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return _as_float(current, default)


def _as_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def install_clip_fraction_stat() -> None:
    """Record the PPO ratio-clip fraction. The loss itself is unchanged."""
    try:
        import torch
        from ray.rllib.algorithms.ppo.ppo_torch_policy import PPOTorchPolicy
        from ray.rllib.policy.sample_batch import SampleBatch
    except Exception:
        return
    if getattr(PPOTorchPolicy, "_dina_clip_wrapped", False):
        return
    original_loss = PPOTorchPolicy.loss
    original_stats = PPOTorchPolicy.stats_fn

    def loss(self, model, dist_class, train_batch):
        total = original_loss(self, model, dist_class, train_batch)
        try:
            logits, _state = model(train_batch)
            dist = dist_class(logits, model)
            ratio = torch.exp(
                dist.logp(train_batch[SampleBatch.ACTIONS])
                - train_batch[SampleBatch.ACTION_LOGP])
            clip = float(self.config["clip_param"])
            frac = torch.mean((torch.abs(ratio - 1.0) > clip).float())
            model.tower_stats["clip_frac"] = frac
        except Exception:
            pass
        return total

    def stats_fn(self, train_batch):
        stats = original_stats(self, train_batch)
        try:
            values = self.get_tower_stats("clip_frac")
            if values:
                stacked = torch.stack([
                    item if torch.is_tensor(item) else torch.as_tensor(item) for item in values
                ])
                number = float(torch.mean(stacked).detach().cpu())
                stats["clip_frac"] = number
        except Exception:
            pass
        return stats

    PPOTorchPolicy.loss = loss
    PPOTorchPolicy.stats_fn = stats_fn
    PPOTorchPolicy._dina_clip_wrapped = True


__all__ = [
    "DinaTrainCallback", "LOG_STD_INIT", "LOG_STD_MAX", "LOG_STD_MIN",
    "LOG_STD_RESET", "KL_COEFF_MIN",
    "apply_log_std_", "apply_mean_bias_", "apply_kl_coeff_floor_",
    "apply_learning_rate_", "apply_policy_hparams_", "policy_hparams_from_config",
    "warm_start_log_std", "decide_dina_stop",
    "segment_iteration", "absorb_rel_err", "commit_rel_err", "mean_init_target",
    "gated_state_payload", "restore_gated_state",
]
