"""Asymmetric actor-critic for the old RLlib stack.

The policy trunk is the same 64×64 tanh ``free_log_std`` net as
``FullyConnectedNetwork``, but it reads only the first ``policy_dim``
observations. The value trunk is a separate 128×128 tanh net on the full
vector, including the critic-only block. Deployment and evaluation call the
policy trunk; changing the critic block must not change the action.
"""
from __future__ import annotations

import math

import numpy as np

from .critic_obs import CLIP, POLICY_DIM, VF_HIDDENS, saturate_critic_tensor

# ln(0.08). The free_log_std head is clamped to this floor on the way out.
LOG_STD_FLOOR = math.log(0.08)

CUSTOM_MODEL_NAME = "dina_asymmetric_critic"
PHASE_MODEL_NAME = "dina_phase_split"
PHASE_TIME_COL = 54
PHASE_THRESH = 0.199
_REGISTERED = False
# CAPS spatial term: coeff * E|mu(s) - mu(s + eps)|^2, eps ~ N(0, sigma^2) on the
# policy observation only. The temporal term is a deadband hinge,
# λ_T * E Σ_j max(0, |μ_j(o_{t+1}) - μ_j(o_t)| - δ)^2.
# A coefficient of 0 turns that term off. δ = 0.12 is two P_ΔV units.
SMOOTH_COEFF = 2.0
SMOOTH_SIGMA = 0.05
TEMPORAL_COEFF = 1.0
TEMPORAL_DEADBAND = 0.12
# v7 policy columns z_Ip, z_Rmin, z_Rmax. From SMOOTH_EXEMPT_FROM_STEP the
# spatial term still draws noise on the whole 28-column block, then multiplies
# these three columns by zero so the random stream matches the unexempt draw.
# z_κ is not in that block. It is the last column of the full observation and
# is never perturbed. Its bypass weight is also left out of the spatial term.
SMOOTH_EXEMPT_COLS = (25, 26, 27)


def column_diff_sq(policy_mean, policy_obs, cols, sigma: float = SMOOTH_SIGMA):
    """Mean over columns of E||μ(s) − μ(s + σ e_j)||².

    One fixed column at a time. This does not draw random numbers and does
    not build a gradient.
    """
    import torch

    cols = tuple(int(col) for col in cols)
    with torch.no_grad():
        base = policy_mean(policy_obs)
        pieces = []
        for col in cols:
            shifted = policy_obs.detach().clone()
            shifted[:, col] = shifted[:, col] + float(sigma)
            delta = base - policy_mean(shifted)
            pieces.append(delta.pow(2).sum(dim=-1))
        return torch.stack(pieces, dim=0).mean()


def integral_caps_share(policy_mean, policy_obs, sigma: float = SMOOTH_SIGMA) -> float:
    """Fraction of the single-column differences that sits on columns 25–27."""
    import torch

    width = int(policy_obs.shape[-1])
    with torch.no_grad():
        base = policy_mean(policy_obs)
        parts = []
        for col in range(width):
            shifted = policy_obs.detach().clone()
            shifted[:, col] = shifted[:, col] + float(sigma)
            delta = base - policy_mean(shifted)
            parts.append(delta.pow(2).sum(dim=-1).mean())
        total = torch.stack(parts).sum()
        if float(total) == 0.0:
            return 0.0
        picked = torch.stack([parts[int(col)] for col in SMOOTH_EXEMPT_COLS]).sum()
        return float(picked / total)


def smooth_config(coeff: float = SMOOTH_COEFF, sigma: float = SMOOTH_SIGMA,
                  temporal_coeff: float = TEMPORAL_COEFF,
                  temporal_deadband: float = TEMPORAL_DEADBAND) -> dict:
    return {
        "coeff": float(coeff),
        "sigma": float(sigma),
        "temporal_coeff": float(temporal_coeff),
        "temporal_deadband": float(temporal_deadband),
    }


def _slim_stack(sizes, in_size, activation):
    from ray.rllib.models.torch.misc import SlimFC, normc_initializer

    layers = []
    prev = int(in_size)
    for size in sizes:
        layers.append(SlimFC(
            in_size=prev, out_size=int(size),
            initializer=normc_initializer(1.0), activation_fn=activation,
        ))
        prev = int(size)
    return layers, prev


def first_linear(slim_fc):
    """The nn.Linear inside an RLlib SlimFC."""
    for module in slim_fc.modules():
        if module.__class__.__name__ == "Linear":
            return module
    raise RuntimeError("SlimFC without a Linear layer")


class AsymmetricCriticModel:
    """Placeholder replaced by ``build_model_class`` once torch and RLlib import."""


def build_model_class():
    from ray.rllib.models.torch.misc import AppendBiasLayer, SlimFC, normc_initializer
    from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
    from ray.rllib.utils.framework import try_import_torch

    torch, nn = try_import_torch()

    class _DropExemptWeightGrad(torch.autograd.Function):
        """F.linear forward. Backward of weights on columns 25–27 is zero.

        The forward is ``F.linear``, so the penalty value matches a normal
        policy mean. Only the spatial term uses this path, and only after the
        exempt switch is on.
        """

        @staticmethod
        def forward(ctx, inputs, weight, bias):
            ctx.save_for_backward(inputs, weight, bias)
            return torch.nn.functional.linear(inputs, weight, bias)

        @staticmethod
        def backward(ctx, grad_out):
            inputs, weight, _bias = ctx.saved_tensors
            grad_input = grad_out.matmul(weight)
            grad_weight = grad_out.transpose(0, 1).matmul(inputs)
            grad_weight = grad_weight.clone()
            for col in SMOOTH_EXEMPT_COLS:
                grad_weight[:, int(col)] = 0
            grad_bias = grad_out.sum(dim=0)
            return grad_input, grad_weight, grad_bias

    class _Model(TorchModelV2, nn.Module):
        def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
            TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
            nn.Module.__init__(self)
            custom = dict(model_config.get("custom_model_config") or {})
            self.policy_dim = int(custom.get("policy_dim", POLICY_DIM))
            self.kappa_bypass = bool(custom.get("kappa_bypass", False))
            raw_phase = custom.get("phase_split_ms", None)
            self.phase_split = raw_phase not in (None, "", 0, False)
            self.phase_split_ms = int(raw_phase) if self.phase_split else 0
            self.phase_time_col = int(custom.get("phase_time_col", PHASE_TIME_COL))
            self.phase_thresh = float(custom.get("phase_thresh", PHASE_THRESH))
            vf_hiddens = list(custom.get("vf_hiddens") or VF_HIDDENS)
            hiddens = list(model_config.get("fcnet_hiddens") or [64, 64])
            activation = model_config.get("fcnet_activation") or "tanh"
            self.free_log_std = bool(model_config.get("free_log_std"))
            mean_outputs = int(num_outputs)
            if self.free_log_std:
                if mean_outputs % 2 != 0:
                    raise ValueError(f"num_outputs must be even with free_log_std, got {mean_outputs}")
                mean_outputs = mean_outputs // 2
            hidden, prev = _slim_stack(hiddens, self.policy_dim, activation)
            self._hidden_layers = nn.Sequential(*hidden)
            self._logits = SlimFC(
                in_size=prev, out_size=mean_outputs,
                initializer=normc_initializer(0.01), activation_fn=None,
            )
            if self.free_log_std:
                self._append_free_log_std = AppendBiasLayer(mean_outputs)
            flat = int(np.prod(obs_space.shape))
            if self.kappa_bypass:
                # z_κ is the trailing column. The critic keeps the r19 width.
                flat -= 1
            if flat < self.policy_dim:
                raise RuntimeError(
                    f"critic 输入宽度 {flat} 小于 policy_dim {int(self.policy_dim)}")
            critic_width = flat + (1 if self.phase_split else 0)
            critic, prev_vf = _slim_stack(vf_hiddens, critic_width, activation)
            critic.append(SlimFC(
                in_size=prev_vf, out_size=1,
                initializer=normc_initializer(0.01), activation_fn=None,
            ))
            self._critic = nn.Sequential(*critic)
            # Physics draws and the curriculum level stay at 0 for all of L0, so
            # their input weights get no gradient there; a random init would
            # shift every value estimate the moment a promotion makes them
            # nonzero. Starting all privileged columns at 0 avoids that.
            with torch.no_grad():
                first_linear(self._critic[0]).weight[:, self.policy_dim:].zero_()
                # Integral columns stay at 0 on the policy trunk so the initial
                # action matches a policy that does not see them. The critic
                # keeps a normal init on those same columns.
                zero_cols = [int(col) for col in list(custom.get("zero_policy_input_cols") or [])]
                if zero_cols:
                    weight = first_linear(self._hidden_layers[0]).weight
                    for col in zero_cols:
                        if 0 <= col < weight.shape[1]:
                            weight[:, col].zero_()
            if self.kappa_bypass:
                # After the random init, so the trunk's fan-in and draws stay
                # the r19 ones. Zeros do not consume the RNG.
                out_features = int(first_linear(self._hidden_layers[0]).weight.shape[0])
                self._kappa_w = nn.Parameter(torch.zeros(out_features))
                self.register_buffer("_kappa_live", torch.zeros((), dtype=torch.float32))
            else:
                self._kappa_w = None
            self._hidden_flat = None
            self._logits_flat = None
            self._append_free_log_std_flat = None
            self._kappa_w_flat = None
            self._active_phase_mask = None
            self._last_phase_mask = None
            self._flat_step_share = None
            if self.phase_split:
                hidden_flat, _prev_flat = _slim_stack(hiddens, self.policy_dim, activation)
                self._hidden_flat = nn.Sequential(*hidden_flat)
                self._logits_flat = SlimFC(
                    in_size=_prev_flat, out_size=mean_outputs,
                    initializer=normc_initializer(0.01), activation_fn=None,
                )
                if self.free_log_std:
                    self._append_free_log_std_flat = AppendBiasLayer(mean_outputs)
                if self.kappa_bypass:
                    flat_width = int(first_linear(self._hidden_flat[0]).weight.shape[0])
                    self._kappa_w_flat = nn.Parameter(torch.zeros(flat_width))
                self._copy_ramp_into_flat()
            self._last_flat_in = None
            smooth = dict(custom.get("smooth") or {})
            self.smooth_coeff = float(smooth.get("coeff", 0.0))
            self.smooth_sigma = float(smooth.get("sigma", SMOOTH_SIGMA))
            self.temporal_coeff = float(smooth.get("temporal_coeff", 0.0))
            self.temporal_deadband = float(smooth.get("temporal_deadband", 0.0))
            self._smooth_exempt_active = False
            self._smooth_penalty = None
            self._smooth_temporal_penalty = None
            self._smooth_temporal_raw = None
            self._smooth_temporal_active_frac = None
            self._caps_z_sq = None
            self._caps_err_sq = None

        @property
        def smooth_exempt_active(self) -> bool:
            return bool(self._smooth_exempt_active)

        @smooth_exempt_active.setter
        def smooth_exempt_active(self, value) -> None:
            flag = bool(value)
            if flag and int(self.policy_dim) < 28:
                raise RuntimeError(
                    f"smooth_exempt_active 需要 policy_dim>=28，当前 {int(self.policy_dim)}")
            self._smooth_exempt_active = flag

        @property
        def kappa_bypass_active(self) -> bool:
            if not self.kappa_bypass:
                return False
            return float(self._kappa_live) >= 0.5

        @kappa_bypass_active.setter
        def kappa_bypass_active(self, value) -> None:
            if not self.kappa_bypass:
                return
            self._kappa_live.fill_(1.0 if value else 0.0)

        def policy_mean(self, policy_obs, kappa=None, phase_mask=None):
            return self._mean_of(policy_obs, kappa, penalty=False, phase_mask=phase_mask)

        def _apply_mean(self, policy_obs, kappa, phase_mask=None):
            """One argument when z_κ is absent, so a stand-in mean still fits."""
            if kappa is None:
                return self.policy_mean(policy_obs, phase_mask=phase_mask)
            return self.policy_mean(policy_obs, kappa, phase_mask=phase_mask)

        def _phase_mask(self, flat):
            if int(flat.shape[-1]) <= int(self.phase_time_col):
                raise RuntimeError(
                    f"观测宽度 {int(flat.shape[-1])} 没有 time_norm 列 {int(self.phase_time_col)}")
            return flat[:, int(self.phase_time_col)] >= float(self.phase_thresh)

        def _copy_ramp_into_flat(self) -> None:
            self._hidden_flat.load_state_dict(self._hidden_layers.state_dict())
            self._logits_flat.load_state_dict(self._logits.state_dict())
            if self.free_log_std:
                self._append_free_log_std_flat.load_state_dict(
                    self._append_free_log_std.state_dict())
            if self._kappa_w_flat is not None and self._kappa_w is not None:
                with torch.no_grad():
                    self._kappa_w_flat.copy_(self._kappa_w)

        def _trunk(self, branch: str):
            if branch == "flat":
                return self._hidden_flat, self._logits_flat, self._kappa_w_flat
            return self._hidden_layers, self._logits, self._kappa_w

        def _mean_of(self, policy_obs, kappa, *, penalty: bool, phase_mask):
            if not self.phase_split:
                return self._logits(self._features(policy_obs, kappa, penalty=penalty))
            mask = self._active_phase_mask if phase_mask is None else phase_mask
            if mask is None:
                raise RuntimeError("phase_split 需要 time_norm 门控")
            ramp = self._logits(self._features(
                policy_obs, kappa, penalty=penalty, branch="ramp"))
            flat = self._logits_flat(self._features(
                policy_obs, kappa, penalty=penalty, branch="flat"))
            return torch.where(mask.reshape(-1, 1), flat, ramp)

        def _features(self, policy_obs, kappa, *, penalty: bool, branch: str = "ramp"):
            """Hidden trunk.

            Before the bypass opens, this is the r19 SlimFC stack. ``_kappa_w``
            is not in the graph, so it gets no gradient. From the open step the
            first linear adds ``_kappa_w * z_κ``. The spatial term detaches that
            weight, the same way columns 25–27 drop their spatial gradient.
            ``branch`` selects the ramp or flat trunk. The default is the ramp
            trunk, which is the only trunk when phase split is off.
            """
            hidden, _logits, kappa_w = self._trunk(branch)
            live = bool(self.kappa_bypass_active and kappa is not None and kappa_w is not None)
            if not live and not (penalty and self.smooth_exempt_active):
                return hidden(policy_obs)
            slim = hidden[0]
            modules = list(slim._model.children())
            linear = modules[0]
            if penalty and self.smooth_exempt_active:
                pre = _DropExemptWeightGrad.apply(policy_obs, linear.weight, linear.bias)
            else:
                pre = torch.nn.functional.linear(policy_obs, linear.weight, linear.bias)
            if live:
                weight = kappa_w.detach() if penalty else kappa_w
                pre = pre + kappa.reshape(-1, 1) * weight.reshape(1, -1)
            out = pre
            for module in modules[1:]:
                out = module(out)
            for layer in list(hidden.children())[1:]:
                out = layer(out)
            return out

        def _policy_mean_for_penalty(self, policy_obs, kappa=None):
            """Policy mean for the spatial term.

            With the exempt switch on, the first linear still uses F.linear, but
            its backward ignores columns 25–27. z_κ is not perturbed, and the
            bypass weight is detached so the spatial term does not train it.
            The value matches ``policy_mean``.
            """
            if not self.smooth_exempt_active and not (
                    self.kappa_bypass_active and kappa is not None):
                return self._apply_mean(policy_obs, kappa)
            if not self.phase_split:
                return self._logits(self._features(policy_obs, kappa, penalty=True))
            return self._mean_of(policy_obs, kappa, penalty=True, phase_mask=None)

        def _split_policy(self, obs):
            flat = obs.float().reshape(obs.shape[0], -1)
            policy = flat[:, :self.policy_dim]
            kappa = None
            if self.kappa_bypass and flat.shape[-1] > self.policy_dim:
                kappa = flat[:, -1:]
            return policy, kappa

        def _policy_obs(self, obs):
            policy, _kappa = self._split_policy(obs)
            return policy

        def _flag(self, value, n):
            if value is None:
                return None
            flag = value.reshape(-1).bool()
            if flag.numel() == 1 and n > 1:
                flag = flag.expand(n)
            return flag

        def _batch_tensor(self, loss_inputs, *keys):
            for key in keys:
                if key in loss_inputs and loss_inputs[key] is not None:
                    return loss_inputs[key]
            return None

        def _spatial_penalty(self, loss_inputs):
            full = loss_inputs["obs"].float().reshape(loss_inputs["obs"].shape[0], -1)
            previous_mask = self._active_phase_mask
            if self.phase_split:
                self._active_phase_mask = self._phase_mask(full)
                self._flat_step_share = self._active_phase_mask.float().mean().detach()
            policy_obs, kappa = self._split_policy(loss_inputs["obs"])
            # Draw the 28-column block only. z_κ is not in this tensor, so it
            # is not perturbed and the random stream matches r19.
            eps = self.smooth_sigma * torch.randn_like(policy_obs)
            if self.smooth_exempt_active:
                if int(self.policy_dim) < 28 or int(policy_obs.shape[-1]) < 28:
                    raise RuntimeError(
                        f"smooth_exempt_active 需要 policy_dim>=28，当前 {int(self.policy_dim)}")
                eps[:, 25:28] *= 0
            noisy = policy_obs + eps
            clean = self._policy_mean_for_penalty(policy_obs, kappa)
            dirty = self._policy_mean_for_penalty(noisy, kappa)
            diff = clean - dirty
            penalty = diff.pow(2).sum(dim=-1).mean()
            self._smooth_penalty = penalty.detach()
            self._record_caps_columns(policy_obs, kappa)
            if self.phase_split:
                self._active_phase_mask = previous_mask
            return penalty

        def _record_caps_columns(self, policy_obs, kappa=None):
            """σ=0.05 single-column differences. Does not draw random numbers."""
            width = int(policy_obs.shape[-1])
            if width < 28:
                self._caps_z_sq = None
                self._caps_err_sq = None
                return

            def mean_fn(obs, _kappa=kappa):
                return self._apply_mean(obs, _kappa)

            self._caps_z_sq = column_diff_sq(
                mean_fn, policy_obs, SMOOTH_EXEMPT_COLS, SMOOTH_SIGMA)
            self._caps_err_sq = column_diff_sq(
                mean_fn, policy_obs, (0, 1, 2, 3), SMOOTH_SIGMA)

        def _temporal_penalty(self, loss_inputs):
            """Deadband hinge on the mean-action step. Episode-ending pairs are left out.

            L_T / λ_T = E Σ_j max(0, |Δμ_j| − δ)^2. Steps inside δ are free.
            """
            nxt = self._batch_tensor(loss_inputs, "new_obs", "next_obs")
            if nxt is None:
                raise RuntimeError("时间平滑项需要样本批里的 new_obs")
            cur_obs, cur_kappa = self._split_policy(loss_inputs["obs"])
            nxt_obs, nxt_kappa = self._split_policy(nxt)
            cur_mask = nxt_mask = None
            if self.phase_split:
                cur_full = loss_inputs["obs"].float().reshape(loss_inputs["obs"].shape[0], -1)
                nxt_full = nxt.float().reshape(nxt.shape[0], -1)
                cur_mask = self._phase_mask(cur_full)
                nxt_mask = self._phase_mask(nxt_full)
            cur = self._apply_mean(cur_obs, cur_kappa, cur_mask)
            nxt_mean = self._apply_mean(nxt_obs, nxt_kappa, nxt_mask)
            delta = (nxt_mean - cur).abs()
            per = (delta - self.temporal_deadband).clamp(min=0).pow(2).sum(dim=-1)
            raw = (nxt_mean - cur).pow(2).sum(dim=-1)
            active = (delta > self.temporal_deadband).any(dim=-1).float()
            n = int(per.shape[0])
            terminated = self._flag(self._batch_tensor(loss_inputs, "terminateds"), n)
            truncated = self._flag(self._batch_tensor(loss_inputs, "truncateds"), n)
            if terminated is None and truncated is None:
                done = self._flag(self._batch_tensor(loss_inputs, "dones"), n)
                mask = ~done if done is not None else torch.ones(
                    n, dtype=torch.bool, device=per.device)
            else:
                mask = torch.ones(n, dtype=torch.bool, device=per.device)
                if terminated is not None:
                    mask = mask & ~terminated
                if truncated is not None:
                    mask = mask & ~truncated
            if bool(mask.any()):
                penalty = per[mask].mean()
                raw_mean = raw[mask].mean()
                active_frac = active[mask].mean()
            else:
                penalty = per.sum() * 0.0
                raw_mean = penalty
                active_frac = penalty
            self._smooth_temporal_penalty = penalty.detach()
            self._smooth_temporal_raw = raw_mean.detach()
            self._smooth_temporal_active_frac = active_frac.detach()
            return penalty

        def forward(self, input_dict, state, seq_lens):
            obs = input_dict["obs_flat"].float()
            flat = obs.reshape(obs.shape[0], -1)
            self._last_flat_in = flat
            policy, kappa = self._split_policy(flat)
            mask = self._phase_mask(flat) if self.phase_split else None
            self._last_phase_mask = mask
            if mask is not None:
                self._flat_step_share = mask.float().mean().detach()
            logits = self._apply_mean(policy, kappa, mask)
            if self.free_log_std:
                if not self.phase_split:
                    logits = self._append_free_log_std(logits)
                    half = logits.shape[-1] // 2
                    log_std = logits[..., half:].clamp(min=LOG_STD_FLOOR)
                    logits = torch.cat([logits[..., :half], log_std], dim=-1)
                else:
                    chosen = torch.where(
                        mask.reshape(-1, 1),
                        self._append_free_log_std_flat.log_std.reshape(1, -1),
                        self._append_free_log_std.log_std.reshape(1, -1),
                    )
                    chosen = chosen.expand(logits.shape[0], -1).clamp(min=LOG_STD_FLOOR)
                    logits = torch.cat([logits, chosen], dim=-1)
            return logits, state

        def custom_loss(self, policy_loss, loss_inputs):
            spatial = self._spatial_penalty(loss_inputs) if self.smooth_coeff > 0.0 else None
            temporal = self._temporal_penalty(loss_inputs) if self.temporal_coeff > 0.0 else None
            if spatial is None and temporal is None:
                return policy_loss

            def _add(loss):
                total = loss
                if spatial is not None:
                    total = total + self.smooth_coeff * spatial
                if temporal is not None:
                    total = total + self.temporal_coeff * temporal
                return total

            if isinstance(policy_loss, (list, tuple)):
                return [_add(loss) for loss in policy_loss]
            return _add(policy_loss)

        def metrics(self):
            out = {}
            if self._smooth_penalty is not None:
                out["smooth_penalty"] = float(self._smooth_penalty)
            if self._smooth_temporal_penalty is not None:
                out["smooth_temporal_penalty"] = float(self._smooth_temporal_penalty)
                out["smooth_temporal_raw"] = float(self._smooth_temporal_raw)
                out["smooth_temporal_active_frac"] = float(self._smooth_temporal_active_frac)
            if self._caps_z_sq is not None:
                out["caps_z_sq"] = float(self._caps_z_sq)
                out["caps_err_sq"] = float(self._caps_err_sq)
            if out:
                out["smooth_exempt_active"] = 1.0 if self.smooth_exempt_active else 0.0
            if self.phase_split and self.free_log_std:
                if self._flat_step_share is not None:
                    out["flat_step_share"] = float(self._flat_step_share)
                out["log_std_ramp"] = float(self._append_free_log_std.log_std.detach().mean())
                out["log_std_flat"] = float(self._append_free_log_std_flat.log_std.detach().mean())
                out["entropy_ramp"] = self._gaussian_entropy(self._append_free_log_std.log_std)
                out["entropy_flat"] = self._gaussian_entropy(self._append_free_log_std_flat.log_std)
            return out

        def _gaussian_entropy(self, log_std) -> float:
            """Sum of diagonal-Gaussian entropies. log_std does not depend on the state."""
            term = 0.5 * (1.0 + math.log(2.0 * math.pi)) + log_std.detach()
            return float(term.sum())

        def value_function(self):
            if self._last_flat_in is None:
                raise RuntimeError("must call forward() first")
            flat = self._last_flat_in
            if self.kappa_bypass:
                flat = flat[:, :-1]
            # Policy trunk already consumed ``:policy_dim``. A non-finite
            # privileged reading must not become a NaN value: GAE would turn
            # that into a NaN advantage, standardization would poison the
            # whole batch, and the next minibatch's policy mean would be NaN.
            # The trailing z_κ was dropped above. The critic does not read it.
            priv = saturate_critic_tensor(flat[:, self.policy_dim:])
            critic_in = torch.cat([flat[:, :self.policy_dim], priv], dim=-1)
            if self.phase_split:
                if self._last_phase_mask is None:
                    raise RuntimeError("phase_split 的价值函数需要先走 forward")
                bit = self._last_phase_mask.to(dtype=critic_in.dtype).reshape(-1, 1)
                critic_in = torch.cat([critic_in, bit], dim=-1)
            return self._critic(critic_in).squeeze(1)

    _Model.__name__ = "AsymmetricCriticModel"
    _Model.__qualname__ = "AsymmetricCriticModel"
    return _Model


def ensure_registered() -> None:
    """Register the custom model on this process. Workers import the env first."""
    global _REGISTERED, AsymmetricCriticModel
    if _REGISTERED:
        return
    AsymmetricCriticModel = build_model_class()
    from ray.rllib.models import ModelCatalog
    ModelCatalog.register_custom_model(CUSTOM_MODEL_NAME, AsymmetricCriticModel)
    ModelCatalog.register_custom_model(PHASE_MODEL_NAME, AsymmetricCriticModel)
    _REGISTERED = True
