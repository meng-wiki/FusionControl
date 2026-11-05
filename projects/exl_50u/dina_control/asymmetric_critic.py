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
_REGISTERED = False
# CAPS spatial term: coeff * E|mu(s) - mu(s + eps)|^2, eps ~ N(0, sigma^2) on the
# policy observation only. The temporal term is a deadband hinge,
# λ_T * E Σ_j max(0, |μ_j(o_{t+1}) - μ_j(o_t)| - δ)^2.
# A coefficient of 0 turns that term off. δ = 0.12 is two P_ΔV units.
SMOOTH_COEFF = 2.0
SMOOTH_SIGMA = 0.05
TEMPORAL_COEFF = 1.0
TEMPORAL_DEADBAND = 0.12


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

    class _Model(TorchModelV2, nn.Module):
        def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
            TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
            nn.Module.__init__(self)
            custom = dict(model_config.get("custom_model_config") or {})
            self.policy_dim = int(custom.get("policy_dim", POLICY_DIM))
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
            critic, prev_vf = _slim_stack(vf_hiddens, flat, activation)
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
            self._last_flat_in = None
            smooth = dict(custom.get("smooth") or {})
            self.smooth_coeff = float(smooth.get("coeff", 0.0))
            self.smooth_sigma = float(smooth.get("sigma", SMOOTH_SIGMA))
            self.temporal_coeff = float(smooth.get("temporal_coeff", 0.0))
            self.temporal_deadband = float(smooth.get("temporal_deadband", 0.0))
            self._smooth_penalty = None
            self._smooth_temporal_penalty = None
            self._smooth_temporal_raw = None
            self._smooth_temporal_active_frac = None

        def policy_mean(self, policy_obs):
            return self._logits(self._hidden_layers(policy_obs))

        def _policy_obs(self, obs):
            flat = obs.float().reshape(obs.shape[0], -1)
            return flat[:, :self.policy_dim]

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
            policy_obs = self._policy_obs(loss_inputs["obs"])
            noisy = policy_obs + self.smooth_sigma * torch.randn_like(policy_obs)
            diff = self.policy_mean(policy_obs) - self.policy_mean(noisy)
            penalty = diff.pow(2).sum(dim=-1).mean()
            self._smooth_penalty = penalty.detach()
            return penalty

        def _temporal_penalty(self, loss_inputs):
            """Deadband hinge on the mean-action step. Episode-ending pairs are left out.

            L_T / λ_T = E Σ_j max(0, |Δμ_j| − δ)^2. Steps inside δ are free.
            """
            nxt = self._batch_tensor(loss_inputs, "new_obs", "next_obs")
            if nxt is None:
                raise RuntimeError("时间平滑项需要样本批里的 new_obs")
            cur = self.policy_mean(self._policy_obs(loss_inputs["obs"]))
            nxt_mean = self.policy_mean(self._policy_obs(nxt))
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
            logits = self.policy_mean(flat[..., :self.policy_dim])
            if self.free_log_std:
                logits = self._append_free_log_std(logits)
                half = logits.shape[-1] // 2
                log_std = logits[..., half:].clamp(min=LOG_STD_FLOOR)
                logits = torch.cat([logits[..., :half], log_std], dim=-1)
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
            return out

        def value_function(self):
            if self._last_flat_in is None:
                raise RuntimeError("must call forward() first")
            flat = self._last_flat_in
            # Policy trunk already consumed ``:policy_dim``. A non-finite
            # privileged reading must not become a NaN value: GAE would turn
            # that into a NaN advantage, standardization would poison the
            # whole batch, and the next minibatch's policy mean would be NaN.
            priv = saturate_critic_tensor(flat[:, self.policy_dim:])
            critic_in = torch.cat([flat[:, :self.policy_dim], priv], dim=-1)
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
    _REGISTERED = True
