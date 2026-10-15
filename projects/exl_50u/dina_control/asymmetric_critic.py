"""Asymmetric actor-critic for the old RLlib stack.

The policy trunk is the same 64×64 tanh ``free_log_std`` net as
``FullyConnectedNetwork``, but it reads only the first ``policy_dim``
observations. The value trunk is a separate 128×128 tanh net on the full
vector, including the critic-only block. Deployment and evaluation call the
policy trunk; changing the critic block must not change the action.
"""
from __future__ import annotations

import numpy as np

from .critic_obs import CLIP, POLICY_DIM, VF_HIDDENS, saturate_critic_tensor

CUSTOM_MODEL_NAME = "dina_asymmetric_critic"
_REGISTERED = False
# Local smoothness of the policy mean (CAPS spatial term): coeff * E|mu(s) - mu(s + eps)|^2,
# eps ~ N(0, sigma^2) on the policy observation only. coeff 0 turns it off.
SMOOTH_COEFF = 2.0
SMOOTH_SIGMA = 0.05


def smooth_config(coeff: float = SMOOTH_COEFF, sigma: float = SMOOTH_SIGMA) -> dict:
    return {"coeff": float(coeff), "sigma": float(sigma)}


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
            self._last_flat_in = None
            smooth = dict(custom.get("smooth") or {})
            self.smooth_coeff = float(smooth.get("coeff", 0.0))
            self.smooth_sigma = float(smooth.get("sigma", SMOOTH_SIGMA))
            self._smooth_penalty = None
            temporal = dict(custom.get("temporal") or {})
            # λ rises from 0 to this value over the first warmup iterations.
            self.temporal_lambda = float(temporal.get("lambda", 0.0))
            self.temporal_warmup = max(int(temporal.get("warmup_iters", 50)), 1)
            self.completed_iters = 0
            self._temporal_penalty = None

        def policy_mean(self, policy_obs):
            finite = torch.nan_to_num(policy_obs, nan=0.0, posinf=0.0, neginf=0.0)
            return self._logits(self._hidden_layers(finite))

        def forward(self, input_dict, state, seq_lens):
            obs = input_dict["obs_flat"].float()
            flat = obs.reshape(obs.shape[0], -1)
            self._last_flat_in = flat
            logits = self.policy_mean(flat[..., :self.policy_dim])
            if self.free_log_std:
                logits = self._append_free_log_std(logits)
            return logits, state

        def temporal_coeff_now(self) -> float:
            """Linear ramp: iteration 1 is 0, iteration `warmup` is λ, then λ."""
            done = int(getattr(self, "completed_iters", 0))
            step = done + 1
            warm = max(int(getattr(self, "temporal_warmup", 50)), 1)
            lam = float(getattr(self, "temporal_lambda", 0.0))
            if step <= 1:
                return 0.0
            return lam * min(step - 1, warm - 1) / float(max(warm - 1, 1))

        def custom_loss(self, policy_loss, loss_inputs):
            spatial = None
            temporal = None
            if self.smooth_coeff > 0.0:
                obs = loss_inputs["obs"].float()
                policy_obs = obs.reshape(obs.shape[0], -1)[:, :self.policy_dim]
                noisy = policy_obs + self.smooth_sigma * torch.randn_like(policy_obs)
                diff = self.policy_mean(policy_obs) - self.policy_mean(noisy)
                spatial = diff.pow(2).sum(dim=-1).mean()
                self._smooth_penalty = spatial.detach()
            tcoeff = self.temporal_coeff_now()
            prev = loss_inputs.get("prev_policy_obs") if tcoeff > 0.0 else None
            if prev is not None:
                obs = loss_inputs["obs"].float()
                current = obs.reshape(obs.shape[0], -1)[:, :self.policy_dim]
                previous = prev.float().reshape(prev.shape[0], -1)
                if previous.shape[0] != current.shape[0] or previous.shape[-1] < 1:
                    previous = None
                else:
                    previous = previous[:, :self.policy_dim]
                if previous is not None:
                    delta = self.policy_mean(current) - self.policy_mean(previous)
                    per = delta.pow(2).sum(dim=-1)
                    mask = loss_inputs.get("temporal_mask")
                    if mask is not None:
                        mask = mask.float().reshape(-1)
                        if mask.shape[0] != per.shape[0]:
                            mask = None
                    if mask is None:
                        temporal = per.mean()
                    else:
                        temporal = (per * mask).sum() / mask.sum().clamp(min=1.0)
                    if torch.isfinite(temporal):
                        self._temporal_penalty = temporal.detach()
                    else:
                        temporal = None
            if spatial is not None and not torch.isfinite(spatial):
                spatial = None
            if spatial is None and temporal is None:
                return policy_loss
            extra = 0.0
            if spatial is not None:
                extra = extra + self.smooth_coeff * spatial
            if temporal is not None:
                extra = extra + tcoeff * temporal
            if isinstance(policy_loss, (list, tuple)):
                return [loss + extra for loss in policy_loss]
            return policy_loss + extra

        def metrics(self):
            out = {}
            if self._smooth_penalty is not None:
                out["smooth_penalty"] = float(self._smooth_penalty)
            if self._temporal_penalty is not None:
                out["temporal_penalty"] = float(self._temporal_penalty)
            if float(getattr(self, "temporal_lambda", 0.0)) > 0.0:
                out["temporal_coeff"] = float(self.temporal_coeff_now())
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
            policy = torch.nan_to_num(
                flat[:, :self.policy_dim], nan=0.0, posinf=0.0, neginf=0.0)
            critic_in = torch.cat([policy, priv], dim=-1)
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
