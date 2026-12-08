# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: liutianyuan@enn.cn
#
"""Cross-Entropy Method (CEM) controller for FusionControl framework.

CEM 控制器（交叉熵方法）- FusionControl 框架中的采样优化控制器

This controller optimizes a finite-horizon control sequence by iteratively fitting
the distribution of candidate action sequences:
sample → evaluate cost → select elites → update mean/std → repeat.

该控制器通过"采样-评估-选精英-更新分布"的方式，对未来 N 步控制序列进行优化，
并采用 receding horizon 策略：每一步只执行优化序列的第一个控制量 :math:`u_0`。

Cost forms:
    - State tracking (no C provided): :math:`e_k = x_k - r_k`
    - Output tracking (C/D provided): :math:`e_k^y = y_k - y_{ref,k}`,
      where :math:`y_k = C x_k + D u_k`

Key config fields (inherited from BaseMPC):
    - observation_dim (int): state dimension n
    - action_dim (int): action dimension m
    - action_low / action_high: action bounds
    - horizon (int): planning horizon N
    - Q, R, Qf: cost weights
    - A, B: optional linear dynamics for rollout when predictor is absent
    - C, D: optional output matrices for output tracking

CEM-specific config fields:
    - pop_size (int): number of sampled sequences per iteration (default 512)
    - elite_frac (float): elite fraction in (0,1] (default 0.1)
    - cem_iters (int): CEM iterations per control step (default 3)
    - alpha (float): soft update coefficient for mean/std (default 0.85)
    - init_std (float or (m,)): initial standard deviation for action sampling (default 0.5)

Constraint support (inherited from BaseMPC):
    - u_max, u_min: input bounds (hard constraint via constrained sampling)
    - du_max: input rate bounds (hard constraint via constrained sampling)
    - x_max, x_min: state bounds (soft constraint via penalty function)
    - y_max, y_min: output bounds (soft constraint via penalty function)
    - constraint_penalty: penalty coefficient for soft constraints (default 1e4)

Example:
    Create a controller and compute an action:

    .. code-block:: python

        ctrl = CEMController(
            name="cem",
            config={
                "observation_dim": n,
                "action_dim": m,
                "action_low": action_low,
                "action_high": action_high,
                "horizon": 20,
                "pop_size": 512,
                "elite_frac": 0.1,
                "alpha": 0.85,
                "cem_iters": 3,
                "init_std": 0.5,
                "Q": Q,
                "R": R,
                "Qf": Qf,
            },
            predictor=predictor,  # optional
        )
        u = ctrl.policy(x, target=ref_or_traj)  # target: (d,) or (N, d)

"""

from typing import Dict, Any, Optional
import numpy as np

from .base_mpc import BaseMPC
from ...predictor import PredictorBase


class CEMController(BaseMPC):
    """Cross-Entropy Method (CEM) controller.

    交叉熵方法（CEM）控制器

    This controller samples action sequences from a Gaussian distribution and
    refits the distribution using elite samples to minimize a trajectory cost.

    本控制器以高斯分布采样控制序列，通过精英样本重拟合分布，从而最小化轨迹代价。

    Inherits from BaseMPC:
        - Horizon and cost matrix management (N, Q, R, Qf)
        - Output tracking support (C, D matrices)
        - Linear dynamics support (A, B matrices)
        - Target trajectory normalization
        - Cost computation utilities

    CEM-specific features:
        - Iterative distribution refinement
        - Elite selection
        - Soft distribution updates
        - Warm-start via shifted mean/std

    Attributes:
        pop_size (int): Number of candidate sequences per iteration.
        elite_frac (float): Fraction of samples to select as elites.
        num_elites (int): Number of elite samples (computed from pop_size * elite_frac).
        alpha (float): Soft update coefficient for mean/std.
        cem_iters (int): Number of CEM iterations per control step.
        init_std (np.ndarray): Initial standard deviation for sampling.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize the CEM controller.

        初始化 CEM 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. See class/module docstring for details.
            predictor: Optional predictor instance for model-based rollout.

        Raises:
            ValueError: If matrix dimensions are inconsistent with configuration.
        """
        # Initialize base MPC (handles horizon, cost matrices, dynamics, output tracking)
        super().__init__(name, config, predictor)

        # CEM-specific parameters
        self.pop_size: int = int(self.config.get('pop_size', 512))
        self.elite_frac: float = float(self.config.get('elite_frac', 0.1))
        self.num_elites: int = max(1, int(round(self.pop_size * self.elite_frac)))
        self.alpha: float = float(self.config.get('alpha', 0.85))
        self.cem_iters: int = int(self.config.get('cem_iters', 3))

        # Initialize sampling distribution (mean and std)
        self._init_sampling_distribution()

        self.logger.debug(
            f"CEMController '{name}' initialized: "
            f"pop_size={self.pop_size}, elite_frac={self.elite_frac}, "
            f"cem_iters={self.cem_iters}, alpha={self.alpha}"
        )

    def _init_sampling_distribution(self) -> None:
        """Initialize the sampling distribution (mean and std).

        初始化采样分布（均值和标准差）。
        """
        m = self.action_dim
        init_std = self.config.get('init_std', 0.5)

        if np.isscalar(init_std):
            self.init_std = float(init_std) * np.ones((m,), dtype=self.dtype)
        else:
            self.init_std = np.array(init_std, dtype=self.dtype).reshape(m)

        # Control sequence mean: (N, m), initialized to zero
        self._mean = np.zeros((self.N, m), dtype=self.dtype)
        # Control sequence std: (N, m), initialized to init_std for each step
        self._std = np.tile(self.init_std.reshape(1, m), (self.N, 1))

    # ==================== Public Interface ====================

    def reset(self) -> None:
        """Reset the internal CEM sampling distribution.

        重置 CEM 采样分布（均值清零、标准差恢复到初始值、上一步控制量清零）。
        """
        self._mean.fill(0.0)
        self._std = np.tile(self.init_std.reshape(1, self.action_dim), (self.N, 1))
        self._u_prev = np.zeros(self.action_dim, dtype=self.dtype)
        self.logger.debug(f"CEMController '{self.name}' reset.")

    def policy(self, observation: np.ndarray, target: np.ndarray,
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute action using CEM optimization (receding horizon).

        使用 CEM 优化计算动作（滚动时域，每步只输出第一个控制量）。

        Args:
            observation: Current state observation, shape (n,) or compatible.
            target: Reference target. Shape can be:
                - Single point: (d,) where d=n (state) or d=p (output tracking)
                - N-step trajectory: (N, d)
                - (N+1)-step trajectory: (N+1, d)
            info: Optional extra information (unused).

        Returns:
            The clipped action to apply at current step, shape (m,).

        Raises:
            ValueError: If `target` shape is incompatible.
            RuntimeError: If no dynamics are available for rollout.
        """
        x0 = np.asarray(observation, dtype=self.dtype).reshape(self.observation_dim)
        ref_traj = self._normalize_target_trajectory(target)
        u0 = self._solve(x0, ref_traj)
        u0 = np.clip(u0, self.action_space.low, self.action_space.high)
        return u0

    # ==================== CEM Core Implementation ====================

    def _solve(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Run CEM optimization and return the first control action.

        执行 CEM 优化并返回第一步控制量。

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            u0: First action of the optimized sequence, shape (m,).
        """
        mean = self._mean.copy()
        std = self._std.copy()

        for _ in range(self.cem_iters):
            # Sample candidate sequences
            candidates = self._sample_sequences(mean, std)

            # Evaluate costs (vectorized if possible)
            costs = self._rollout_cost_batch(x0, candidates, ref_traj)

            # Select elites
            elite_idx = np.argsort(costs)[:self.num_elites]
            elites = candidates[elite_idx]

            # Compute new mean and std from elites
            new_mean = elites.mean(axis=0)
            new_std = elites.std(axis=0) + 1e-6  # Prevent zero std

            # Soft update for stability
            mean = self.alpha * mean + (1.0 - self.alpha) * new_mean
            std = self.alpha * std + (1.0 - self.alpha) * new_std

        # Warm-start: shift distribution for next step
        self._mean = np.vstack([mean[1:], mean[-1:]])
        self._std = np.vstack([std[1:], std[-1:]])

        # Update previous control for rate constraint
        u0 = mean[0].copy()
        self._u_prev = u0.copy()

        return u0

    def _sample_sequences(self, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        """Sample action sequences from Gaussian distribution with constraint-aware sampling.

        从高斯分布采样控制序列（支持约束采样）。

        When constraints are configured, samples are clipped to satisfy:
            - Input bounds: u_min <= u <= u_max
            - Rate bounds: |u_k - u_{k-1}| <= du_max
            - Action space bounds

        Args:
            mean: Distribution mean, shape (N, m).
            std: Distribution std, shape (N, m).

        Returns:
            samples: Clipped candidate sequences, shape (pop_size, N, m).
        """
        samples = np.random.normal(
            loc=mean,
            scale=std,
            size=(self.pop_size, self.N, self.action_dim)
        ).astype(self.dtype)

        # Apply constraint-aware clipping
        if self.has_input_constraints or self.has_rate_constraints:
            # Use constrained sampling: clip each sample sequence
            for i in range(self.pop_size):
                samples[i] = self._clip_control_sequence(samples[i], self._u_prev)
        else:
            # Simple clip to action bounds
            samples = np.clip(samples, self.action_space.low, self.action_space.high)

        return samples

    def _rollout_cost_batch(self, x0: np.ndarray, Ubatch: np.ndarray,
                            ref_traj: np.ndarray) -> np.ndarray:
        """Evaluate costs for a batch of control sequences.

        批量评估控制序列的代价。

        Uses vectorized computation when linear dynamics (A, B) are available.
        Falls back to sequential evaluation when using predictor.

        Args:
            x0: Initial state, shape (n,).
            Ubatch: Batch of action sequences, shape (pop_size, N, m).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            costs: Total costs for each sequence, shape (pop_size,).
        """
        if not self.has_linear_dynamics:
            # Fallback to sequential evaluation (slower)
            return self._rollout_cost_batch_sequential(x0, Ubatch, ref_traj)

        # Vectorized evaluation using linear dynamics
        return self._rollout_cost_batch_vectorized(x0, Ubatch, ref_traj)

    def _rollout_cost_batch_sequential(self, x0: np.ndarray, Ubatch: np.ndarray,
                                       ref_traj: np.ndarray) -> np.ndarray:
        """Sequential cost evaluation with constraint penalties (fallback for predictor-based dynamics).

        顺序代价评估（用于基于 predictor 的动力学，包含约束惩罚）。

        Args:
            x0: Initial state, shape (n,).
            Ubatch: Batch of action sequences, shape (pop_size, N, m).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            costs: Total costs for each sequence, shape (pop_size,).
        """
        pop_size = Ubatch.shape[0]
        costs = np.zeros((pop_size,), dtype=self.dtype)

        for i in range(pop_size):
            # Compute tracking cost
            costs[i] = self._rollout_cost_for_sequence(x0, Ubatch[i], ref_traj)

            # Add constraint violation penalty
            if self.has_constraints:
                x_traj = self._rollout_trajectory(x0, Ubatch[i])
                costs[i] += self._compute_constraint_violation_cost(
                    x_traj, Ubatch[i], self._u_prev
                )

        return costs

    def _rollout_cost_batch_vectorized(self, x0: np.ndarray, Ubatch: np.ndarray,
                                       ref_traj: np.ndarray) -> np.ndarray:
        """Vectorized cost evaluation using linear dynamics (A, B) with constraint penalties.

        使用线性动力学（A、B）进行向量化代价评估（包含约束惩罚）。

        Args:
            x0: Initial state, shape (n,).
            Ubatch: Batch of action sequences, shape (pop_size, N, m).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            costs: Total costs for each sequence, shape (pop_size,).
        """
        pop = Ubatch.shape[0]
        n, m = self.observation_dim, self.action_dim

        # Initialize state batch: (pop, n)
        x = np.tile(x0.reshape(1, n), (pop, 1)).astype(self.dtype)
        costs = np.zeros((pop,), dtype=self.dtype)

        # Store state trajectories for constraint evaluation (if needed)
        need_state_traj = self.has_state_constraints or self.has_output_constraints
        if need_state_traj:
            x_trajs = np.zeros((pop, self.N + 1, n), dtype=self.dtype)
            x_trajs[:, 0, :] = x

        # Precompute transposes for vectorized multiplication
        AT = self.A.T
        BT = self.B.T

        if not self.use_output_tracking:
            # State tracking
            for k in range(self.N):
                r_k = ref_traj[k].reshape(1, n)
                e = x - r_k
                u = Ubatch[:, k, :]

                # e'Qe + u'Ru (batch)
                costs += np.einsum('bi,ij,bj->b', e, self.Q, e)
                costs += np.einsum('bi,ij,bj->b', u, self.R, u)

                # x_{k+1} = A x_k + B u_k
                x = (x @ AT) + (u @ BT)

                if need_state_traj:
                    x_trajs[:, k + 1, :] = x

            # Terminal cost
            eT = x - ref_traj[-1].reshape(1, n)
            costs += np.einsum('bi,ij,bj->b', eT, self.Qf, eT)
        else:
            # Output tracking
            CT = self.C.T
            DT = self.D.T
            p = self.output_dim

            for k in range(self.N):
                u = Ubatch[:, k, :]
                y = (x @ CT) + (u @ DT)
                e = y - ref_traj[k].reshape(1, p)

                costs += np.einsum('bi,ij,bj->b', e, self.Q, e)
                costs += np.einsum('bi,ij,bj->b', u, self.R, u)

                # x_{k+1} = A x_k + B u_k
                x = (x @ AT) + (u @ BT)

                if need_state_traj:
                    x_trajs[:, k + 1, :] = x

            # Terminal cost (output, no feedthrough)
            yT = (x @ CT)
            eT = yT - ref_traj[-1].reshape(1, p)
            costs += np.einsum('bi,ij,bj->b', eT, self.Qf, eT)

        # Add constraint violation penalties
        if self.has_constraints:
            for i in range(pop):
                if need_state_traj:
                    penalty = self._compute_constraint_violation_cost(
                        x_trajs[i], Ubatch[i], self._u_prev
                    )
                else:
                    # Only compute input/rate constraint penalties
                    penalty = self._compute_constraint_violation_cost(
                        np.zeros((self.N + 1, n), dtype=self.dtype),
                        Ubatch[i], self._u_prev
                    )
                costs[i] += penalty

        return costs

    # ==================== Utility Methods ====================

    def get_distribution(self) -> Dict[str, np.ndarray]:
        """Get current sampling distribution.

        获取当前采样分布。

        Returns:
            dict: {'mean': (N, m), 'std': (N, m)}
        """
        return {
            'mean': self._mean.copy(),
            'std': self._std.copy()
        }

    def set_distribution(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Set sampling distribution (for warm-start from external source).

        设置采样分布（用于从外部源进行热启动）。

        Args:
            mean: Distribution mean, shape (N, m).
            std: Distribution std, shape (N, m).
        """
        self._mean = np.asarray(mean, dtype=self.dtype).reshape(self.N, self.action_dim)
        self._std = np.asarray(std, dtype=self.dtype).reshape(self.N, self.action_dim)

    def get_cem_info(self) -> Dict[str, Any]:
        """Get CEM controller configuration summary.

        获取 CEM 控制器配置摘要。

        Returns:
            info: Dictionary with CEM configuration details.
        """
        base_info = self.get_mpc_info()
        base_info.update({
            'pop_size': self.pop_size,
            'elite_frac': self.elite_frac,
            'num_elites': self.num_elites,
            'alpha': self.alpha,
            'cem_iters': self.cem_iters,
            'init_std': self.init_std.tolist(),
            'constraints': self.get_constraint_info(),
        })
        return base_info
