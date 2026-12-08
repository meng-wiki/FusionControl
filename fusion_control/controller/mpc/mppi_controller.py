# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: liutianyuan@enn.cn
#
"""Model Predictive Path Integral (MPPI) controllers for FusionControl framework.

MPPI 控制模块 - FusionControl 框架中的路径积分采样优化控制器

This module implements MPPI-style sampling-based MPC:
sample candidate action sequences → rollout dynamics → compute costs →
update action sequence using a soft weighting rule → apply receding horizon
(execute only the first action each step).

本模块实现 MPPI 采样优化 MPC：对未来 N 步控制序列采样并 rollout 计算代价，
再用"软最优"加权更新控制序列，并采用滚动时域策略（每步只执行第一步控制）。

Dynamics:
    - Prefer using `predictor.step(x, u)` for rollout (supports nonlinear models).
    - If `predictor` is not provided, config must provide linear dynamics `A`, `B`:
      $$x_{k+1} = A x_k + B u_k$$

Cost forms:
    - State tracking (no C): track state reference r (dimension n)
    - Output tracking (C/D provided): track output reference y_ref (dimension p),
      $$y_k = C x_k + D u_k$$

Target shapes (inherited from BaseMPC):
    - Single point: (d,) where d=n (state) or d=p (output)
    - N-step trajectory: (N, d)
    - (N+1)-step trajectory: (N+1, d) - first N points used

Constraint support (inherited from BaseMPC):
    - u_max, u_min: input bounds (hard constraint via constrained sampling)
    - du_max: input rate bounds (hard constraint via constrained sampling)
    - x_max, x_min: state bounds (soft constraint via penalty function)
    - y_max, y_min: output bounds (soft constraint via penalty function)
    - constraint_penalty: penalty coefficient for soft constraints (default 1e4)

Example:
    Create and use an MPPI controller::

        ctrl = MPPIController(
            name="mppi",
            config={
                "observation_dim": n,
                "action_dim": m,
                "action_low": action_low,
                "action_high": action_high,
                "horizon": 20,
                "pop_size": 1000,
                "kappa": 5.0,
                "beta": 0.7,
                "noise_sigma": 0.3,
                "Q": Q,
                "R": R,
                "Qf": Qf,
                # Optional linear dynamics if predictor is absent:
                # "A": A, "B": B,
                # Optional output tracking:
                # "C": C, "D": D,
            },
            predictor=predictor,  # optional
        )
        u = ctrl.policy(x, target=ref_or_traj)
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np

from .base_mpc import BaseMPC
from ...predictor import PredictorBase


class MPPIController(BaseMPC):
    """Classic MPPI (path integral) controller.

    经典 MPPI（路径积分）控制器实现。

    Inherits from BaseMPC:
        - Horizon and cost matrix management (N, Q, R, Qf)
        - Output tracking support (C, D matrices)
        - Linear dynamics (A, B matrices) - optional
        - Target trajectory normalization
        - Cost computation utilities

    MPPI-specific features:
        - Samples time-correlated noise (beta smoothing) to construct candidate sequences
        - Rollouts the dynamics model to evaluate costs
        - Updates the control sequence by softmax weighting (temperature controlled by kappa)
        - Applies receding horizon (execute only the first action)

    Attributes:
        pop_size (int): Number of candidate sequences to sample.
        kappa (float): Temperature parameter for softmax weighting.
        beta (float): Time correlation coefficient for noise smoothing.
        noise_sigma (np.ndarray): Standard deviation of sampling noise per action dimension.
        prev_sol (np.ndarray): Previous solution mean, shape (N, m).
        history_u (list): History of applied actions.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize MPPI controller.

        初始化 MPPI 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary.
            predictor: Optional predictor for nonlinear dynamics.

        Raises:
            ValueError: If matrix dimensions are incompatible.
        """
        # Initialize base MPC
        super().__init__(name, config, predictor)

        # MPPI-specific parameters
        self._init_mppi_params()

        # Initialize solution mean and history
        self._init_solution_state()

        self.logger.debug(
            f"MPPIController '{name}' initialized: "
            f"pop_size={self.pop_size}, kappa={self.kappa}, beta={self.beta}"
        )

    def _init_mppi_params(self) -> None:
        """Initialize MPPI-specific parameters.

        初始化 MPPI 特有参数。
        """
        # Sampling parameters
        self.pop_size: int = int(self.config.get('pop_size',
                                  self.config.get('batch_size', 512)))
        self.kappa: float = float(self.config.get('kappa', 5.0))
        self.beta: float = float(self.config.get('beta', 0.7))

        # Noise scale (scalar or vector)
        noise_sigma = self.config.get('noise_sigma', 0.3)
        if np.isscalar(noise_sigma):
            self.noise_sigma = np.full((self.action_dim,), float(noise_sigma),
                                       dtype=self.dtype)
        else:
            self.noise_sigma = np.array(noise_sigma, dtype=self.dtype).reshape(
                self.action_dim)

    def _init_solution_state(self) -> None:
        """Initialize solution mean and history.

        初始化控制序列均值和历史记录。
        """
        self.prev_sol = np.zeros((self.N, self.action_dim), dtype=self.dtype)
        self.history_u = [np.zeros((self.action_dim,), dtype=self.dtype)]
        self._u_prev = np.zeros(self.action_dim, dtype=self.dtype)

    # ==================== Public Interface ====================

    def reset(self) -> bool:
        """Reset internal solution mean and history.

        重置内部均值解（prev_sol）与历史输入（history_u）。

        Returns:
            True if reset succeeds, False otherwise.
        """
        try:
            self._init_solution_state()
            self.logger.debug(f"MPPIController '{self.name}' reset.")
            return True
        except Exception as e:
            self.logger.error(f"Failed to reset MPPI Controller '{self.name}': {e}")
            return False

    def policy(self, observation: np.ndarray, target: np.ndarray,
               info: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Compute MPPI control action (receding horizon).

        计算 MPPI 控制动作（滚动时域，每步只输出第一步控制量）。

        Args:
            observation: Current state observation, shape (n,).
            target: Reference target. Supported shapes:
                - Single point: (d,) where d=n (state) or d=p (output)
                - N-step trajectory: (N, d)
                - (N+1)-step trajectory: (N+1, d)
            info: Optional extra information (unused).

        Returns:
            The clipped action to apply, shape (m,).

        Raises:
            ValueError: If `target` shape is incompatible.
            RuntimeError: If no dynamics are available for rollout.
        """
        x0 = np.asarray(observation, dtype=self.dtype).reshape(self.observation_dim)

        # Normalize target using base class method
        ref_traj = self._normalize_target_trajectory(target)

        # Solve MPPI optimization
        u0 = self._solve(x0, ref_traj)
        u0 = np.clip(u0, self.action_space.low, self.action_space.high)
        return u0

    # ==================== MPPI Core Implementation ====================

    def _sample_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """Sample candidate action sequences with time-correlated noise and constraint-aware sampling.

        生成带时间相关性的噪声并构造候选控制序列（beta 平滑，支持约束采样）。

        When constraints are configured, samples are clipped to satisfy:
            - Input bounds: u_min <= u <= u_max
            - Rate bounds: |u_k - u_{k-1}| <= du_max
            - Action space bounds

        Returns:
            noised_inputs: Candidate sequences after clipping, shape (pop_size, N, m).
            noise: Raw sampled noise, shape (pop_size, N, m).
        """
        m = self.action_dim
        noise = np.random.normal(loc=0.0, scale=1.0,
                                 size=(self.pop_size, self.N, m)).astype(self.dtype)
        noise *= self.noise_sigma.reshape(1, 1, m)

        noised = noise.copy()
        for t in range(self.N):
            if t > 0:
                noised[:, t, :] = (self.beta * (self.prev_sol[t, :] + noise[:, t, :]) +
                                   (1.0 - self.beta) * noised[:, t - 1, :])
            else:
                noised[:, t, :] = (self.beta * (self.prev_sol[t, :] + noise[:, t, :]) +
                                   (1.0 - self.beta) * self.history_u[-1])

        # Apply constraint-aware clipping
        if self.has_input_constraints or self.has_rate_constraints:
            # Use constrained sampling: clip each sample sequence
            for i in range(self.pop_size):
                noised[i] = self._clip_control_sequence(noised[i], self._u_prev)
        else:
            # Simple clip to action bounds
            noised = np.clip(noised, self.action_space.low, self.action_space.high)

        return noised, noise

    def _rollout_cost(self, x0: np.ndarray, U: np.ndarray,
                      ref_traj: np.ndarray) -> float:
        """Rollout dynamics for a candidate sequence and compute quadratic cost with constraint penalties.

        使用 predictor 或线性模型，对给定控制序列 U 进行 rollout 并计算二次型代价（包含约束惩罚）。

        Args:
            x0: Initial state, shape (n,).
            U: Candidate action sequence, shape (N, m).
            ref_traj: Reference trajectory, shape (N, d), where d=n (state) or p (output).

        Returns:
            Total cost as a float.

        Raises:
            RuntimeError: If no dynamics are available for rollout.
        """
        x = x0.reshape(self.observation_dim)
        total = 0.0

        # Store state trajectory for constraint evaluation
        need_state_traj = self.has_state_constraints or self.has_output_constraints
        if need_state_traj:
            x_traj = np.zeros((self.N + 1, self.observation_dim), dtype=self.dtype)
            x_traj[0] = x

        for k in range(self.N):
            # Compute stage cost
            if self.use_output_tracking:
                y_k = (self.C @ x.reshape(-1, 1) + self.D @ U[k].reshape(-1, 1)).reshape(-1)
                e_k = y_k - ref_traj[k]
            else:
                e_k = x - ref_traj[k]

            total += float(e_k.T @ self.Q @ e_k + U[k].T @ self.R @ U[k])

            # Dynamics step
            x = self._step_dynamics_single(x, U[k])

            if need_state_traj:
                x_traj[k + 1] = x

        # Terminal cost
        if self.use_output_tracking:
            y_T = (self.C @ x.reshape(-1, 1)).reshape(-1)  # No D at terminal
            e_T = y_T - ref_traj[-1]
        else:
            e_T = x - ref_traj[-1]
        total += float(e_T.T @ self.Qf @ e_T)

        # Add constraint violation penalty
        if self.has_constraints:
            if need_state_traj:
                total += self._compute_constraint_violation_cost(x_traj, U, self._u_prev)
            else:
                # Only compute input/rate constraint penalties
                dummy_x_traj = np.zeros((self.N + 1, self.observation_dim), dtype=self.dtype)
                total += self._compute_constraint_violation_cost(dummy_x_traj, U, self._u_prev)

        return total

    def _step_dynamics_single(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Single step of dynamics.

        执行单步动力学推演。

        Args:
            x: Current state, shape (n,).
            u: Control action, shape (m,).

        Returns:
            Next state, shape (n,).

        Raises:
            RuntimeError: If no dynamics are available.
        """
        if self.predictor is not None:
            x_next, _ = self.predictor.step(x, u)
            return np.asarray(x_next, dtype=self.dtype).reshape(-1)
        elif self.has_linear_dynamics:
            return (self.A @ x.reshape(-1, 1) + self.B @ u.reshape(-1, 1)).reshape(-1)
        else:
            raise RuntimeError("No dynamics available for rollout.")

    def _solve(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Solve MPPI optimization and return the first control action.

        执行一次 MPPI 优化并返回第一步控制量（用于 receding horizon）。

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            u0: First action of the optimized sequence, shape (m,).
        """
        noised_inputs, _ = self._sample_sequences()

        # Evaluate costs
        costs = np.zeros((self.pop_size,), dtype=self.dtype)
        for i in range(self.pop_size):
            costs[i] = self._rollout_cost(x0, noised_inputs[i], ref_traj)
        rewards = -costs

        # Softmax weighting (path integral)
        z = rewards.max()
        exp_rw = np.exp(self.kappa * (rewards - z))
        denom = exp_rw.sum() + 1e-10
        weights = (exp_rw / denom).reshape(self.pop_size, 1, 1)

        sol = (weights * noised_inputs).sum(axis=0)

        # Shift window and update history
        self.prev_sol[:-1] = sol[1:]
        self.prev_sol[-1] = sol[-1]
        self.history_u.append(sol[0].copy())

        # Update previous control for rate constraint
        self._u_prev = sol[0].copy()

        return sol[0]

    # ==================== Utility Methods ====================

    def get_solution(self) -> np.ndarray:
        """Get current solution mean.

        获取当前控制序列均值。

        Returns:
            prev_sol: Current solution mean, shape (N, m).
        """
        return self.prev_sol.copy()

    def set_solution(self, sol: np.ndarray) -> None:
        """Set solution mean (warm start).

        设置控制序列均值（热启动）。

        Args:
            sol: Solution array, shape (N, m).
        """
        self.prev_sol = np.asarray(sol, dtype=self.dtype).reshape(self.N, self.action_dim)

    def get_mppi_info(self) -> Dict[str, Any]:
        """Get MPPI controller configuration summary.

        获取 MPPI 控制器配置摘要。

        Returns:
            info: Dictionary with configuration details.
        """
        base_info = self.get_mpc_info()
        base_info.update({
            'pop_size': self.pop_size,
            'kappa': self.kappa,
            'beta': self.beta,
            'noise_sigma': self.noise_sigma.tolist(),
            'constraints': self.get_constraint_info(),
        })
        return base_info


class MPPIWilliamsController(MPPIController):
    """MPPI-Williams variant controller.

    MPPI-Williams 变体控制器：
        - Uses Williams-style weighting update based on costs and temperature λ (lambd)
        - Update rule: sol = prev_sol + Σ_i w_i · noise^(i)

    Reference:
        G. Williams et al., "Information theoretic MPC for model-based reinforcement learning,"
        ICRA 2017.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize MPPI-Williams controller.

        初始化 MPPI-Williams 控制器。

        Args:
            name: Controller instance name.
            config: Configuration dictionary.
            predictor: Optional predictor for nonlinear dynamics.
        """
        super().__init__(name, config, predictor)
        self.lambd: float = float(self.config.get('lambd',
                                   self.config.get('lambda', 1.0)))
        self.logger.debug(f"MPPIWilliamsController '{name}' initialized: lambd={self.lambd}")

    def _sample_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """Sample sequences for Williams variant (no beta smoothing) with constraint-aware sampling.

        Williams 版本：不做 beta 平滑，直接在 prev_sol 上叠加噪声（支持约束采样）。

        Returns:
            noised: Candidate sequences after clipping, shape (pop_size, N, m).
            noise: Raw sampled noise, shape (pop_size, N, m).
        """
        m = self.action_dim
        noise = np.random.normal(loc=0.0, scale=1.0,
                                 size=(self.pop_size, self.N, m)).astype(self.dtype)
        noise *= self.noise_sigma.reshape(1, 1, m)
        noised = self.prev_sol.reshape(1, self.N, m) + noise

        # Apply constraint-aware clipping
        if self.has_input_constraints or self.has_rate_constraints:
            for i in range(self.pop_size):
                noised[i] = self._clip_control_sequence(noised[i], self._u_prev)
        else:
            noised = np.clip(noised, self.action_space.low, self.action_space.high)

        return noised, noise

    def _solve(self, x0: np.ndarray, ref_traj: np.ndarray) -> np.ndarray:
        """Solve Williams MPPI optimization and return the first action.

        执行 Williams 变体的 MPPI 优化并返回第一步控制量。

        Args:
            x0: Initial state, shape (n,).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            u0: First action of the optimized sequence, shape (m,).
        """
        noised_inputs, noise = self._sample_sequences()

        # Evaluate costs
        costs = np.zeros((self.pop_size,), dtype=self.dtype)
        for i in range(self.pop_size):
            costs[i] = self._rollout_cost(x0, noised_inputs[i], ref_traj)

        # Williams weighting
        beta_cost = costs.min()
        weights = np.exp(-(costs - beta_cost) / max(self.lambd, 1e-8))
        eta = weights.sum() + 1e-10
        weights = (weights / eta).reshape(self.pop_size, 1, 1)

        # Update mean using noise
        sol = self.prev_sol + (weights * noise).sum(axis=0)

        # Apply constraint-aware clipping to the solution
        if self.has_input_constraints or self.has_rate_constraints:
            sol = self._clip_control_sequence(sol, self._u_prev)
        else:
            sol = np.clip(sol, self.action_space.low, self.action_space.high)

        # Shift window and update history
        self.prev_sol[:-1] = sol[1:]
        self.prev_sol[-1] = sol[-1]
        self.history_u.append(sol[0].copy())

        # Update previous control for rate constraint
        self._u_prev = sol[0].copy()

        return sol[0]

    def get_mppi_info(self) -> Dict[str, Any]:
        """Get MPPI-Williams controller configuration summary.

        获取 MPPI-Williams 控制器配置摘要。

        Returns:
            info: Dictionary with configuration details.
        """
        info = super().get_mppi_info()
        info['lambd'] = self.lambd
        info['variant'] = 'Williams'
        return info
