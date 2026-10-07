# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: liutianyuan@enn.cn
#
"""Base MPC controller for FusionControl framework.

MPC 控制器基类 - 所有 MPC 类控制器的统一抽象

This module provides a unified base class for all MPC-style controllers, including:
- Finite-horizon MPC (Riccati / QP form)
- Sampling-based MPC (CEM, MPPI)
- Shooting-based controllers

本模块为所有 MPC 类控制器提供统一的基类，封装了：
- 时域参数管理 (horizon, control_horizon)
- 代价权重管理 (Q, R, Qf, Qy)
- 输出矩阵管理 (C, D) - 支持输出跟踪
- 动力学矩阵管理 (A, B) - 可选线性模型
- 目标轨迹规范化 - 支持单点或 N 步轨迹
- 代价计算工具方法

Trajectory Support:
    All MPC controllers derived from this base support flexible target formats:
    - Single point target: shape (d,) → automatically expanded to constant trajectory
    - N-step trajectory: shape (N, d) → used directly
    - (N+1)-step trajectory: shape (N+1, d) → first N steps used

    所有继承此基类的 MPC 控制器支持灵活的目标格式：
    - 单点目标：(d,) → 自动扩展为常值轨迹
    - N 步轨迹：(N, d) → 直接使用
    - (N+1) 步轨迹：(N+1, d) → 使用前 N 步

Config fields (common to all MPC controllers):
    Required:
        - observation_dim (int): state dimension n
        - action_dim (int): action dimension m
        - action_low / action_high: action bounds
    
    Optional (with defaults):
        - horizon (int): prediction horizon N, default 20
        - control_horizon (int): control horizon M, default equals N
        - Q: state cost weight (n, n), default identity
        - R: control cost weight (m, m), default 0.01 * identity
        - Qf: terminal cost weight (n, n), default equals Q
        - Qy: output cost weight (p, p), default identity (when C provided)
        - A, B: linear dynamics matrices (optional, for model-based rollout)
        - C, D: output matrices (optional, for output tracking)
    
    Constraint config fields (optional):
        - u_max: input upper bounds (scalar or (m,) array)
        - u_min: input lower bounds (scalar or (m,) array)
        - du_max: input rate bounds (scalar or (m,) array)
        - x_max: state upper bounds (scalar or (n,) array)
        - x_min: state lower bounds (scalar or (n,) array)
        - y_max: output upper bounds (scalar or (p,) array)
        - y_min: output lower bounds (scalar or (p,) array)
        - constraint_penalty: penalty coefficient for soft constraints (default 1e4)

Example:
    Subclass implementation::

        class MyMPCController(BaseMPCController):
            def __init__(self, name, config=None, predictor=None):
                super().__init__(name, config, predictor)
                # Custom initialization...
            
            def policy(self, observation, target, info=None):
                # Normalize target to trajectory
                ref_traj = self._normalize_target_trajectory(target)
                # Custom MPC logic...
                return action
"""

from abc import abstractmethod
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

from ..base_controller import BaseController
from ...predictor import PredictorBase


class BaseMPC(BaseController):
    """Base class for all MPC-style controllers.

    MPC 控制器基类

    This class provides common functionality for all MPC controllers:
    - Horizon and cost matrix management
    - Target trajectory normalization (single point or N-step)
    - Optional output tracking support (with C, D matrices)
    - Optional linear dynamics support (with A, B matrices)
    - Quadratic cost computation utilities

    本类为所有 MPC 控制器提供公共功能：
    - 时域与代价矩阵管理
    - 目标轨迹规范化（单点或 N 步）
    - 可选的输出跟踪支持（C、D 矩阵）
    - 可选的线性动力学支持（A、B 矩阵）
    - 二次型代价计算工具

    Attributes:
        N (int): Prediction horizon.
        M (int): Control horizon (defaults to N).
        Q (np.ndarray): State cost weight matrix (n, n) or (p, p) for output tracking.
        R (np.ndarray): Control cost weight matrix (m, m).
        Qf (np.ndarray): Terminal cost weight matrix.
        Qy (np.ndarray): Output cost weight matrix (p, p), optional.
        A (np.ndarray): State transition matrix (n, n), optional.
        B (np.ndarray): Control input matrix (n, m), optional.
        C (np.ndarray): Output matrix (p, n), optional.
        D (np.ndarray): Feedthrough matrix (p, m), optional.
        output_dim (int): Output dimension p (equals n if C not provided).
        use_output_tracking (bool): Whether output tracking is enabled.
        u_max (np.ndarray): Input upper bounds, shape (m,), optional.
        u_min (np.ndarray): Input lower bounds, shape (m,), optional.
        du_max (np.ndarray): Input rate bounds, shape (m,), optional.
        x_max (np.ndarray): State upper bounds, shape (n,), optional.
        x_min (np.ndarray): State lower bounds, shape (n,), optional.
        y_max (np.ndarray): Output upper bounds, shape (p,), optional.
        y_min (np.ndarray): Output lower bounds, shape (p,), optional.
        constraint_penalty (float): Penalty coefficient for soft constraints.
        _u_prev (np.ndarray): Previous control input for rate constraint.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None,
                 predictor: Optional[PredictorBase] = None):
        """Initialize the base MPC controller.

        初始化 MPC 控制器基类。

        Args:
            name: Controller instance name.
            config: Configuration dictionary. See class/module docstring for details.
            predictor: Optional predictor instance for model-based rollout.

        Raises:
            ValueError: If matrix dimensions are inconsistent with configuration.
        """
        super().__init__(name, config, predictor)

        # Initialize horizon parameters
        self._init_horizon_params()

        # Initialize cost matrices
        self._init_cost_matrices()

        # Initialize optional dynamics matrices (A, B)
        self._init_dynamics_matrices()

        # Initialize optional output matrices (C, D)
        self._init_output_matrices()

        # Validate all matrix dimensions
        self._validate_mpc_matrices()

        # Initialize constraint parameters
        self._init_constraint_params()

        self.logger.debug(
            f"BaseMPCController '{name}' initialized: "
            f"N={self.N}, M={self.M}, output_tracking={self.use_output_tracking}, "
            f"has_constraints={self.has_constraints}"
        )

    # ==================== Initialization Methods ====================

    def _init_horizon_params(self) -> None:
        """Initialize horizon parameters from config.

        从配置初始化时域参数。
        """
        self.N: int = int(self.config.get('horizon', self.config.get('pred_len', 10)))
        self.M: int = int(self.config.get('control_horizon', self.N))

        if self.M > self.N:
            self.logger.warning(
                f"control_horizon ({self.M}) > horizon ({self.N}), setting M = N"
            )
            self.M = self.N

    def _init_cost_matrices(self) -> None:
        """Initialize cost weight matrices (Q, R, Qf, Qy) from config.

        从配置初始化代价权重矩阵。

        Notes:
            - Q, Qf dimensions depend on whether output tracking is enabled
            - This method is called before _init_output_matrices, so we use
              observation_dim for initial Q/Qf; they may be overwritten later
              if output tracking is enabled.
        """
        n, m = self.observation_dim, self.action_dim

        # State cost weight Q (may be overwritten for output tracking)
        Q_config = self.config.get('Q')
        if Q_config is not None:
            self.Q = np.array(Q_config, dtype=self.dtype)
        else:
            self.Q = np.eye(n, dtype=self.dtype)

        # Control cost weight R
        R_config = self.config.get('R')
        if R_config is not None:
            self.R = np.array(R_config, dtype=self.dtype)
        else:
            self.R = np.eye(m, dtype=self.dtype) * 0.01

        # Terminal cost weight Qf (defaults to Q)
        Qf_config = self.config.get('Qf')
        if Qf_config is not None:
            self.Qf = np.array(Qf_config, dtype=self.dtype)
        else:
            self.Qf = self.Q.copy()

        # Output cost weight Qy (will be set properly in _init_output_matrices)
        self.Qy: Optional[np.ndarray] = None

    def _init_dynamics_matrices(self) -> None:
        """Initialize optional linear dynamics matrices (A, B) from config.

        从配置初始化可选的线性动力学矩阵。

        These matrices are used for model-based rollout when predictor is not provided.
        """
        A_config = self.config.get('A')
        B_config = self.config.get('B')

        if A_config is not None:
            self.A: Optional[np.ndarray] = np.array(A_config, dtype=self.dtype)
        else:
            self.A = None

        if B_config is not None:
            self.B: Optional[np.ndarray] = np.array(B_config, dtype=self.dtype)
        else:
            self.B = None

        # Check if dynamics are available
        self.has_linear_dynamics: bool = (self.A is not None and self.B is not None)

        if not self.has_linear_dynamics and self.predictor is None:
            self.logger.warning(
                "No linear dynamics (A, B) and no predictor provided. "
                "Model-based rollout will not be available."
            )

    def _init_output_matrices(self) -> None:
        """Initialize optional output matrices (C, D) and related settings.

        从配置初始化可选的输出矩阵，并设置输出跟踪模式。

        When C is provided, the controller switches to output tracking mode:
        - Tracking error is computed in output space: e_y = y - y_ref
        - Q and Qf should have dimensions (p, p) instead of (n, n)
        """
        n, m = self.observation_dim, self.action_dim

        C_config = self.config.get('C')
        D_config = self.config.get('D')

        if C_config is not None:
            self.C: Optional[np.ndarray] = np.array(C_config, dtype=self.dtype)
            p = self.C.shape[0]

            # Validate C shape
            if self.C.shape[1] != n:
                raise ValueError(
                    f"Matrix C must have shape (p, {n}), got {self.C.shape}"
                )

            # Initialize D (feedthrough matrix)
            if D_config is not None:
                self.D: Optional[np.ndarray] = np.array(D_config, dtype=self.dtype)
                if self.D.shape != (p, m):
                    raise ValueError(
                        f"Matrix D must have shape ({p}, {m}), got {self.D.shape}"
                    )
            else:
                self.D = np.zeros((p, m), dtype=self.dtype)

            # Output dimension
            self.output_dim: int = p
            self.use_output_tracking: bool = True

            # Initialize Qy for output tracking
            Qy_config = self.config.get('Qy')
            if Qy_config is not None:
                self.Qy = np.array(Qy_config, dtype=self.dtype)
            else:
                self.Qy = np.eye(p, dtype=self.dtype)

            # Re-check Q and Qf dimensions for output tracking
            # If user provided Q with wrong dimension, try to use Qy instead
            if self.Q.shape != (p, p):
                self.logger.info(
                    f"Output tracking enabled: using Qy ({p}, {p}) as Q for cost computation"
                )
                self.Q = self.Qy.copy()
            if self.Qf.shape != (p, p):
                self.Qf = self.Q.copy()

        else:
            self.C = None
            self.D = None
            self.output_dim = n
            self.use_output_tracking = False

    def _validate_mpc_matrices(self) -> None:
        """Validate all MPC matrix dimensions.

        验证所有 MPC 矩阵的维度是否一致。

        Raises:
            ValueError: If any matrix has incompatible dimensions.
        """
        n, m = self.observation_dim, self.action_dim

        # Validate R (always m x m)
        if self.R.shape != (m, m):
            raise ValueError(
                f"Matrix R must have shape ({m}, {m}), got {self.R.shape}"
            )

        # Validate dynamics matrices if provided
        if self.A is not None and self.A.shape != (n, n):
            raise ValueError(
                f"Matrix A must have shape ({n}, {n}), got {self.A.shape}"
            )
        if self.B is not None and self.B.shape != (n, m):
            raise ValueError(
                f"Matrix B must have shape ({n}, {m}), got {self.B.shape}"
            )

        # Validate Q and Qf dimensions based on tracking mode
        if self.use_output_tracking:
            p = self.output_dim
            if self.Q.shape != (p, p):
                raise ValueError(
                    f"For output tracking, Q must have shape ({p}, {p}), got {self.Q.shape}"
                )
            if self.Qf.shape != (p, p):
                raise ValueError(
                    f"For output tracking, Qf must have shape ({p}, {p}), got {self.Qf.shape}"
                )
            if self.Qy is not None and self.Qy.shape != (p, p):
                raise ValueError(
                    f"Matrix Qy must have shape ({p}, {p}), got {self.Qy.shape}"
                )
        else:
            if self.Q.shape != (n, n):
                raise ValueError(
                    f"Matrix Q must have shape ({n}, {n}), got {self.Q.shape}"
                )
            if self.Qf.shape != (n, n):
                raise ValueError(
                    f"Matrix Qf must have shape ({n}, {n}), got {self.Qf.shape}"
                )

    def _init_constraint_params(self) -> None:
        """Initialize constraint parameters from config.

        从配置初始化约束参数。

        Supported constraints:
            - u_max, u_min: input bounds
            - du_max: input rate bounds
            - x_max, x_min: state bounds (soft constraint via penalty)
            - y_max, y_min: output bounds (soft constraint via penalty)
        """
        n, m = self.observation_dim, self.action_dim
        p = self.output_dim if self.use_output_tracking else n

        # Input constraints
        u_max = self.config.get('u_max', None)
        u_min = self.config.get('u_min', None)
        du_max = self.config.get('du_max', None)

        self.u_max: Optional[np.ndarray] = self._to_constraint_vec(u_max, m, np.inf) if u_max is not None else None
        self.u_min: Optional[np.ndarray] = self._to_constraint_vec(u_min, m, -np.inf) if u_min is not None else None
        self.du_max: Optional[np.ndarray] = self._to_constraint_vec(du_max, m, np.inf) if du_max is not None else None

        # State constraints
        x_max = self.config.get('x_max', None)
        x_min = self.config.get('x_min', None)
        self.x_max: Optional[np.ndarray] = self._to_constraint_vec(x_max, n, np.inf) if x_max is not None else None
        self.x_min: Optional[np.ndarray] = self._to_constraint_vec(x_min, n, -np.inf) if x_min is not None else None

        # Output constraints
        y_max = self.config.get('y_max', None)
        y_min = self.config.get('y_min', None)
        self.y_max: Optional[np.ndarray] = self._to_constraint_vec(y_max, p, np.inf) if y_max is not None else None
        self.y_min: Optional[np.ndarray] = self._to_constraint_vec(y_min, p, -np.inf) if y_min is not None else None

        # Penalty coefficient for soft constraints
        self.constraint_penalty: float = float(self.config.get('constraint_penalty', 1e4))

        # Previous control input (for rate constraint)
        self._u_prev: np.ndarray = np.zeros(m, dtype=self.dtype)

    def _to_constraint_vec(self, val, n: int, default: float) -> np.ndarray:
        """Convert scalar/list to a length-n constraint vector.

        将标量或列表转换为长度为 n 的约束向量。

        Args:
            val: Scalar, list/array, or None.
            n: Target length.
            default: Default fill value when val is None or needs padding.

        Returns:
            A 1-D numpy array of length n.
        """
        if val is None:
            return np.full(n, default, dtype=self.dtype)
        if isinstance(val, (int, float)):
            return np.full(n, float(val), dtype=self.dtype)
        arr = np.array(val, dtype=self.dtype).flatten()
        if arr.size < n:
            return np.pad(arr, (0, n - arr.size), constant_values=default)
        return arr[:n]

    @property
    def has_constraints(self) -> bool:
        """Check if any constraints are configured.

        检查是否配置了任何约束。
        """
        return any([
            self.u_max is not None,
            self.u_min is not None,
            self.du_max is not None,
            self.x_max is not None,
            self.x_min is not None,
            self.y_max is not None,
            self.y_min is not None,
        ])

    @property
    def has_input_constraints(self) -> bool:
        """Check if input constraints are configured."""
        return self.u_max is not None or self.u_min is not None

    @property
    def has_rate_constraints(self) -> bool:
        """Check if input rate constraints are configured."""
        return self.du_max is not None

    @property
    def has_state_constraints(self) -> bool:
        """Check if state constraints are configured."""
        return self.x_max is not None or self.x_min is not None

    @property
    def has_output_constraints(self) -> bool:
        """Check if output constraints are configured."""
        return self.y_max is not None or self.y_min is not None

    # ==================== Constraint Handling Utilities ====================

    def _clip_control_sequence(
        self,
        u_seq: np.ndarray,
        u_prev: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Clip control sequence with input and rate constraints.

        对控制序列应用输入约束和变化率约束（约束投影）。

        Args:
            u_seq: Control sequence, shape (N, m).
            u_prev: Previous control input for rate constraint, shape (m,).
                    If None, uses self._u_prev.

        Returns:
            u_clipped: Clipped control sequence, shape (N, m).
        """
        if u_prev is None:
            u_prev = self._u_prev

        N, m = u_seq.shape
        u_clipped = u_seq.copy()

        for k in range(N):
            # Apply rate constraint first (relative to previous step)
            if self.du_max is not None:
                u_ref = u_prev if k == 0 else u_clipped[k - 1]
                u_clipped[k] = np.clip(
                    u_clipped[k],
                    u_ref - self.du_max,
                    u_ref + self.du_max
                )

            # Then apply amplitude constraints
            if self.u_max is not None:
                u_clipped[k] = np.minimum(u_clipped[k], self.u_max)
            if self.u_min is not None:
                u_clipped[k] = np.maximum(u_clipped[k], self.u_min)

            # Finally clip to action space bounds
            u_clipped[k] = np.clip(
                u_clipped[k],
                self.action_space.low,
                self.action_space.high
            )

        return u_clipped

    def _compute_constraint_violation_cost(
        self,
        x_traj: np.ndarray,
        u_seq: np.ndarray,
        u_prev: Optional[np.ndarray] = None
    ) -> float:
        """Compute penalty cost for constraint violations.

        计算约束违反的惩罚代价（软约束/惩罚函数法）。

        This method computes quadratic penalty for:
            - Input bound violations: (u - u_max)^2 or (u_min - u)^2
            - Input rate violations: (|du| - du_max)^2
            - State bound violations: (x - x_max)^2 or (x_min - x)^2
            - Output bound violations: (y - y_max)^2 or (y_min - y)^2

        Args:
            x_traj: State trajectory, shape (N+1, n) or (N, n).
            u_seq: Control sequence, shape (N, m).
            u_prev: Previous control input for rate constraint, shape (m,).
                    If None, uses self._u_prev.

        Returns:
            penalty: Total constraint violation penalty cost.
        """
        if u_prev is None:
            u_prev = self._u_prev

        penalty = 0.0
        rho = self.constraint_penalty

        # Input bound violations
        if self.u_max is not None:
            violation = np.maximum(0.0, u_seq - self.u_max)
            penalty += rho * np.sum(violation ** 2)
        if self.u_min is not None:
            violation = np.maximum(0.0, self.u_min - u_seq)
            penalty += rho * np.sum(violation ** 2)

        # Input rate violations
        if self.du_max is not None:
            # Build full control sequence including u_prev
            u_full = np.vstack([u_prev.reshape(1, -1), u_seq])
            du = np.diff(u_full, axis=0)  # shape (N, m)
            violation = np.maximum(0.0, np.abs(du) - self.du_max)
            penalty += rho * np.sum(violation ** 2)

        # State bound violations
        if self.x_max is not None:
            violation = np.maximum(0.0, x_traj - self.x_max)
            penalty += rho * np.sum(violation ** 2)
        if self.x_min is not None:
            violation = np.maximum(0.0, self.x_min - x_traj)
            penalty += rho * np.sum(violation ** 2)

        # Output bound violations (if output tracking enabled)
        if self.use_output_tracking and (self.y_max is not None or self.y_min is not None):
            y_traj = self._compute_output_trajectory(x_traj, u_seq)
            if self.y_max is not None:
                violation = np.maximum(0.0, y_traj - self.y_max)
                penalty += rho * np.sum(violation ** 2)
            if self.y_min is not None:
                violation = np.maximum(0.0, self.y_min - y_traj)
                penalty += rho * np.sum(violation ** 2)

        return penalty

    def _compute_output_trajectory(
        self,
        x_traj: np.ndarray,
        u_seq: np.ndarray
    ) -> np.ndarray:
        """Compute output trajectory from state trajectory.

        从状态轨迹计算输出轨迹。

        Args:
            x_traj: State trajectory, shape (N+1, n) or (N, n).
            u_seq: Control sequence, shape (N, m).

        Returns:
            y_traj: Output trajectory, shape (N, p).
        """
        if not self.use_output_tracking or self.C is None:
            # Return state trajectory if no output tracking
            return x_traj[:len(u_seq)]

        N = len(u_seq)
        p = self.output_dim
        y_traj = np.zeros((N, p), dtype=self.dtype)

        for k in range(N):
            y_traj[k] = self.C @ x_traj[k] + self.D @ u_seq[k]

        return y_traj

    def _get_feasible_bounds(
        self,
        k: int,
        u_prev: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get feasible bounds for control at step k considering all constraints.

        获取第 k 步控制量的可行范围（考虑所有约束）。

        The feasible region is the intersection of:
            - Input bounds: [u_min, u_max]
            - Rate bounds: [u_prev - du_max, u_prev + du_max]
            - Action space: [action_low, action_high]

        Args:
            k: Time step index.
            u_prev: Previous control input (at step k-1), shape (m,).

        Returns:
            lb: Lower bound, shape (m,).
            ub: Upper bound, shape (m,).
        """
        m = self.action_dim

        # Start with action space bounds
        lb = self.action_space.low.copy()
        ub = self.action_space.high.copy()

        # Intersect with input bounds
        if self.u_min is not None:
            lb = np.maximum(lb, self.u_min)
        if self.u_max is not None:
            ub = np.minimum(ub, self.u_max)

        # Intersect with rate bounds
        if self.du_max is not None:
            lb = np.maximum(lb, u_prev - self.du_max)
            ub = np.minimum(ub, u_prev + self.du_max)

        return lb, ub

    def get_constraint_info(self) -> Dict[str, Any]:
        """Get constraint configuration summary.

        获取约束配置摘要。

        Returns:
            info: Dictionary with constraint details.
        """
        return {
            'has_constraints': self.has_constraints,
            'has_input_constraints': self.has_input_constraints,
            'has_rate_constraints': self.has_rate_constraints,
            'has_state_constraints': self.has_state_constraints,
            'has_output_constraints': self.has_output_constraints,
            'u_max': self.u_max.tolist() if self.u_max is not None else None,
            'u_min': self.u_min.tolist() if self.u_min is not None else None,
            'du_max': self.du_max.tolist() if self.du_max is not None else None,
            'x_max': self.x_max.tolist() if self.x_max is not None else None,
            'x_min': self.x_min.tolist() if self.x_min is not None else None,
            'y_max': self.y_max.tolist() if self.y_max is not None else None,
            'y_min': self.y_min.tolist() if self.y_min is not None else None,
            'constraint_penalty': self.constraint_penalty,
        }

    # ==================== Target Trajectory Normalization ====================

    def _normalize_target_trajectory(
        self,
        target: np.ndarray,
        horizon: Optional[int] = None,
        dim: Optional[int] = None
    ) -> np.ndarray:
        """Normalize target to a horizon-length trajectory.

        将目标规范化为长度为 horizon 的轨迹。

        This method supports flexible target formats:
        - Single point (d,) → expanded to constant trajectory (horizon, d)
        - Full trajectory (horizon, d) → used directly
        - Extended trajectory (>horizon, d) → first horizon steps used
        - Short trajectory (<horizon, d) → padded with last value

        本方法支持灵活的目标格式：
        - 单点 (d,) → 扩展为常值轨迹 (horizon, d)
        - 完整轨迹 (horizon, d) → 直接使用
        - 超长轨迹 (>horizon, d) → 使用前 horizon 步
        - 短轨迹 (<horizon, d) → 用最后一个值填充

        Args:
            target: Target array with shape (d,), (N, d) where N can be any length.
            horizon: Target horizon length. Defaults to self.N.
            dim: Target dimension. Defaults to output_dim (p) if output tracking,
                 otherwise observation_dim (n).

        Returns:
            ref_traj: Normalized trajectory with shape (horizon, dim).

        Raises:
            ValueError: If target shape is incompatible with dim.
        """
        if horizon is None:
            horizon = self.N + 1
        if dim is None:
            dim = self.output_dim if self.use_output_tracking else self.observation_dim

        tgt = np.asarray(target, dtype=self.dtype)

        # Case 1: Single point target (d,) → expand to constant trajectory
        if tgt.ndim == 1:
            if tgt.shape[0] != dim:
                raise ValueError(
                    f"Target shape {tgt.shape} incompatible with dim={dim}. "
                    f"Expected shape ({dim},) or (N, {dim})"
                )
            return np.tile(tgt.reshape(1, dim), (horizon, 1))

        # Case 2: 2D target
        if tgt.ndim == 2:
            if tgt.shape[1] != dim:
                raise ValueError(
                    f"Target shape {tgt.shape} incompatible with dim={dim}. "
                    f"Expected shape ({dim},) or (N, {dim})"
                )
            
            # Exact match (horizon, dim)
            if tgt.shape[0] == horizon:
                return tgt
            
            # Row vector (1, dim) as single point
            if tgt.shape[0] == 1:
                return np.tile(tgt, (horizon, 1))

            # Extended trajectory (>horizon, dim) → truncate to first horizon steps
            if tgt.shape[0] > horizon:
                return tgt[:horizon].copy()
            
            # Short trajectory (<horizon, dim) → pad with last value
            if tgt.shape[0] < horizon:
                pad_length = horizon - tgt.shape[0]
                last_value = tgt[-1:, :]  # shape (1, dim)
                padding = np.tile(last_value, (pad_length, 1))
                return np.vstack([tgt, padding])

        # Invalid shape
        raise ValueError(
            f"Target shape {tgt.shape} incompatible with dim={dim}. "
            f"Expected shape ({dim},) or (N, {dim})"
        )

    def _normalize_output_reference(
        self,
        y_ref: np.ndarray,
        horizon: Optional[int] = None
    ) -> np.ndarray:
        """Normalize output reference to a horizon-length trajectory.

        将输出参考规范化为长度为 horizon 的轨迹。

        This is a convenience wrapper around _normalize_target_trajectory
        specifically for output references when C is provided.

        Args:
            y_ref: Output reference with shape (p,), (horizon, p), or (horizon+1, p).
            horizon: Target horizon length. Defaults to self.N.

        Returns:
            y_ref_traj: Normalized output trajectory with shape (horizon, p).

        Raises:
            ValueError: If output tracking is not enabled (C not provided).
        """
        if not self.use_output_tracking:
            raise ValueError(
                "Output reference normalization requires output tracking (C matrix). "
                "Set 'C' in config to enable output tracking."
            )
        return self._normalize_target_trajectory(
            y_ref, horizon=horizon, dim=self.output_dim
        )

    # ==================== Cost Computation Utilities ====================

    def _compute_stage_cost(
        self,
        x: np.ndarray,
        u: np.ndarray,
        ref: np.ndarray,
        Q: Optional[np.ndarray] = None,
        R: Optional[np.ndarray] = None
    ) -> float:
        """Compute stage cost at a single time step.

        计算单步代价。

        For state tracking (no C): cost = (x - ref)' Q (x - ref) + u' R u
        For output tracking (C provided): cost = (y - ref)' Q (y - ref) + u' R u
            where y = C x + D u

        Args:
            x: Current state, shape (n,).
            u: Control input, shape (m,).
            ref: Reference (state or output), shape (n,) or (p,).
            Q: Cost weight matrix. Defaults to self.Q.
            R: Control cost weight. Defaults to self.R.

        Returns:
            cost: Scalar stage cost value.
        """
        if Q is None:
            Q = self.Q
        if R is None:
            R = self.R

        x = x.reshape(-1)
        u = u.reshape(-1)
        ref = ref.reshape(-1)

        if self.use_output_tracking and self.C is not None:
            # Output tracking: e = y - y_ref, where y = Cx + Du
            y = self.C @ x + self.D @ u
            e = y - ref
        else:
            # State tracking: e = x - x_ref
            e = x - ref

        # Quadratic cost: e' Q e + u' R u
        cost = float(e.T @ Q @ e + u.T @ R @ u)
        return cost

    def _compute_terminal_cost(
        self,
        x: np.ndarray,
        ref: np.ndarray,
        Qf: Optional[np.ndarray] = None
    ) -> float:
        """Compute terminal cost.

        计算终端代价。

        For state tracking (no C): cost = (x - ref)' Qf (x - ref)
        For output tracking (C provided): cost = (y - ref)' Qf (y - ref)
            where y = C x (no u at terminal)

        Args:
            x: Terminal state, shape (n,).
            ref: Terminal reference, shape (n,) or (p,).
            Qf: Terminal cost weight. Defaults to self.Qf.

        Returns:
            cost: Scalar terminal cost value.
        """
        if Qf is None:
            Qf = self.Qf

        x = x.reshape(-1)
        ref = ref.reshape(-1)

        if self.use_output_tracking and self.C is not None:
            # Output tracking: terminal output (no feedthrough term)
            y = self.C @ x
            e = y - ref
        else:
            # State tracking
            e = x - ref

        cost = float(e.T @ Qf @ e)
        return cost

    def _compute_trajectory_cost(
        self,
        x_traj: np.ndarray,
        u_traj: np.ndarray,
        ref_traj: np.ndarray
    ) -> float:
        """Compute total trajectory cost over horizon.

        计算整条轨迹的总代价。

        Cost = Σ_{k=0}^{N-1} stage_cost(x_k, u_k, ref_k) + terminal_cost(x_N, ref_{N-1})

        Args:
            x_traj: State trajectory, shape (N+1, n) or (N, n).
            u_traj: Control trajectory, shape (N, m).
            ref_traj: Reference trajectory, shape (N, d) where d = n or p.

        Returns:
            total_cost: Total trajectory cost.
        """
        N = u_traj.shape[0]
        total_cost = 0.0

        # Stage costs
        for k in range(N):
            x_k = x_traj[k]
            u_k = u_traj[k]
            ref_k = ref_traj[k]
            total_cost += self._compute_stage_cost(x_k, u_k, ref_k)

        # Terminal cost (use last reference point)
        if x_traj.shape[0] > N:
            x_N = x_traj[N]
        else:
            x_N = x_traj[-1]
        ref_N = ref_traj[-1]
        total_cost += self._compute_terminal_cost(x_N, ref_N)

        return total_cost

    # ==================== Dynamics Rollout Utilities ====================

    def _step_dynamics(
        self,
        x: np.ndarray,
        u: np.ndarray
    ) -> np.ndarray:
        """Perform one-step dynamics rollout.

        执行单步动力学推演。

        Uses predictor if available, otherwise uses linear dynamics (A, B).

        Args:
            x: Current state, shape (n,).
            u: Control input, shape (m,).

        Returns:
            x_next: Next state, shape (n,).

        Raises:
            RuntimeError: If neither predictor nor linear dynamics are available.
        """
        x = x.reshape(-1)
        u = u.reshape(-1)

        if self.predictor is not None:
            x_next, _ = self.predictor.step(x, u)
            return np.asarray(x_next, dtype=self.dtype).reshape(-1)

        if self.has_linear_dynamics:
            x_next = self.A @ x + self.B @ u
            return x_next.reshape(-1)

        raise RuntimeError(
            "No dynamics available for rollout. "
            "Provide either a predictor or linear dynamics (A, B) in config."
        )

    def _rollout_trajectory(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray
    ) -> np.ndarray:
        """Rollout dynamics for a control sequence.

        对控制序列进行动力学推演。

        Args:
            x0: Initial state, shape (n,).
            u_seq: Control sequence, shape (N, m).

        Returns:
            x_traj: State trajectory, shape (N+1, n).
        """
        N = u_seq.shape[0]
        n = self.observation_dim

        x_traj = np.zeros((N + 1, n), dtype=self.dtype)
        x_traj[0] = x0.reshape(-1)

        x = x0.reshape(-1)
        for k in range(N):
            x = self._step_dynamics(x, u_seq[k])
            x_traj[k + 1] = x

        return x_traj

    def _rollout_cost_for_sequence(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray,
        ref_traj: np.ndarray
    ) -> float:
        """Rollout dynamics and compute total cost for a control sequence.

        对控制序列进行动力学推演并计算总代价。

        This is a convenience method that combines _rollout_trajectory and
        _compute_trajectory_cost.

        Args:
            x0: Initial state, shape (n,).
            u_seq: Control sequence, shape (N, m).
            ref_traj: Reference trajectory, shape (N, d).

        Returns:
            total_cost: Total trajectory cost.
        """
        x_traj = self._rollout_trajectory(x0, u_seq)
        return self._compute_trajectory_cost(x_traj, u_seq, ref_traj)

    # ==================== Abstract Methods ====================

    @abstractmethod
    def policy(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        info: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """Compute control action using MPC.

        使用 MPC 计算控制动作。

        This method must be implemented by all subclasses. The target parameter
        can be a single point or a trajectory (see _normalize_target_trajectory).

        Args:
            observation: Current state observation, shape (n,).
            target: Target reference. Supported shapes:
                - Single point: (d,) where d = n (state) or p (output)
                - N-step trajectory: (N, d)
                - (N+1)-step trajectory: (N+1, d)
            info: Optional extra information dict. Common keys:
                - 'y_ref': Output reference when different from state reference
                - 'u_prev': Previous control input (for rate constraints)

        Returns:
            action: Control action to apply, shape (m,).
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset controller internal state.

        重置控制器内部状态。

        This method should reset any internal state such as:
        - Previous control input
        - Warm-start variables
        - Sampling distributions
        """
        pass

    # ==================== Utility Properties ====================

    @property
    def horizon(self) -> int:
        """Get prediction horizon (alias for N)."""
        return self.N

    @property
    def control_horizon(self) -> int:
        """Get control horizon (alias for M)."""
        return self.M

    @property
    def target_dim(self) -> int:
        """Get target dimension (p if output tracking, otherwise n)."""
        return self.output_dim if self.use_output_tracking else self.observation_dim

    def get_mpc_info(self) -> Dict[str, Any]:
        """Get MPC controller configuration summary.

        获取 MPC 控制器配置摘要。

        Returns:
            info: Dictionary with MPC configuration details.
        """
        return {
            'name': self.name,
            'horizon': self.N,
            'control_horizon': self.M,
            'observation_dim': self.observation_dim,
            'action_dim': self.action_dim,
            'output_dim': self.output_dim,
            'use_output_tracking': self.use_output_tracking,
            'has_linear_dynamics': self.has_linear_dynamics,
            'has_predictor': self.predictor is not None,
            'Q_shape': self.Q.shape,
            'R_shape': self.R.shape,
            'Qf_shape': self.Qf.shape,
        }
