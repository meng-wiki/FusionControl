# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: xingleif@enn.cn
#
"""QP Solver Base Class and Factory.

QP 求解器基类与工厂 - 提供 MPC 问题的 QP 求解器抽象接口和工厂模式

This module provides the abstract interface and factory pattern for QP solvers
used in Model Predictive Control problems.

Supported Constraint Types:

    - Input bounds (implemented): `u_min <= u_k <= u_max`
    - Input rate bounds (implemented): `|u_k - u_{k-1}| <= du_max`
    - State bounds (interface reserved): `x_min <= x_k <= x_max`
    - Output bounds (interface reserved): `y_min <= y_k <= y_max`
    - Terminal constraint (interface reserved): `x_N ∈ X_f` or `||x_N - x_ref|| <= ε`

Constraint Implementation Status:

    +------------------+------+------+----------+
    | Constraint Type  | PGD  | OSQP | Quadprog |
    +==================+======+======+==========+
    | Input bounds     | ✓    | ✓    | ✓        |
    | Input rate       | ✓    | ✓    | ✓        |
    | State bounds     | -    | ○    | ○        |
    | Output bounds    | -    | ○    | ○        |
    | Terminal         | -    | ○    | -        |
    | Soft constraint  | -    | ○    | -        |
    +------------------+------+------+----------+

    ✓: Implemented, ○: Extendable, -: Not supported
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum, auto
import warnings
import numpy as np


class ConstraintType(Enum):
    """Enumeration of constraint types.

    约束类型枚举 - 定义 MPC 问题中支持的约束类型

    Attributes:
        INPUT_BOUNDS: Input amplitude bounds `u_min <= u <= u_max`.
        INPUT_RATE: Input rate bounds `|Δu| <= du_max`.
        STATE_BOUNDS: State bounds `x_min <= x <= x_max`.
        OUTPUT_BOUNDS: Output bounds `y_min <= y <= y_max`.
        TERMINAL: Terminal constraint `x_N ∈ X_f`.
        SOFT_STATE: Soft state constraint with slack variables.
        SOFT_OUTPUT: Soft output constraint with slack variables.
    """
    INPUT_BOUNDS = auto()
    INPUT_RATE = auto()
    STATE_BOUNDS = auto()
    OUTPUT_BOUNDS = auto()
    TERMINAL = auto()
    SOFT_STATE = auto()
    SOFT_OUTPUT = auto()


@dataclass
class QPConfig:
    """QP Solver Configuration.

    QP 求解器配置 - MPC QP 问题的完整配置，包含系统模型、代价权重、约束和求解器参数

    System Model (Discrete-time Linear System):
        State equation: `x_{k+1} = A * x_k + B * u_k`

        Output equation: `y_k = C * x_k + D * u_k`

    Cost Function:
        The objective function to minimize:

        `J = Σ_{k=0}^{N-1} [(x_k - x_ref)' * Q * (x_k - x_ref)`
        `    + (y_k - y_ref)' * Qy * (y_k - y_ref)`
        `    + u_k' * R * u_k]`
        `    + (x_N - x_ref)' * Qf * (x_N - x_ref)`

    Constraints:
        Implemented:
            - `u_min <= u <= u_max`
            - `|Δu| <= du_max`

        Interface reserved:
            - `x_min <= x <= x_max`
            - `y_min <= y <= y_max`

    Attributes:
        A: State transition matrix, shape (n, n).
        B: Input matrix, shape (n, m).
        C: Output matrix, shape (p, n). Defaults to identity matrix.
        D: Feedthrough matrix, shape (p, m). Defaults to zero matrix.
        Q: State cost weight matrix, shape (n, n).
        R: Input cost weight matrix, shape (m, m).
        Qy: Output cost weight matrix, shape (p, p).
        Qf: Terminal cost weight matrix, shape (n, n).
        N: Prediction horizon.
        M: Control horizon.
        u_max: Input upper bounds, shape (m,). Implemented.
        u_min: Input lower bounds, shape (m,). Implemented.
        du_max: Input rate bounds, shape (m,). Implemented.
        x_max: State upper bounds, shape (n,). Interface reserved.
        x_min: State lower bounds, shape (n,). Interface reserved.
        y_max: Output upper bounds, shape (p,). Interface reserved.
        y_min: Output lower bounds, shape (p,). Interface reserved.
        terminal_constraint: Terminal constraint config. Interface reserved.
        soft_constraints: Soft constraint config. Interface reserved.
        max_iter: Maximum iterations for iterative solvers.
        alpha: Step size for gradient-based solvers.
        tol: Convergence tolerance.
        warm_start: Whether to use warm start.
        dtype: Data type for numerical computation.
    """
    # System matrices (discrete-time)
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray = None
    D: np.ndarray = None

    # Cost weights
    Q: np.ndarray = None
    R: np.ndarray = None
    Qy: np.ndarray = None
    Qf: np.ndarray = None

    # Horizon parameters
    N: int = 20
    M: int = 5

    # ============ Input constraints (implemented) ============
    u_max: np.ndarray = None
    u_min: np.ndarray = None
    du_max: np.ndarray = None

    # ============ State constraints (interface reserved) ============
    x_max: np.ndarray = None
    x_min: np.ndarray = None

    # ============ Output constraints (interface reserved) ============
    y_max: np.ndarray = None
    y_min: np.ndarray = None

    # ============ Terminal constraint (interface reserved) ============
    terminal_constraint: Dict[str, Any] = None
    # Example: {'type': 'ball', 'radius': 0.1} or {'type': 'set', 'vertices': [...]}

    # ============ Soft constraints (interface reserved) ============
    soft_constraints: Dict[str, Any] = None
    # Example: {'state': {'weight': 1000, 'slack_var': True}, 'output': {...}}

    # PGD solver parameters
    max_iter: int = 20
    alpha: float = 2e-4
    tol: float = 1e-6

    # OSQP solver parameters
    osqp_max_iter: int = 1000      # OSQP maximum iterations (default 1000)
    osqp_eps_abs: float = 1e-4    # OSQP absolute tolerance
    osqp_eps_rel: float = 1e-4    # OSQP relative tolerance
    osqp_polish: bool = True      # OSQP solution polishing
    osqp_verbose: bool = False    # OSQP verbose output

    # Warm start
    warm_start: bool = True

    # Data type
    dtype: type = np.float64

    def __post_init__(self):
        """Validate and normalize configuration.

        验证并规范化配置 - 设置默认值并转换数据类型
        """
        n = self.A.shape[0]
        m = self.B.shape[1]

        # Default C to identity matrix
        if self.C is None:
            self.C = np.eye(n, dtype=self.dtype)
        p = self.C.shape[0]

        # Default D to zero matrix
        if self.D is None:
            self.D = np.zeros((p, m), dtype=self.dtype)

        # Default cost weights
        if self.Q is None:
            self.Q = np.eye(n, dtype=self.dtype)
        if self.R is None:
            self.R = np.eye(m, dtype=self.dtype) * 0.01
        if self.Qf is None:
            self.Qf = self.Q.copy()
        if self.Qy is None:
            self.Qy = np.eye(p, dtype=self.dtype)

        # Default input constraints
        if self.u_max is None:
            self.u_max = np.full(m, np.inf, dtype=self.dtype)
        if self.u_min is None:
            self.u_min = -self.u_max
        if self.du_max is None:
            self.du_max = np.full(m, np.inf, dtype=self.dtype)

        # Default state constraints (not implemented)
        if self.x_max is None:
            self.x_max = np.full(n, np.inf, dtype=self.dtype)
        if self.x_min is None:
            self.x_min = np.full(n, -np.inf, dtype=self.dtype)

        # Default output constraints (not implemented)
        if self.y_max is None:
            self.y_max = np.full(p, np.inf, dtype=self.dtype)
        if self.y_min is None:
            self.y_min = np.full(p, -np.inf, dtype=self.dtype)

        # Type conversion
        self.A = np.asarray(self.A, dtype=self.dtype)
        self.B = np.asarray(self.B, dtype=self.dtype)
        self.C = np.asarray(self.C, dtype=self.dtype)
        self.D = np.asarray(self.D, dtype=self.dtype)
        self.Q = np.asarray(self.Q, dtype=self.dtype)
        self.R = np.asarray(self.R, dtype=self.dtype)
        self.Qf = np.asarray(self.Qf, dtype=self.dtype)
        self.Qy = np.asarray(self.Qy, dtype=self.dtype)
        self.u_max = np.asarray(self.u_max, dtype=self.dtype).flatten()
        self.u_min = np.asarray(self.u_min, dtype=self.dtype).flatten()
        self.du_max = np.asarray(self.du_max, dtype=self.dtype).flatten()
        self.x_max = np.asarray(self.x_max, dtype=self.dtype).flatten()
        self.x_min = np.asarray(self.x_min, dtype=self.dtype).flatten()
        self.y_max = np.asarray(self.y_max, dtype=self.dtype).flatten()
        self.y_min = np.asarray(self.y_min, dtype=self.dtype).flatten()

    @property
    def n_states(self) -> int:
        """Get state dimension n.

        获取状态维度 n
        """
        return self.A.shape[0]

    @property
    def n_inputs(self) -> int:
        """Get input dimension m.

        获取输入维度 m
        """
        return self.B.shape[1]

    @property
    def n_outputs(self) -> int:
        """Get output dimension p.

        获取输出维度 p
        """
        return self.C.shape[0]

    def has_input_constraints(self) -> bool:
        """Check if input constraints are active.

        检查是否有输入约束

        Returns:
            True if any input bound is finite.
        """
        return not (np.all(np.isinf(self.u_max)) and np.all(np.isinf(self.u_min)))

    def has_rate_constraints(self) -> bool:
        """Check if rate constraints are active.

        检查是否有变化率约束

        Returns:
            True if any rate bound is finite.
        """
        return not np.all(np.isinf(self.du_max))

    def has_state_constraints(self) -> bool:
        """Check if state constraints are specified (not implemented).

        检查是否有状态约束（暂不实现）

        Returns:
            True if any state bound is finite.
        """
        return not (np.all(np.isinf(self.x_max)) and np.all(np.isinf(self.x_min)))

    def has_output_constraints(self) -> bool:
        """Check if output constraints are specified (not implemented).

        检查是否有输出约束（暂不实现）

        Returns:
            True if any output bound is finite.
        """
        return not (np.all(np.isinf(self.y_max)) and np.all(np.isinf(self.y_min)))

    def has_terminal_constraint(self) -> bool:
        """Check if terminal constraint is specified (not implemented).

        检查是否有终端约束（暂不实现）

        Returns:
            True if terminal constraint config is provided.
        """
        return self.terminal_constraint is not None

    def has_soft_constraints(self) -> bool:
        """Check if soft constraints are specified (not implemented).

        检查是否有软约束（暂不实现）

        Returns:
            True if soft constraint config is provided.
        """
        return self.soft_constraints is not None

    def get_active_constraints(self) -> List[ConstraintType]:
        """Get list of active constraint types.

        获取活跃的约束类型列表

        Returns:
            List of ConstraintType enums for all active constraints.
        """
        active = []
        if self.has_input_constraints():
            active.append(ConstraintType.INPUT_BOUNDS)
        if self.has_rate_constraints():
            active.append(ConstraintType.INPUT_RATE)
        if self.has_state_constraints():
            active.append(ConstraintType.STATE_BOUNDS)
        if self.has_output_constraints():
            active.append(ConstraintType.OUTPUT_BOUNDS)
        if self.has_terminal_constraint():
            active.append(ConstraintType.TERMINAL)
        if self.has_soft_constraints():
            if self.soft_constraints.get('state'):
                active.append(ConstraintType.SOFT_STATE)
            if self.soft_constraints.get('output'):
                active.append(ConstraintType.SOFT_OUTPUT)
        return active


class QPSolverBase(ABC):
    """Abstract base class for QP solvers.

    QP 求解器抽象基类 - 定义 MPC 形式的二次规划问题求解接口

    Solves the MPC QP problem:

        Objective:
            `min Σ (x_k - x_ref)' * Q * (x_k - x_ref)`
            `    + (y_k - y_ref)' * Qy * (y_k - y_ref)`
            `    + u_k' * R * u_k`

        Subject to:
            `x_{k+1} = A * x_k + B * u_k`
            `y_k = C * x_k + D * u_k`
            `u_min <= u_k <= u_max` (implemented)
            `|u_k - u_{k-1}| <= du_max` (implemented)
            `x_min <= x_k <= x_max` (interface reserved)
            `y_min <= y_k <= y_max` (interface reserved)

    Subclass Implementation Notes:
        - Must implement `solve()` and `reset()` methods
        - Optionally override `SUPPORTED_CONSTRAINTS` to declare supported constraint types
        - Optionally override `supports_constraint()` to check specific constraint support

    Attributes:
        SUPPORTED_CONSTRAINTS: List of constraint types supported by the solver.
        config: QP configuration object.
        n: State dimension.
        m: Input dimension.
        p: Output dimension.
        N: Prediction horizon.
        M: Control horizon.
    """

    SUPPORTED_CONSTRAINTS: List[ConstraintType] = [
        ConstraintType.INPUT_BOUNDS,
        ConstraintType.INPUT_RATE,
    ]

    def __init__(self, config: QPConfig):
        """Initialize QP solver.

        初始化 QP 求解器

        Args:
            config: QP solver configuration.
        """
        self.config = config
        self.n = config.n_states
        self.m = config.n_inputs
        self.p = config.n_outputs
        self.N = config.N
        self.M = config.M

        # Check and warn about unsupported constraints
        self._check_unsupported_constraints()

    def _check_unsupported_constraints(self) -> None:
        """Check and warn about unsupported constraints.

        检查并警告不支持的约束
        """
        active = self.config.get_active_constraints()
        for constraint in active:
            if constraint not in self.SUPPORTED_CONSTRAINTS:
                warnings.warn(
                    f"{self.__class__.__name__} does not support {constraint.name} constraint. "
                    f"This constraint will be ignored."
                )

    @abstractmethod
    def solve(self,
              x0: np.ndarray,
              x_ref: np.ndarray,
              u_prev: np.ndarray,
              y_ref: np.ndarray = None) -> np.ndarray:
        """Solve the MPC QP problem.

        求解 MPC QP 问题

        Args:
            x0: Current state, shape (n,).
            x_ref: State reference, shape (n,) or (N+1, n).
            u_prev: Previous control input, shape (m,).
            y_ref: Output reference, shape (p,) or (N+1, p). Optional.

        Returns:
            Control sequence, shape (M, m).
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset solver state (clear warm start cache, etc.).

        重置求解器状态（清除热启动缓存等）
        """
        pass

    def get_first_control(self,
                          x0: np.ndarray,
                          x_ref: np.ndarray,
                          u_prev: np.ndarray,
                          y_ref: np.ndarray = None) -> np.ndarray:
        """Solve and return the first control input (convenience method).

        求解并返回第一个控制量（便捷方法）

        Args:
            x0: Current state, shape (n,).
            x_ref: State reference, shape (n,).
            u_prev: Previous control input, shape (m,).
            y_ref: Output reference, shape (p,). Optional.

        Returns:
            Control input, shape (m,).
        """
        u_seq = self.solve(x0, x_ref, u_prev, y_ref)
        return u_seq[0]

    @classmethod
    def get_supported_constraints(cls) -> List[ConstraintType]:
        """Get list of constraint types supported by this solver.

        获取求解器支持的约束类型列表

        Returns:
            List of supported ConstraintType enums.
        """
        return cls.SUPPORTED_CONSTRAINTS.copy()

    @classmethod
    def supports_constraint(cls, constraint: ConstraintType) -> bool:
        """Check if the solver supports a specific constraint type.

        检查求解器是否支持特定约束类型

        Args:
            constraint: Constraint type to check.

        Returns:
            True if the constraint is supported.
        """
        return constraint in cls.SUPPORTED_CONSTRAINTS

    def get_solver_info(self) -> Dict[str, Any]:
        """Get solver information summary.

        获取求解器信息摘要

        Returns:
            Dictionary containing solver configuration and capabilities.
        """
        return {
            'name': self.__class__.__name__,
            'n_states': self.n,
            'n_inputs': self.m,
            'n_outputs': self.p,
            'prediction_horizon': self.N,
            'control_horizon': self.M,
            'supported_constraints': [c.name for c in self.SUPPORTED_CONSTRAINTS],
            'active_constraints': [c.name for c in self.config.get_active_constraints()],
        }


class QPSolverFactory:
    """QP Solver Factory.

    QP 求解器工厂 - 提供求解器的注册、创建和查询功能

    This factory provides registration, creation, and query functionality for QP solvers.

    Example:
        Create a solver::

            solver = QPSolverFactory.create('pgd', config)

        Query available solvers::

            available = QPSolverFactory.available()

        Query solver constraint support::

            constraints = QPSolverFactory.get_solver_constraints('osqp')

    Attributes:
        _registry: Dictionary mapping solver names to solver classes.
    """

    _registry: Dict[str, type] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a solver class.

        注册求解器的装饰器

        Args:
            name: Solver name for registration.

        Returns:
            Decorator function.

        Example:

            .. code-block:: python
                
                @QPSolverFactory.register('my_solver')
                class MySolver(QPSolverBase):
                    ...

        """
        def decorator(solver_cls: type):
            cls._registry[name] = solver_cls
            return solver_cls
        return decorator

    @classmethod
    def create(cls, name: str, config: QPConfig) -> QPSolverBase:
        """Create a solver instance.

        创建求解器实例

        Args:
            name: Solver name ('pgd', 'osqp', 'quadprog').
            config: QP configuration.

        Returns:
            QPSolverBase instance.

        Raises:
            ValueError: If solver name is not registered.
        """
        if name not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"Unknown solver '{name}'. Available: {available}")
        return cls._registry[name](config)

    @classmethod
    def available(cls) -> List[str]:
        """Get list of available solver names.

        返回可用求解器列表

        Returns:
            List of registered solver names.
        """
        return list(cls._registry.keys())

    @classmethod
    def is_available(cls, name: str) -> bool:
        """Check if a solver is available.

        检查求解器是否可用

        Args:
            name: Solver name to check.

        Returns:
            True if the solver is registered.
        """
        return name in cls._registry

    @classmethod
    def get_solver_constraints(cls, name: str) -> List[ConstraintType]:
        """Get constraint types supported by a specific solver.

        获取指定求解器支持的约束类型

        Args:
            name: Solver name.

        Returns:
            List of supported ConstraintType enums.

        Raises:
            ValueError: If solver name is not registered.
        """
        if name not in cls._registry:
            raise ValueError(f"Unknown solver '{name}'")
        return cls._registry[name].SUPPORTED_CONSTRAINTS.copy()

    @classmethod
    def find_solvers_supporting(cls, constraint: ConstraintType) -> List[str]:
        """Find all solvers that support a specific constraint type.

        查找支持特定约束类型的所有求解器

        Args:
            constraint: Constraint type to search for.

        Returns:
            List of solver names that support the constraint.
        """
        result = []
        for name, solver_cls in cls._registry.items():
            if constraint in solver_cls.SUPPORTED_CONSTRAINTS:
                result.append(name)
        return result

    @classmethod
    def get_solver_info(cls) -> Dict[str, Dict[str, Any]]:
        """Get information summary for all registered solvers.

        获取所有求解器的信息摘要

        Returns:
            Dictionary mapping solver names to their info dictionaries.
        """
        info = {}
        for name, solver_cls in cls._registry.items():
            info[name] = {
                'class': solver_cls.__name__,
                'supported_constraints': [c.name for c in solver_cls.SUPPORTED_CONSTRAINTS],
            }
        return info
