# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2025/11/30
# @maintainer: liutianyuan@enn.cn
#
"""Unit System implementation.

单元系统实现
=============

A unified system wrapper that integrates DataLoader, Controller, and Simulator
for training, verification, testing, and deployment.

一个统一的系统包装器，集成了 DataLoader、Controller 和 Simulator，
用于训练、验证、测试和部署。
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Callable, Type
from collections import defaultdict
from dataclasses import dataclass, field, asdict
import numpy as np

from ..core.datatypes import TaskResult, TaskConfig, ComponentStatus
from ..loader._base import DataLoader
from ..loader.rfm_loader import RfmLoader
from ..controller.base_controller import BaseController
from ..controller.mpc.base_mpc import BaseMPC
from ..simulator.base_simulator import UniversalSimulator
from ..visualizer.control_visual import ControlVisualizer
from ..utils.logger import init_logger
from ..utils.common import get_time_str, default
from ..tools.metrics import calculate_comprehensive_metrics
from ..system._base import SystemBase

# Optional imports for tuning/training to avoid hard dependencies if not used
try:
    import optuna
except ImportError:
    optuna = None

@dataclass
class UnitSystemConfig:
    """Configuration for UnitSystem.

    UnitSystem 配置类

    Attributes:
        save_path: Path to save results. Defaults to "results".
        plot_results: Whether to plot results. Defaults to True.
        save_results: Whether to save results. Defaults to True.
        dt: Default time step. Defaults to 0.001.
        action_operators: List of action operator configurations.
        observation_operators: List of observation operator configurations.
    """
    save_path: str = "results"
    plot_results: bool = True
    save_results: bool = True
    dt: float = 0.001  # Default time step
    action_operators: List[Dict[str, Any]] = field(default_factory=list)
    observation_operators: List[Dict[str, Any]] = field(default_factory=list)

class UnitSystem(SystemBase):
    """A cohesive unit integrating a DataLoader, a Controller, and a Simulator.

    单元系统 - 集成 DataLoader、Controller 和 Simulator 的内聚单元

    Features:
        1. Integrity Check: Validates dimensions between controller and simulator.
        2. Train/Tune: Interface for PID/MPC tuning (Optuna) and RL training.
        3. Sim-Verify: Open-loop verification of controller and simulator against data.
        4. Open-Loop: Open-loop test of controller and simulator against data.
        5. Closed-Loop: Standard simulation loop.
        6. Deploy: Real-time inference using RfmLoader.

    特性：
        1. 完整性检查：验证控制器和仿真器之间的维度。
        2. 训练/调优：PID/MPC 调优 (Optuna) 和 RL 训练的接口。
        3. 仿真验证：针对数据对控制器和仿真器进行开环验证。
        4. 开环测试：针对数据对控制器和仿真器进行开环测试。
        5. 闭环测试：标准仿真循环。
        6. 模型部署：使用 RfmLoader 进行实时推理。

    """

    def __init__(
        self,
        name: str,
        controller: Optional[BaseController] = None,
        simulator: Optional[UniversalSimulator] = None,
        loader: Optional[DataLoader] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the UnitSystem.

        初始化单元系统

        Args:
            name: System name.
            controller: Controller instance.
            simulator: Simulator instance.
            loader: DataLoader instance.
            config: Configuration dictionary.
        """
        super().__init__(name, config)
        self.logger = init_logger(f"UnitSystem.{name}")
        
        self.controller = controller
        self.simulator = simulator
        self.loader = loader
        
        # Load config
        self.sys_config = UnitSystemConfig(**(config if config else {}))
        self.visualizer = ControlVisualizer(save_dir=self.sys_config.save_path)
        
        # Validate components if provided
        self.check_integrity()

    def check_integrity(self):
        """Checks compatibility between Controller and Simulator.

        检查控制器和仿真器之间的兼容性

        Validates that observation and action dimensions match between components.
        验证组件之间的观测和动作维度是否匹配。

        Raises:
            ValueError: If dimension mismatch is detected.
        """
        if self.controller and self.simulator:
            # Check Observation Dimensions
            if self.controller.observation_dim != self.simulator.observation_dim:
                msg = (f"Dimension Mismatch: Controller Obs ({self.controller.observation_dim}) "
                       f"!= Simulator Obs ({self.simulator.observation_dim})")
                self.logger.error(msg)
                raise ValueError(msg)
            
            # Check Action Dimensions
            if self.controller.action_dim != self.simulator.action_dim:
                msg = (f"Dimension Mismatch: Controller Action ({self.controller.action_dim}) "
                       f"!= Simulator Action ({self.simulator.action_dim})")
                self.logger.error(msg)
                raise ValueError(msg)
            
            self.logger.info("✅ Controller and Simulator dimensions match.")
        else:
            self.logger.info("🤖 System initialized with partial components.")

    # -------------------------------------------------------------------------
    # Abstract Method Implementations
    # -------------------------------------------------------------------------
    def reset(self):
        """Reset the system components.

        重置系统组件

        Resets the controller, simulator, loader, and history buffer.
        """
        if self.controller:
            self.controller.reset()
        if self.simulator:
            self.simulator.reset()
        if self.loader:
            self.loader.reset()
        
        self.reset_history()
        self.logger.info(f"System '{self.name}' reset.")


    def get_status(self) -> Dict[str, Any]:
        """Get current system status.

        获取当前系统状态

        Returns:
            Dictionary containing system status information.
        """
        return {
            "name": self.name,
            "status": self.status.value,
            "controller": self.controller.name if self.controller else None,
            "simulator": self.simulator.name if self.simulator else None,
            "config": asdict(self.sys_config)
        }

    # -------------------------------------------------------------------------
    # 2. Training / Tuning
    # -------------------------------------------------------------------------
    def tune_controller(self, 
             optimizer_cls: Union[str, Type] = 'optuna', 
             optimize_config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Tune controller parameters using an Optimizer (e.g. Optuna).

        使用优化器（如 Optuna）调优控制器参数

        # TODO: 目前功能不支持！！！

        Args:
            optimizer_cls: The Optimizer class or string identifier ('optuna').
            optimize_config: Configuration for optimization, including objective_fn,
                             param_space, n_trials, etc.
        
        Returns:
            Best parameters found.

        Raises:
            RuntimeError: If controller or simulator is missing.
        """

        
        if not self.controller or not self.simulator:
            raise RuntimeError("Controller and Simulator are required for tuning.")
            
        from ..tools.optimizer import get_optimizer
        
        optimizer = get_optimizer(optimizer_cls, self, optimize_config or {})
        best_params = optimizer.optimize()
        
        # Apply best params permanently
        if hasattr(self.controller, 'update_params'):
            self.controller.update_params(best_params)
        else:
            self.controller.config.update(best_params)
            
        self.logger.success("✅ Tuning Complete.")
            
        return best_params

    def train_controller(self, train_config: Dict[str, Any]) -> Dict[str, Any]:
        """Train an RL controller using RLTrainer.

        使用 RLTrainer 训练 RL 控制器

        Args:
            train_config: Training configuration, including backend ('sb3' or 'ray'),
                          timesteps, output directory, algorithm settings, etc.
                
        Returns:
            Dict containing training artifact with backend and policy_path.

        Raises:
            RuntimeError: If simulator is missing.
            ValueError: If unknown backend is specified.
        """
        if not self.simulator:
            raise RuntimeError("Simulator is required for training.")

        self.simulator.reset()
        self.reset_history()

        # TODO: 需要优化：针对强化学习问题，为避免训练神经网络的归一化问题，直接在pipeline中解决
        raw_simulator_action_operators = self.simulator.config.get('action_operators', [])
        raw_simulator_observation_operators = self.simulator.config.get('observation_operators', [])
        self.simulator.config['action_operators'] = self.sys_config.action_operators
        self.simulator.config['observation_operators'] = self.sys_config.observation_operators
        self.simulator._build_operator_pipelines()
        
        if train_config.get('backend', 'sb3') == 'sb3':
            from ..trainer.trainer_rl_sb3 import TrainerRLSB3
            trainer = TrainerRLSB3(name=f"{self.name}_sb3_trainer", config=train_config,
                                   algorithm=train_config.get('algorithm', 'PPO'), simulator=self.simulator)
            artifact = trainer.train(total_timesteps=train_config.get('total_timesteps', 10000))
        elif train_config.get('backend', 'sb3') == 'ray':
            from ..trainer.trainer_rl_ray import TrainerRLRay
            trainer = TrainerRLRay(name=f"{self.name}_ray_trainer", config=train_config,
                                   algorithm=train_config.get('algorithm', 'PPO'), simulator=self.simulator)
            artifact = trainer.train(total_timesteps=train_config.get('total_timesteps', 10000))
        else:
            raise ValueError(f"Unknown backend: {train_config.get('backend', 'sb3')}")
        

        # 恢复仿真器和历史数据的原始状态
        self.simulator.config['action_operators'] = raw_simulator_action_operators
        self.simulator.config['observation_operators'] = raw_simulator_observation_operators
        self.simulator._build_operator_pipelines()
        
        self.logger.success("✅ Training Complete!")
        self.logger.info(f"   Policy saved to: {artifact['save_dir']}")
        return artifact

    # -------------------------------------------------------------------------
    # 3. Simulator Verification (Precision)
    # -------------------------------------------------------------------------
    def run_sim_verify(self, 
                       loader: Optional[DataLoader] = None,
                       start_time: Optional[float] = None,
                       end_time: Optional[float] = None,
                       start_index: Optional[int] = None,
                       end_index: Optional[int] = None,
        ) -> TaskResult:
        """Verify simulator accuracy against data.

        根据数据验证仿真器精度

        Strategy:
        - Stream (Action, Next_Obs) from loader.
        - Feed Action to Simulator.
        - Compare Simulator(Action) vs Data(Next_Obs).

        策略：
        - 从 loader 流式读取 (Action, Next_Obs)。
        - 将 Action 输入 Simulator。
        - 比较 Simulator(Action) 与 Data(Next_Obs)。

        Args:
            loader: Data loader instance.
            start_time: Start time for verification.
            end_time: End time for verification.
            start_index: Start index for verification.
            end_index: End index for verification.

        Returns:
            TaskResult object containing verification metrics and plots.
        """
        t_total_start = time.perf_counter()
        
        loader = loader if loader else self.loader
        if not loader:
            raise ValueError("No loader provided for verification.")
        if not self.simulator:
            raise ValueError("No simulator provided.")

        # TODO: 需要优化：针对强化学习问题，为避免训练神经网络的归一化问题，直接在pipeline中解决
        self.simulator._build_operator_pipelines(
            action_operators=self.sys_config.action_operators, 
            observation_operators=self.sys_config.observation_operators)

        self.logger.info(f"🔬 Verifying Simulator '{self.simulator.name}' against data...")
        
        # Reset
        t_reset_start = time.perf_counter()
        self.simulator.reset()
        self.reset_history()
        loader.reset()
        t_reset = (time.perf_counter() - t_reset_start) * 1000
        self.logger.info(f"  ⏱️ Reset: {t_reset:.2f}ms")
        
        # Simulation loop
        t_loop_start = time.perf_counter()
        step_count = 0
        for t, data in loader.stream(start_time=start_time, end_time=end_time, start_index=start_index, end_index=end_index):
            action = data.get('action')
            obs_data = data.get('observation')
            
            if action is None:
                continue
                
            obs_sim, _, _, _, _ = self.simulator.step(action)
            
            self.record(
                obs_sim=obs_sim,
                actions=action,
                obs_data=obs_data if obs_data is not None else np.zeros_like(obs_sim),
                errors=(obs_sim - obs_data) if obs_data is not None else np.zeros_like(obs_sim)
            )
            step_count += 1
        
        # 恢复仿真器和历史数据的原始状态
        self.simulator._build_operator_pipelines()

        t_loop = (time.perf_counter() - t_loop_start) * 1000
        avg_step = t_loop / step_count if step_count > 0 else 0
        self.logger.info(f"  ⏱️ Simulation: {t_loop:.2f}ms ({step_count} steps, avg {avg_step:.3f}ms/step)")
        
        # Compile Results
        t_metrics_start = time.perf_counter()
        metrics = {}
        if len(self.history.get('obs_data', [])) > 0:
            errors = self.history['errors']
            mse = np.mean(errors**2)
            metrics['mse'] = mse
            self.logger.info(f"  📊 Simulator MSE: {mse:.6f}")
        t_metrics = (time.perf_counter() - t_metrics_start) * 1000
        self.logger.info(f"  ⏱️ Metrics: {t_metrics:.2f}ms")
        
        # Plot
        t_plot = 0
        if self.sys_config.plot_results and len(self.history.get('obs_data', [])) > 0:
            t_plot_start = time.perf_counter()
            self.visualizer.plot_tracking(
                observations=self.history['obs_sim'],
                targets=self.history['obs_data'],
                dt=self.sys_config.dt,
                channel_names=[f"Obs {i+1}" for i in range(self.simulator.observation_dim)],
                save_name=f"sim_verify_{get_time_str()}.png"
            )
            t_plot = (time.perf_counter() - t_plot_start) * 1000
            self.logger.info(f"  ⏱️ Plot: {t_plot:.2f}ms")

        t_total = (time.perf_counter() - t_total_start) * 1000
        self.logger.info(f"  ⏱️ Total: {t_total:.2f}ms")

        return TaskResult(
            task_name="Simulator Verification",
            dt=self.sys_config.dt,
            observations=self.history['obs_sim'],
            targets=self.history['obs_data'] if len(self.history.get('obs_data', [])) > 0 else None,
            errors=self.history['errors'] if len(self.history.get('errors', [])) > 0 else None,
            metrics=metrics,
            cost_time=t_total / 1000
        )

    # -------------------------------------------------------------------------
    # 4. Open Loop Test
    # -------------------------------------------------------------------------
    def run_open_loop(self, loader: Optional[DataLoader] = None, writer: Optional[Callable] = None) -> TaskResult:
        """Run open loop test.

        运行开环测试

        Strategy:
        - Stream (Obs, Action) from loader.
        - Feed Obs to Controller.
        - Compare Controller(Obs) vs Data(Action).

        策略：
        - 从 loader 流式读取 (Obs, Action)。
        - 将 Obs 输入 Controller。
        - 比较 Controller(Obs) 与 Data(Action)。

        Args:
            loader: Data loader instance.
            writer: Optional writer function.

        Returns:
            TaskResult object containing test results.
        """
        t_total_start = time.perf_counter()


        # TODO: 需要优化：针对强化学习问题，为避免训练神经网络的归一化问题，直接在pipeline中解决
        self.controller._build_operator_pipelines(
            action_operators=self.sys_config.action_operators, 
            observation_operators=self.sys_config.observation_operators)
        
        loader = loader if loader else self.loader
        if not loader:
            raise ValueError("No loader provided for open loop test.")
        
        self.logger.info(f"🔓 Running Open-Loop Test...")

        
        # Reset
        t_reset_start = time.perf_counter()
        self.controller.reset()
        loader.reset()
        self.reset_history()
        t_reset = (time.perf_counter() - t_reset_start) * 1000
        self.logger.info(f"  ⏱️ Reset: {t_reset:.2f}ms")
        
        # Loop
        t_loop_start = t_data_start = time.perf_counter()
        step_count = 0
        
        t_data_stats = []
        t_policy_stats = []
        t_record_stats = []

        for t, data in loader.stream():
            
            obs = data.get('observation')
            target_action = data.get('action')
            target_obs = data.get('target')
            
            t_data = (time.perf_counter() - t_data_start) * 1000
            
            if obs is None:
                continue

            # TODO: 需要根据实际任务设置目标
            target = target_obs if target_obs is not None else np.zeros_like(obs)
            
            t_policy_start = time.perf_counter()
            action_ctrl = self.controller.step(obs, target) 
            t_policy = (time.perf_counter() - t_policy_start) * 1000

            # rfm write
            if hasattr(loader, 'write'):
                loader.write(action_ctrl)
            
            t_record_start = time.perf_counter()
            # TODO: observation 可能为字典，格式需要统一处理
            obs_val = np.array(list(obs.values())) if isinstance(obs, dict) else obs
            self.record(
                action_ctrl=action_ctrl,
                observs=obs_val,
                action_data=target_action if target_action is not None else np.zeros_like(action_ctrl),
                targets=target_obs if target_obs is not None else np.zeros_like(obs_val),
                errors=(action_ctrl - target_action) if target_action is not None else np.zeros_like(action_ctrl)
            )
            t_record = (time.perf_counter() - t_record_start) * 1000
            
            step_count += 1
            t_data_start = time.perf_counter()
            
            t_data_stats.append(t_data)
            t_policy_stats.append(t_policy)
            t_record_stats.append(t_record)
            
            if step_count % 500 == 0:
                self.logger.info(f"  ⏱️ Step {step_count}: Stats over last 500 steps (Avg/Min/Max)")
                self.logger.info(f"     Data   : {np.mean(t_data_stats):.2f}/{np.min(t_data_stats):.2f}/{np.max(t_data_stats):.2f} ms")
                self.logger.info(f"     Policy : {np.mean(t_policy_stats):.2f}/{np.min(t_policy_stats):.2f}/{np.max(t_policy_stats):.2f} ms")
                self.logger.info(f"     Record : {np.mean(t_record_stats):.2f}/{np.min(t_record_stats):.2f}/{np.max(t_record_stats):.2f} ms")
                t_data_stats, t_policy_stats, t_record_stats = [], [], []

        # 恢复控制器和历史数据的原始状态
        self.controller._build_operator_pipelines()

        t_loop = (time.perf_counter() - t_loop_start) * 1000
        avg_step = t_loop / step_count if step_count > 0 else 0
        self.logger.info(f"  ⏱️ Loop: {t_loop:.2f}ms ({step_count} steps, avg {avg_step:.3f}ms/step)")

        # Compile Results
        t_metrics_start = time.perf_counter()
        metrics = {}
        if len(self.history.get('action_data', [])) > 0:
            errors = self.history['errors']
            mse = np.mean(errors**2)
            metrics['mse'] = mse
            self.logger.info(f"  📊 Controller Action MSE: {mse:.6f}")
        t_metrics = (time.perf_counter() - t_metrics_start) * 1000
        self.logger.info(f"  ⏱️ Metrics: {t_metrics:.2f}ms")

        # Plot
        t_plot = 0
        if self.sys_config.plot_results and len(self.history.get('action_data', [])) > 0:
            t_plot_start = time.perf_counter()
            self.visualizer.plot_signals_groups(
                series=self.history['action_ctrl'],
                observed=self.history['action_data'],
                dt=self.sys_config.dt,
                channel_names=[f"Action {i+1}" for i in range(self.controller.action_dim)],
                save_name=f"open_loop_{get_time_str()}.png",
                draw_error=True,
                fig_size=(10, 10),
            )
            self.visualizer.plot_tracking(
                observations=self.history['observs'],
                targets=self.history['targets'],
                dt=self.sys_config.dt,
                channel_names=[f"Obs {i+1}" for i in range(self.controller.observation_dim)],
                save_name=f"target_tracking_{get_time_str()}.png",
            )
            t_plot = (time.perf_counter() - t_plot_start) * 1000
            self.logger.info(f"  ⏱️ Plot: {t_plot:.2f}ms")
        
        t_total = (time.perf_counter() - t_total_start) * 1000
        self.logger.info(f"  ⏱️ Total: {t_total:.2f}ms")
            
        return TaskResult(
            task_name="Controller Verification",
            controller_name=self.controller.name,
            dt=self.sys_config.dt,
            actions=self.history['action_ctrl'],
            targets=self.history['action_data'] if len(self.history.get('action_data', [])) > 0 else None,
            errors=self.history['errors'] if len(self.history.get('errors', [])) > 0 else None,
            metrics=metrics,
            cost_time=t_total / 1000
        )

    # -------------------------------------------------------------------------
    # 5. Closed-Loop Test
    # -------------------------------------------------------------------------
    def run_closed_loop(self, 
                        max_steps: int = 1000, 
                        target_obs: Optional[np.ndarray] = None,
                        initial_obs: Optional[np.ndarray] = None,
                        plot: bool = True) -> TaskResult:
        """Run standard closed-loop simulation (Controller <-> Simulator).

        运行标准闭环仿真 (Controller <-> Simulator)

        Args:
            max_steps: Maximum number of steps.
            target_obs: Target observations trajectory.
            initial_obs: Initial observation state.
            plot: Whether to generate plots.

        Returns:
            TaskResult object containing simulation results.

        Raises:
            RuntimeError: If controller or simulator is missing.
            ValueError: If input types are invalid.
        """
        t_total_start = time.perf_counter()
        
        if not self.controller or not self.simulator:
            raise RuntimeError("Controller and Simulator required for closed-loop.")

        # TODO: 需要优化：针对强化学习问题，为避免训练神经网络的归一化问题，直接在pipeline中解决
        self.controller._build_operator_pipelines(
            action_operators=self.sys_config.action_operators, 
            observation_operators=self.sys_config.observation_operators)

        # TODO: 需要优化：process initial_obs
        if initial_obs is None:
            initial_obs = self.simulator.initial_state
        elif isinstance(initial_obs, Dict):
            initial_obs = np.array(list(initial_obs.values()))
        elif isinstance(initial_obs, np.ndarray) and initial_obs.ndim == 1:
            pass
        else:
            raise ValueError(f"Invalid initial_obs type: {type(initial_obs)}!")

        # TODO: 需要优化：align target_obs to max_steps
        target_obs = default(target_obs, np.zeros_like(initial_obs))

        if isinstance(target_obs, Dict):
            target_obs = [np.array(list(target_obs.values()))] * max_steps
        elif isinstance(target_obs, np.ndarray) and target_obs.ndim == 1:
            target_obs = [target_obs] * max_steps
        elif isinstance(target_obs, (list, tuple, np.ndarray)) and len(target_obs) == max_steps:
            pass
        else:
            raise ValueError(f"Invalid target_obs type: {type(target_obs)} or size!")


        self.logger.info(f"🔄 Starting Closed-Loop Test ({max_steps} steps)...")
        
        # Reset
        t_reset_start = time.perf_counter()
        self.controller.reset()
        initial_obs, _ = self.simulator.reset(initial_state=initial_obs)
        self.reset_history()
        t_reset = (time.perf_counter() - t_reset_start) * 1000
        self.logger.info(f"  ⏱️ Reset: {t_reset:.2f}ms")
        

        # Simulation loop
        obs = initial_obs
        t_loop_start = time.perf_counter()
        step_count = 0
        for step in range(max_steps):
            
            # MPC 控制器需要传入未来轨迹，其他控制器只需要当前目标
            if isinstance(self.controller, BaseMPC):
                # 传入从当前步到最后的目标轨迹 (N-step trajectory)
                target_trajectory = target_obs[step:]
                action = self.controller.step(obs, target_trajectory)
            else:
                action = self.controller.step(obs, target_obs[step])
            
            next_obs, reward, term, trunc, info = self.simulator.step(action)
            
            self.record(
                observs=obs,
                actions=action,
                rewards=reward,
                targets=target_obs[step],  # 记录当前步的目标
                info=info
            )
            
            obs = next_obs
            step_count += 1
            
            if term or trunc:
                break
        
        # 恢复仿真器和历史数据的原始状态
        self.controller._build_operator_pipelines()

        t_loop = (time.perf_counter() - t_loop_start) * 1000
        avg_step = t_loop / step_count if step_count > 0 else 0
        self.logger.info(f"  ⏱️ Simulation: {t_loop:.2f}ms ({step_count} steps, avg {avg_step:.3f}ms/step)")
                
        dt = self.sys_config.dt
            
        # Metrics
        t_metrics_start = time.perf_counter()
        metrics = calculate_comprehensive_metrics(
            observations=self.history['observs'],
            targets=self.history['targets'],
            actions=self.history['actions'],
            dt=dt
        )
        t_metrics = (time.perf_counter() - t_metrics_start) * 1000
        self.logger.info(f"  ⏱️ Metrics: {t_metrics:.2f}ms")
        
        t_total = (time.perf_counter() - t_total_start) * 1000
        
        task_result = TaskResult(
            task_name="Closed Loop Test",
            controller_name=self.controller.name,
            dt=dt,
            observations=self.history['observs'],
            actions=self.history['actions'],
            rewards=self.history['rewards'],
            targets=self.history['targets'],
            info=self.history['info'],
            metrics=metrics,
            cost_time=t_total / 1000
        )
        
        # Plot
        t_plot = 0
        if plot and self.sys_config.plot_results:
            t_plot_start = time.perf_counter()
            self.visualizer.plot_task_result(
                task_result, 
                save_name_prefix=f"closed_loop_{get_time_str()}"
            )
            t_plot = (time.perf_counter() - t_plot_start) * 1000
            self.logger.info(f"  ⏱️ Plot: {t_plot:.2f}ms")
        
        self.logger.info(f"  ⏱️ Total: {t_total:.2f}ms")
            
        return task_result

    # -------------------------------------------------------------------------
    # 6. Deployment: Model Export and FTP Transfer
    # -------------------------------------------------------------------------
    def prepare_deployment(self, 
                           exp_name: str,
                           export_formats: List[str] = ["onnx", "trt"],
                           ftp_remote_path: Optional[str] = None,
                           ftp_config: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        """Prepare controller model for deployment.

        准备控制器模型用于部署

        Exports model to specified formats (onnx, trt) and optionally uploads to FTP.

        Args:
            exp_name: Experiment name.
            export_formats: List of formats to export. Defaults to ["onnx", "trt"].
            ftp_remote_path: Remote path for FTP upload. If None, upload is skipped.
            ftp_config: FTP connection configuration.
            
        Returns:
            Dictionary mapping format/status to file paths.

        Raises:
            RuntimeError: If controller is missing.
            ValueError: If controller model path is invalid.
            
        Example:
            >>> result = system.prepare_deployment(
            ...     exp_name="RZIP_exp",
            ...     export_formats=["onnx", "trt"],
            ...     ftp_remote_path="/incoming/models"
            ... )
        """

        if not self.controller:
            raise RuntimeError("No controller to prepare for deployment.")
        
        model_path = self.controller.config.get('model_path')
        if not model_path:
            raise ValueError("Controller does not have a valid model_path.")
        
        export_dir = Path(model_path).parent if Path(model_path).is_file() else Path(model_path)
        self.logger.info(f"📦 Preparing deployment: {exp_name} | Model: {model_path}")
        
        # Check existing files, export missing ones
        ext_map = {"onnx": ".onnx", "trt": ".engine"}
        results = {fmt: str(f) for fmt in export_formats if not (f := export_dir / f"policy{ext_map.get(fmt, '.onnx')}").exists()}
        need_export = [fmt for fmt in export_formats if fmt in results]
        
        if need_export and hasattr(self.controller, 'export_policy'):
            results.update(self.controller.export_policy(str(export_dir), "policy", need_export))
        
        # Upload to FTP if remote path is specified
        # if ftp_remote_path and results:
        #     from ..tools.model2ftp import upload_files_to_ftp
        #     results["remote_paths"] = upload_files_to_ftp(results, ftp_remote_path, **ftp_config)
        #     self.logger.info(f"   ✅ Uploaded to FTP: {results['remote_paths']}")
        
        self.logger.info(f"✅ Deployment preparation complete")
        return results

    # -------------------------------------------------------------------------
    # 7. Scalability Helpers
    # -------------------------------------------------------------------------
    def get_config(self) -> Dict[str, Any]:
        """Get system configuration.

        获取系统配置

        Returns:
            Dictionary containing system name, component names, and config dict.
        """
        return {
            "name": self.name,
            "controller": self.controller.name if self.controller else None,
            "simulator": self.simulator.name if self.simulator else None,
            "config": self.sys_config.__dict__
        }
