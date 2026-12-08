# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: shiguoyang@enn.cn
#
"""Ray RLlib trainer for FusionControl framework.

Ray RLlib训练器模块 - 基于Ray RLlib的分布式强化学习训练器

This module provides a distributed reinforcement learning trainer implementation
using Ray RLlib library. It supports high-performance parallel training with
multiple workers and advanced RL algorithms, offering superior scalability
compared to single-machine trainers.

本模块提供基于Ray RLlib库的分布式强化学习训练器实现。支持多工作节点的高性能
并行训练和先进的强化学习算法，相比单机训练器提供更好的可扩展性。

Supported Algorithms:
    - PPO (Proximal Policy Optimization)
    - SAC (Soft Actor-Critic)
    - DQN (Deep Q-Network)
    - APPO (Asynchronous PPO)
    - IMPALA (Importance Weighted Actor-Learner Architecture)
    - BC (Behavior Cloning)
    - CQL (Conservative Q-Learning)
    - MARWIL (Monotonic Advantage Re-Weighted Imitation Learning)

Key Features:
    - Distributed training with multiple parallel workers
    - Advanced RL algorithms with RLlib's new API stack
    - Integration with Ray Tune for hyperparameter optimization
    - WandB logging for experiment tracking
    - Automatic checkpointing and model versioning
    - Support for custom environments and policies

Example:
    Basic usage with PPO::

        from fusion_control.trainer import TrainerRLRay
        from ray.rllib.algorithms.ppo import PPOConfig
        
        # Configure trainer
        config = {
            'algorithm': 'PPO',
            'env_name': 'MyEnv-v0',
            'run': {
                'stop_iters': 100,
                'storage_path': './results',
                'metric': 'episode_reward_mean',
                'mode': 'max'
            },
            'training': {
                'num_workers': 8,
                'train_batch_size': 4000,
                'lr': 3e-4
            },
            'checkpoints': {
                'checkpoint_frequency': 10,
                'num_to_keep': 3
            }
        }
        
        # Create and train
        trainer = TrainerRLRay(
            name='ppo_distributed',
            simulator=my_env,
            algorithm='PPO',
            config=config
        )
        
        results = trainer.train()
        best_checkpoint = trainer.best_checkpoint_path
"""

from __future__ import annotations

from typing import Dict, Any, Optional, Callable, Type, List, Union
from pathlib import Path
import os
import numpy as np
import gymnasium as gym
import shutil
import ray
import wandb

from ray import tune, air
from ray.air import CheckpointConfig
from ray.tune import CLIReporter
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.tune.registry import register_env
from ray.rllib.algorithms.appo import APPOConfig
from ray.rllib.algorithms.bc import BCConfig
from ray.rllib.algorithms.cql import CQLConfig
from ray.rllib.algorithms.impala import IMPALAConfig
from ray.rllib.algorithms.marwil import MARWILConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.sac import SACConfig
try:
    from ray.air.integrations.wandb import WandbLoggerCallback  # type: ignore
except Exception:  # pragma: no cover
    WandbLoggerCallback = None  # type: ignore

from ._base import TrainerBase

def _env_worker_index(env_config: Any) -> int:
    """RLlib 只在训练分支里给 EnvContext 填 worker_index。评估分支没有这个属性。"""
    value = getattr(env_config, "worker_index", None)
    if value is None and isinstance(env_config, dict):
        value = env_config.get("worker_index")
    if value is None:
        return 0
    return int(value)


RAY_FORWARD_PREFIXES = ("DINA_", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def ray_forward_env(environ) -> Dict[str, str]:
    """Environment variables forwarded to Ray workers on other nodes."""
    return {key: str(value) for key, value in environ.items()
            if key.startswith(RAY_FORWARD_PREFIXES)}


def assign_engine_port(
    engine_cfg: Dict[str, Any],
    env_config: Any,
    *,
    socket_enabled: bool,
    port_key: str,
    base_port: int,
    evaluation_port: Optional[int],
    num_env_runners: int,
    endpoints: Optional[list] = None,
    evaluation_endpoint: Optional[Any] = None,
    host_key: str = "host",
) -> int:
    """给本 worker 的 plant 端口赋值。评估和环境名都不依赖训练分支才有的变量。

    endpoints 是 (host, port) 列表时，第 i 个训练 worker 连 endpoints[(i-1) % n]，
    plant 可以在任意节点上；否则沿用本机 base_port 连续端口。
    """
    worker_index = _env_worker_index(env_config)
    if socket_enabled:
        if env_config.get("port_override"):
            engine_cfg[port_key] = int(env_config["port_override"])
            if env_config.get("host_override"):
                engine_cfg[host_key] = str(env_config["host_override"])
        elif env_config.get("is_evaluation") and evaluation_endpoint:
            host, port = evaluation_endpoint
            engine_cfg[host_key] = str(host)
            engine_cfg[port_key] = int(port)
        elif env_config.get("is_evaluation") and evaluation_port:
            engine_cfg[port_key] = int(evaluation_port)
        elif endpoints:
            host, port = endpoints[(worker_index - 1) % len(endpoints)]
            engine_cfg[host_key] = str(host)
            engine_cfg[port_key] = int(port)
        else:
            engine_cfg[port_key] = base_port + (
                (worker_index - 1) % max(num_env_runners, 1))
        if "name" in engine_cfg:
            engine_cfg["name"] = f"{engine_cfg['name']}_Worker_{worker_index}"
    return worker_index


ALGO_CONFIG_MAPPING: Dict[str, Type[AlgorithmConfig]] = {
    "PPO": PPOConfig,
    "DQN": DQNConfig,
    "SAC": SACConfig,
    "APPO": APPOConfig,
    "BC": BCConfig,
    "CQL": CQLConfig,
    "IMPALA": IMPALAConfig,
    "MARWIL": MARWILConfig,
}


class TrainerRLRay(TrainerBase):
    """Distributed reinforcement learning trainer using Ray RLlib.
    
    Ray RLlib分布式训练器 - 基于Ray RLlib和Tune/AIR的训练器实现
    
    This trainer provides a complete distributed training pipeline using Ray RLlib's
    new API stack. It leverages Ray Tune for orchestration and handles distributed
    environment execution, parallel training, and advanced checkpointing.
    
    本训练器提供使用Ray RLlib新API栈的完整分布式训练流水线。它利用Ray Tune进行
    编排，处理分布式环境执行、并行训练和高级检查点保存。
    
    Attributes:
        name: Trainer instance name.
        simulator: The training environment (optional in distributed mode).
        algorithm: Algorithm name or config.
        config: Training configuration dictionary.
        algo: Ray RLlib Algorithm instance.
        algo_config: Ray RLlib AlgorithmConfig instance.
        result_grid: Ray Tune ResultGrid from training.
        best_checkpoint_path: Path to the best checkpoint.
        wandb_enabled: Whether WandB logging is enabled.
    
    Example:
        Distributed PPO training with 8 workers::
        
            from fusion_control.trainer import TrainerRLRay
            
            config = {
                'algorithm': 'PPO',
                'env_name': 'CartPole-v1',
                'run': {
                    'stop_iters': 100,
                    'storage_path': './ray_results'
                },
                'training': {
                    'num_workers': 8,
                    'train_batch_size': 4000,
                    'sgd_minibatch_size': 128,
                    'num_sgd_iter': 10
                },
                'env_runners': {
                    'num_env_runners': 8,
                    'num_envs_per_env_runner': 1
                }
            }
            
            trainer = TrainerRLRay(
                name='ppo_distributed',
                simulator=None,  # Registered externally
                algorithm='PPO',
                config=config
            )
            
            results = trainer.train()
            print(f"Best checkpoint: {trainer.best_checkpoint_path}")
    """
    
    def __init__(self,name: str, simulator: Any, algorithm: str, config: Dict[str, Any] = {}):
        """Initialize the Ray RLlib trainer.
        
        Args:
            name: Unique identifier for this trainer instance.
            simulator: Training environment (may be None in distributed mode).
            algorithm: Algorithm name or config (e.g., 'PPO', 'SAC').
            config: Training configuration dictionary with algorithm and
                environment settings.
        """
        super().__init__(name, 'trainer', config)
        # Ray workers inherit the environment captured at ray.init.
        os.environ["DINA_RUN_DIR"] = str(self.save_dir)
        
        # self.environment = simulator if simulator else None

        self.algo: Optional[Algorithm] = None
        self.algo_config: Optional[AlgorithmConfig] = None
        self.result_grid = None
        self.best_checkpoint_path: Optional[str] = None
        self.wandb_enabled = False


        # 初始化 Ray（允许 local_mode 便于调试）
        if not ray.is_initialized():
            local_mode = bool(config.get('local_mode', False))
            init_kwargs = {}
            if os.environ.get('RAY_ADDRESS', '').strip():
                # Workers on other nodes inherit their raylet's environment, not
                # the driver's; forward the project settings explicitly.
                init_kwargs['runtime_env'] = {'env_vars': ray_forward_env(os.environ)}
            ray.init(ignore_reinit_error=True, local_mode=local_mode, **init_kwargs)

        # self.setup_simulator(simulator)
        self.simulator = simulator
        self.setup_algorithm(algorithm)
        # self.setup_wandb()


    def setup_simulator(self, config: Dict[str, Any]) -> Callable[[Dict[str, Any]], gym.Env]:
        """Setup distributed environment factory for Ray workers.
        
        设置分布式环境工厂 - 为Ray工作节点创建环境实例
        
        Creates a serializable environment factory function that can be executed
        on remote Ray workers. Extracts simulator class and configuration,
        excluding non-serializable objects like PyTorch models or queues.

        Args:
            config: Simulator configuration dictionary containing environment
                parameters and optional engine configuration.
                
        Returns:
            Callable environment factory that creates environment instances
            on each worker process.
        """
        # 提取可序列化的信息
        simulator_class = type(self.simulator)
        simulator_name = self.simulator.name
        
        # 首先提取 engine 对象（不进行 deepcopy）
        engine_obj = config.get('engine', None) if isinstance(config, dict) else getattr(config, 'engine', None)
        engine_class = None
        engine_config = None
        
        if engine_obj is not None:
            engine_class = type(engine_obj)
            # 获取 engine 的配置（用于重建）
            if hasattr(engine_obj, 'config'):
                raw_engine_config = engine_obj.config
                # 将 engine config 转为普通 dict（避免 ml_collections 序列化问题）
                if hasattr(raw_engine_config, 'to_dict'):
                    engine_config = raw_engine_config.to_dict()
                elif isinstance(raw_engine_config, dict):
                    engine_config = dict(raw_engine_config)
                else:
                    engine_config = dict(raw_engine_config)
        
        # 将 config 转为普通 dict，并移除不可序列化的 engine
        simulator_config = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
        
        # 移除 engine（将在 worker 中重建）
        simulator_config.pop('engine', None)
        # 同时移除可能存在的 model 引用
        simulator_config.pop('model', None)
        
        # 获取 socket 配置 ===
        socket_cfg = config.get('socket_config', {})
        if hasattr(socket_cfg, 'to_dict'):
            socket_cfg = socket_cfg.to_dict()
        socket_enabled = socket_cfg.get('enabled', False)
        base_port = socket_cfg.get('base_port', 5559)
        port_key = socket_cfg.get('port_key', 'port')
        evaluation_port = socket_cfg.get('evaluation_port', None)
        endpoints = [tuple(item) for item in (socket_cfg.get('endpoints') or [])]
        evaluation_endpoint = socket_cfg.get('evaluation_endpoint') or None
        num_env_runners = self.config.get('env_runners', {}).get('num_env_runners', 1)
        
        # 文件锁目录
        lock_dir = socket_cfg.get('lock_dir') or self.config.get('run', {}).get('storage_path', '/tmp')
        if hasattr(lock_dir, 'replace'):
            lock_dir = lock_dir.replace('file://', '')
        
        def simulator_creator(env_config: Dict[str, Any] = {}) -> gym.Env:
            """在 worker 进程中创建环境实例"""
            import copy as _copy
            import os as _os
            
            # 合并配置
            final_config = _copy.deepcopy(simulator_config)
            final_config.update(env_config)
            final_config["worker_index"] = _env_worker_index(env_config)
            
            # 在 worker 中重建 engine
            if engine_class and engine_config:
                
                engine_cfg = _copy.deepcopy(engine_config)

                assign_engine_port(
                    engine_cfg,
                    env_config,
                    socket_enabled=socket_enabled,
                    port_key=port_key,
                    base_port=base_port,
                    evaluation_port=evaluation_port,
                    num_env_runners=num_env_runners,
                    endpoints=endpoints,
                    evaluation_endpoint=evaluation_endpoint,
                )

                final_config['engine'] = engine_class(config=engine_cfg)
            simulator = simulator_class(name=simulator_name, config=final_config)
            return simulator

        return simulator_creator

    def setup_wandb(self):
        """设置 WandB（Ray Tune 会自动记录 metrics）"""
        wandb_config = self.config.get('wandb', None)
        self.wandb_enabled = False
        if wandb_config:
            try:
                # Ray Tune 的 WandbLoggerCallback 会自动记录所有 metrics
                # 这里只初始化一个 run 用于记录额外信息
                wandb.init(
                    project=wandb_config.get('project', 'rl_ray'), 
                    name=wandb_config.get('name', self.name), 
                    config=dict(self.config) if hasattr(self.config, 'to_dict') else self.config,
                    save_code=True,
                    reinit=True
                )
                self.wandb_enabled = True
                self.logger.info("WandB initialized")
            except Exception as e:
                self.logger.warning(f"Failed to init WandB: {e}")
        else:
            self.logger.warning("WandB config not provided")

    def setup_algorithm(self, algorithm: Any) -> AlgorithmConfig:
        """Build and configure the RLlib AlgorithmConfig.
        
        组装算法配置 - 构建并配置RLlib算法
        
        Assembles the RLlib AlgorithmConfig instance with environment, training,
        and evaluation settings. Registers the environment factory and configures
        all algorithm sections including resources, learners, and evaluation.
        
        组装RLlib AlgorithmConfig实例，包含环境、训练和评估设置。注册环境工厂
        并配置所有算法部分，包括资源、学习器和评估。
        
        Args:
            algorithm: Algorithm name (str) or AlgorithmConfig class.
            
        Returns:
            Configured AlgorithmConfig instance ready for training.
            
        Configuration sections applied:
            - api_stack: New RLlib API stack settings
            - framework: Deep learning framework (torch/tensorflow)
            - resources: CPU/GPU resource allocation
            - training: Training hyperparameters
            - env_runners: Environment runner configuration
            - learners: Learner worker settings
            - callbacks: Training callbacks
            - evaluation: Evaluation settings
            - reporting: Metrics reporting
            - debugging: Debug options
            - rl_module: RL module configuration
        """
        # cfg: Dict[str, Any] = dict(self.config)
        if hasattr(self.config, 'to_dict'):
            cfg: Dict[str, Any] = self.config.to_dict()
        else:
            cfg: Dict[str, Any] = dict(self.config)

        if isinstance(algorithm, type) and issubclass(algorithm, AlgorithmConfig):
            config_class = algorithm()
        elif isinstance(algorithm, str):
            config_class = ALGO_CONFIG_MAPPING.get(algorithm.strip().upper(), PPOConfig)
        else:
            config_class = PPOConfig

        # (可选) 统一环境注册入口：如果提供 env_creator，由 trainer 负责 register_env
        register_env(self.simulator.name, self.setup_simulator(self.simulator.config))

        # (可选) 评估端口注入：让 RLlib evaluation 使用固定端口，避免与 rollout worker 冲突
        socket_cfg = self.simulator.config.get('socket_config', {})
        if socket_cfg.get('enabled', False):
            eval_port = socket_cfg.get('evaluation_port')
            if eval_port is not None:
                evaluation = cfg.get("evaluation", {})
                if hasattr(evaluation, 'to_dict'):
                    evaluation = evaluation.to_dict()
                evaluation_cfg = evaluation.setdefault("evaluation_config", {})
                env_cfg = evaluation_cfg.setdefault("env_config", {})
                env_cfg["port_override"] = eval_port  
                env_cfg["is_evaluation"] = True
                cfg["evaluation"] = evaluation 

        algo_config: AlgorithmConfig = config_class()

        # environment：强制 env=env_name；env_config 必须是可序列化的
        # 注意：不能直接传 self.simulator.config，因为它可能包含不可序列化的 engine 对象
        # engine 的重建逻辑已经在 register_env 的 simulator_creator 中处理
        env_section = {}
        env_section["env"] = self.simulator.name
        # 创建干净的 env_config（不包含 engine）
        env_section["env_config"] = self._get_serializable_env_config()
        algo_config = algo_config.environment(**env_section)

        # 其余 sections：存在就应用，不内置任何默认超参
        sections: List[str] = [
            "api_stack",
            "framework",
            "resources",
            "training",
            "env_runners",
            "learners",
            "callbacks",
            "evaluation",
            "reporting",
            "debugging",
            "rl_module",
        ]
        for key in sections:
            section = cfg.get(key)
            if isinstance(section, dict) and section:
                algo_config = getattr(algo_config, key)(**section)

        self.algo_config = algo_config

        return algo_config

    def _release_system_plant(self) -> None:
        """Close the plant socket held by the system simulator's startup reset.

        Multi-node runs point that simulator at a training endpoint, and every
        endpoint is then assigned to an env runner. The runner cannot RESET a
        plant whose previous client is still connected.
        """
        sim = getattr(self, "simulator", None)
        cfg = getattr(sim, "config", None)
        sock = cfg.get("socket_config") if hasattr(cfg, "get") else None
        endpoints = sock.get("endpoints") if hasattr(sock, "get") else None
        if not endpoints:
            return
        close = getattr(getattr(sim, "engine", None), "close", None)
        if close is None:
            return
        try:
            close()
        except Exception:
            pass

    def train(self, num_iters: Optional[int] = None, initial_checkpoint: Optional[str] = None,**kwargs) -> Dict[str, Any]:
        """Execute distributed training using Ray Tune.
        
        执行分布式训练 - 使用Ray Tune进行训练编排
        
        Launches distributed training with Ray Tune orchestration. Supports
        checkpoint restoration, WandB logging, and automatic trial management.
        Training runs until the specified number of iterations is complete or
        other stopping criteria are met.
        
        使用Ray Tune编排启动分布式训练。支持检查点恢复、WandB日志记录和自动
        试验管理。训练将运行到指定的迭代次数完成或满足其他停止条件。
        
        Args:
            num_iters: Number of training iterations. Overrides config.run.stop_iters
                if specified.
            initial_checkpoint: Path to checkpoint directory for warm start training.
                Example: '.../checkpoints/tune/trial-0/checkpoint_000010'
                Training will resume from this checkpoint but create a new
                experiment directory.
            **kwargs: Additional arguments for Ray Tune's run_experiments().
            
        Returns:
            Training results dictionary containing:
                - result_grid: Ray Tune ResultGrid with all trial results
                - best_checkpoint: Path to the best performing checkpoint
                - best_result: Metrics from the best trial
                - training_iteration: Final iteration count
                
        Directory structure created::
        
            save_dir/
            ├── checkpoints/       # Ray Tune raw checkpoints (trial directories)
            ├── best/              # Best model checkpoint (highest metric)
            ├── latest/            # Most recent checkpoint
            └── logs/              # Training logs and metrics
            
        Raises:
            ValueError: If required configuration is missing.
        """
        self.is_training = True
        self._release_system_plant()
        try:
            cfg: Dict[str, Any] = self.config or {}
            run_cfg: Dict[str, Any] = cfg.get("run") or {}

            if "stop_iters" not in run_cfg:
                raise ValueError("config['run']['stop_iters'] is required.")

            stop_iters = int(num_iters if num_iters is not None else run_cfg["stop_iters"])
            metric = run_cfg.get("metric", "env_runners/episode_return_mean")
            mode = run_cfg.get("mode", "max")

            checkpoints_path = Path(self.save_dir, 'checkpoints').resolve()
            best_dir = str(Path(self.save_dir, 'best').resolve())
            latest_dir = str(Path(self.save_dir, 'latest').resolve())
            logs_dir = str(Path(self.save_dir, 'logs').resolve())
            for d in [str(checkpoints_path), best_dir, latest_dir, logs_dir]:
                os.makedirs(d, exist_ok=True)
            
            # Windows 上 pyarrow/Ray Tune 需要使用正斜杠路径
            checkpoints_dir = checkpoints_path.as_posix()

            algo_config = self.algo_config
            
            # checkpoints 配置
            ckpt_cfg = cfg.get("checkpoint") or {}
            if hasattr(ckpt_cfg, 'to_dict'):
                ckpt_cfg = ckpt_cfg.to_dict()
            elif not isinstance(ckpt_cfg, dict):
                ckpt_cfg = dict(ckpt_cfg)
            
            self.logger.info(f"Checkpoint config: {ckpt_cfg}")
            checkpoint_config = (
                CheckpointConfig(**ckpt_cfg) if ckpt_cfg else CheckpointConfig(checkpoint_at_end=True)
            )

            # WandB callbacks
            callbacks = []
            wandb_cfg = cfg.get("wandb")
            if WandbLoggerCallback and (wandb_cfg := cfg.get("wandb")):
                try:
                    wandb_dict = wandb_cfg.to_dict() if hasattr(wandb_cfg, 'to_dict') else dict(wandb_cfg)
                    callbacks.append(WandbLoggerCallback(**wandb_dict))
                except Exception as e:
                    self.logger.warning(f"WandB 回调启用失败: {e}")

            # 进度报告器
            progress_reporter = CLIReporter(
                metric_columns=["iterations_since_restore",
                                "env_runners/episode_return_mean", 
                                "env_runners/episode_return_min",
                                "env_runners/episode_return_max",
                                "env_runners/episode_len_mean"],
                parameter_columns=[],
                metric=metric,
                mode=mode,
                max_report_frequency=10,
                sort_by_metric=True,
            )

            initial_checkpoint = initial_checkpoint or run_cfg.get("initial_checkpoint")
        
            if initial_checkpoint and os.path.exists(initial_checkpoint):
                self.logger.info(f"Initializing from checkpoint: {initial_checkpoint}")

                base_algo_class = algo_config.algo_class
                init_ckpt = initial_checkpoint  # 捕获到闭包
                
                class RestorableAlgo(base_algo_class):
                    def setup(self, config):
                        super().setup(config)
                        self.restore(init_ckpt)
                
                trainable = RestorableAlgo
            else:
                trainable = algo_config.algo_class

            # Ray Tune 输出到 checkpoints 子目录
            stop = {"iterations_since_restore": stop_iters}
            extra_stop = run_cfg.get("extra_stop") or {}
            if hasattr(extra_stop, "to_dict"):
                extra_stop = extra_stop.to_dict()
            stop.update({str(key): value for key, value in dict(extra_stop).items()})
            self.logger.info(f"Stop criteria: {stop}")

            tuner = tune.Tuner(
                trainable=trainable,
                param_space=algo_config.to_dict(),
                run_config=air.RunConfig(
                    name="tune",  # 固定名称，避免冗余路径
                    storage_path=checkpoints_dir,
                    stop=stop,
                    checkpoint_config=checkpoint_config,
                    callbacks=callbacks,
                    progress_reporter=progress_reporter,
                    verbose=2,
                ),
                tune_config=tune.TuneConfig(
                    trial_dirname_creator=lambda trial: "trial-0",  # 单 trial 时用固定短名, TODO: 后续需要优化
                ),
            )

            self.result_grid = tuner.fit()
            
            # 获取最佳结果
            best = self.result_grid.get_best_result(metric=metric, mode=mode)
            best_ckpt_path = best.checkpoint.path if best.checkpoint else None
            
            # 获取最新 checkpoint
            all_results = list(self.result_grid)
            latest_ckpt_path = None
            if all_results:
                last_result = all_results[-1]
                if last_result.checkpoint:
                    latest_ckpt_path = last_result.checkpoint.path
            
            # 复制 best checkpoint 到 best/ 目录
            if best_ckpt_path and os.path.exists(best_ckpt_path):
                if os.path.exists(best_dir):
                    shutil.rmtree(best_dir)
                shutil.copytree(best_ckpt_path, best_dir)
                self.best_checkpoint_path = best_dir
                self.logger.info(f"Best checkpoint: {best_dir}")
            
            # 复制 latest checkpoint 到 latest/ 目录
            if latest_ckpt_path and os.path.exists(latest_ckpt_path):
                if os.path.exists(latest_dir):
                    shutil.rmtree(latest_dir)
                shutil.copytree(latest_ckpt_path, latest_dir)
                self.logger.info(f"Latest checkpoint: {latest_dir}")
            
            # 记录最终结果到 WandB
            if self.wandb_enabled and best.metrics:
                try:
                    final_metrics = {
                        "final/episode_return_mean": best.metrics.get("env_runners/episode_return_mean", 0),
                        "final/episode_return_max": best.metrics.get("env_runners/episode_return_max", 0),
                    }
                    wandb.log(final_metrics)
                except Exception as e:
                    self.logger.warning(f"Failed to log final metrics to WandB: {e}")

            return {
                "save_dir": self.save_dir,
                "best": best_dir,
                "latest": latest_dir,
                "best_metrics": dict(best.metrics or {}),
            }
        finally:
            self.is_training = False
            self.stop()  # 确保 Ray 资源被释放

    def save_model(self, filepath: Optional[str] = None) -> bool:
        """Save the trained model checkpoint.
        
        保存训练模型 - 将检查点保存到指定路径
        
        Saves the best performing checkpoint to the specified path. If no path
        is provided, logs the location of the best checkpoint. Can also save
        the current algorithm state if no best checkpoint is available.
        
        Args:
            filepath: Target directory path for saving the checkpoint.
                If None, only logs the best checkpoint path without copying.
                
        Returns:
            True if save was successful, False otherwise.

        """
        if self.best_checkpoint_path:
            if filepath is None:
                self.logger.info(f"Best checkpoint: {self.best_checkpoint_path}")
                return True
            # 复制到指定路径
            os.makedirs(filepath, exist_ok=True)
            if os.path.exists(filepath):
                shutil.rmtree(filepath)
            shutil.copytree(self.best_checkpoint_path, filepath)
            self.logger.info(f"Checkpoint copied to: {filepath}")
            return True

        if self.algo is None:
            self.logger.error("No checkpoint to save.")
            return False

        # 保存到 latest 目录
        target = filepath or os.path.join(self.save_dir, "latest")
        os.makedirs(target, exist_ok=True)
        _save_res = self.algo.save(target)
        ckpt_path = getattr(_save_res, "checkpoint", _save_res)
        ckpt_path = getattr(ckpt_path, "path", ckpt_path)
        self.logger.info(f"Model saved to: {ckpt_path}")
        return True
    
    def load_model(self, checkpoint_path: str) -> bool:
        """Load a pre-trained model from checkpoint.
        
        加载预训练模型 - 从检查点恢复模型
        
        Restores the algorithm state from a saved checkpoint directory. This
        allows continuing training or performing inference with a previously
        trained model.
        
        Args:
            checkpoint_path: Path to the checkpoint directory to load.
                Should contain algorithm configuration and weights.
                
        Returns:
            True if load was successful, False if an error occurred.
            
        """
        try:
            self.algo = Algorithm.from_checkpoint(checkpoint_path)
            self.best_checkpoint_path = checkpoint_path
            self.logger.info(f"Model loaded from: {checkpoint_path}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def stop(self):
        """Stop the trainer and clean up resources.
        
        停止训练器 - 停止训练并清理所有资源
        
        Performs a clean shutdown of the training process. Stops the algorithm,
        finishes WandB logging session, and shuts down Ray if it was initialized.
        This method is automatically called when the trainer is destroyed.
        """
        
        if self.algo:
            self.algo.stop()
            self.algo = None
        
        # 关闭 WandB（避免卡住）
        try:
            import wandb
            if wandb.run is not None:
                wandb.finish(quiet=True)
        except Exception:
            pass
        
        self.logger.info("Trainer stopped")
        
        # 关闭 Ray
        if ray.is_initialized():
            import logging
            logging.getLogger().setLevel(logging.ERROR)
            ray.shutdown()
            logging.getLogger().setLevel(logging.INFO)
    
    def reset(self) -> None:
        """Reset the trainer state to initial configuration.
        
        重置训练器状态 - 将训练器恢复到初始状态
        
        Resets all training-related state variables to their initial values,
        including the algorithm, checkpoints, and training metrics. This
        satisfies the ComponentBase abstract interface requirement.

        """
        self.is_training = False
        self.total_timesteps = 0
        self.algo = None
        self.algo_config = None
        self.result_grid = None
        self.best_checkpoint_path = None


    def _get_serializable_env_config(self) -> Dict[str, Any]:
        """Extract serializable environment configuration for RLlib.
        
        获取可序列化环境配置 - 提取可序列化的配置字典
        
        Removes non-serializable objects (like PyTorch models, engines) from
        the environment configuration to ensure it can be deep-copied by RLlib's
        AlgorithmConfig.to_dict(). The removed objects are reconstructed in
        worker processes through the simulator_creator function.
        
        Returns:
            Clean dictionary containing only serializable configuration values.
            Engine and model objects are excluded and will be reconstructed
            in worker processes.

        """
        config = self.simulator.config
        
        # 转为普通 dict
        if hasattr(config, 'to_dict'):
            clean_config = config.to_dict()
        elif isinstance(config, dict):
            clean_config = dict(config)
        else:
            clean_config = dict(config)
        
        # 移除不可序列化的对象（engine 会在 worker 中通过 simulator_creator 重建）
        clean_config.pop('engine', None)
        clean_config.pop('model', None)
        
        return clean_config

    def __del__(self):
        """Destructor to ensure resource cleanup.
        
        析构函数 - 确保资源清理
        
        Automatically called when the trainer object is garbage collected.
        Ensures that all resources (Ray, WandB, algorithm) are properly
        cleaned up even if stop() was not explicitly called.
        """
        self.stop()

