# -*- coding: utf-8 -*-
#
# Copyright @2025 ENN Energy(enn.cn)
#
# @author: FusionControl Team
# @date: 2026/01/14
# @maintainer: shiguoyang@enn.cn
#
"""Stable Baselines3 trainer for FusionControl framework.

SB3训练器模块 - 基于Stable Baselines3的强化学习训练器

This module provides a trainer implementation using Stable Baselines3 (SB3) library.
It supports various RL algorithms (PPO, A2C, SAC, etc.) and provides integrated
logging, checkpointing, and model management capabilities.

本模块提供基于Stable Baselines3（SB3）库的训练器实现。支持多种强化学习算法
（PPO、A2C、SAC等），并提供集成的日志记录、检查点保存和模型管理功能。

Supported Algorithms:

    - PPO (Proximal Policy Optimization)
    - A2C (Advantage Actor-Critic)
    - SAC (Soft Actor-Critic)
    - TD3 (Twin Delayed DDPG)
    - DDPG (Deep Deterministic Policy Gradient)
    - DQN (Deep Q-Network)

Examples:

    Basic usage with PPO algorithm:

    .. code-block:: python

        from fusion_control.trainer import TrainerRLSB3
        from stable_baselines3 import PPO
        import ml_collections

        # Configure trainer
        config = ml_collections.ConfigDict()
        config.save_dir = './models'
        config.total_timesteps = 100000
        config.learning_rate = 3e-4
        config.batch_size = 64
        config.algorithm = 'PPO'

        # Create trainer
        trainer = TrainerRLSB3(
            name='ppo_trainer',
            simulator=my_env,
            algorithm=PPO,
            config=config
        )

        # Train
        results = trainer.train()

        # Save best model
        trainer.save_model()

"""

import os
from typing import Any, Dict, Optional

from stable_baselines3 import A2C, DDPG, DQN, PPO, SAC, TD3
from stable_baselines3.common import env_checker
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

try:
    import wandb
    from wandb.integration.sb3 import WandbCallback

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    WandbCallback = None

from ._base import TrainerBase

algorithm_mapping = {
    "PPO": PPO,
    "A2C": A2C,
    "DQN": DQN,
    "DDPG": DDPG,
    "TD3": TD3,
    "SAC": SAC,
}


class TrainerRLSB3(TrainerBase):
    """Reinforcement Learning trainer using Stable Baselines3.

    SB3强化学习训练器 - 基于Stable Baselines3的训练器实现

    This trainer provides a complete training pipeline for RL agents using the
    Stable Baselines3 library. It handles environment setup, algorithm configuration,
    training loop execution, and model persistence.

    本训练器提供了使用Stable Baselines3库训练强化学习智能体的完整流水线。它处理
    环境设置、算法配置、训练循环执行和模型持久化。

    Attributes:
        name: Trainer instance name.
        simulator: The training environment (Gymnasium compatible).
        algorithm: The SB3 algorithm instance (e.g., PPO, SAC).
        config: Training configuration dictionary.
        best_reward: Best reward achieved during training.
        wandb_enabled: Whether WandB logging is enabled.
        save_dir: Directory for saving models and logs.


    Examples:
        Training a PPO agent:

        .. code-block:: python

            from fusion_control.trainer import TrainerRLSB3
            from fusion_control.simulator import MySimulator
            from stable_baselines3 import PPO

            # Create simulator
            simulator = MySimulator(config=sim_config)

            # Configure trainer
            config = {
                'save_dir': './results',
                'total_timesteps': 200000,
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'checkpoint_freq': 10000,
                'algorithm': 'PPO',
                'algorithm_config': {
                    'policy': 'MlpPolicy',
                    'verbose': 1
                }
            }

            # Create and train
            trainer = TrainerRLSB3(
                name='ppo_experiment',
                simulator=simulator,
                algorithm=PPO,
                config=config
            )

            results = trainer.train()

    """

    def __init__(self, name: str, simulator: Any, algorithm: Any, config: Dict[str, Any] = None):
        super().__init__(name, "trainer", config)

        self.best_reward = float("-inf")
        self.setup_simulator(simulator)
        self.setup_algorithm(algorithm)
        self.setup_wandb()

    def setup_simulator(self, simulator) -> Any:
        """Setup and wrap the training environment.

        设置训练环境 - 包装环境并添加监控

        Wraps the environment with Monitor for logging and DummyVecEnv for
        vectorized environment interface required by SB3.

        Args:
            simulator: The Gymnasium-compatible environment to train on.

        Returns:
            Wrapped vectorized environment ready for training.
        """

        monitored_simulator = simulator
        if self.config.get("monitor", True):
            monitor_path = os.path.join(self.save_dir, "logs")
            os.makedirs(monitor_path, exist_ok=True)
            monitored_simulator = Monitor(simulator, monitor_path)
        self.simulator = DummyVecEnv([lambda: monitored_simulator])

    def setup_algorithm(self, algorithm: Any) -> Any:
        """Setup the RL algorithm instance.

        设置强化学习算法 - 初始化SB3算法实例

        Instantiates the specified RL algorithm with the environment and
        configuration. Supports both algorithm names (str) and algorithm classes.

        Args:
            algorithm: Either algorithm name ('PPO', 'SAC', etc.) or SB3 algorithm class.

        Returns:
            Configured SB3 algorithm instance ready for training.
        """

        algo_config = self.config.get("algorithm_config", {})
        algo_config["env"] = self.simulator
        algorithm = self.config.get("algorithm", "PPO")
        if isinstance(algorithm, str):
            algorithm = algorithm_mapping[algorithm] if algorithm in algorithm_mapping else algorithm
        else:
            algorithm = algorithm
        self.algorithm = algorithm(**algo_config)

    def setup_wandb(self):
        """Setup Weights & Biases logging integration.

        设置WandB日志集成 - 初始化实验跟踪

        Initializes WandB for experiment tracking, logging training metrics,
        and visualization. Requires wandb package to be installed and configured
        with valid API key.

        The wandb configuration should be in config.wandb with fields:
            - project: WandB project name
            - name: Experiment name
            - save_checkpoints: Whether to save model checkpoints to WandB
            - log_config: Whether to log configuration to WandB
        """

        if not WANDB_AVAILABLE:
            self.logger.warning("WandB not installed, skipping wandb setup")
            self.wandb_enabled = False
            return

        wandb_config = self.config.get("wandb", None)
        if wandb_config:
            try:
                wandb.init(
                    project=wandb_config.get("project", "rl_sb3"),
                    name=wandb_config.get("name", self.name),
                    config=self.config,
                    save_code=True,
                    reinit=True,
                    sync_tensorboard=True,
                    monitor_gym=True,
                )
                self.wandb_enabled = True
                self.logger.info("WandB initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize WandB: {e}")
                self.wandb_enabled = False
        else:
            self.logger.warning("WandB config not provided, skipping wandb setup")
            self.wandb_enabled = False

    def reset(self):
        """Reset the trainer and environment.

        重置训练器 - 重置训练环境到初始状态

        Resets the training environment to its initial state, clearing any
        accumulated state or history.
        """
        if self.simulator:
            self.simulator.reset()

    def train(self, total_timesteps: int = None, **kwargs):
        """Execute the complete training process.

        执行训练过程 - 完整的训练流水线

        Runs the RL training loop for the specified number of timesteps. Sets up
        callbacks for checkpointing, evaluation, and logging. Automatically saves
        the best model and latest checkpoint.

        Args:
            total_timesteps: Total number of environment steps to train for.
                Defaults to config.total_timesteps if not specified.
            **kwargs: Additional arguments passed to algorithm.learn().

        Returns:
            Training results including final model and metrics.

        Directory structure created::

            save_dir/
            ├── checkpoints/       # Periodic training checkpoints
            ├── best/model.zip     # Best performing model
            ├── latest/model.zip   # Most recent model
            └── logs/              # Training logs and TensorBoard files
        """
        callback_list = []

        # 创建统一目录结构
        checkpoints_dir = os.path.join(self.save_dir, "checkpoints")
        best_dir = os.path.join(self.save_dir, "best")
        latest_dir = os.path.join(self.save_dir, "latest")
        logs_dir = os.path.join(self.save_dir, "logs")
        for d in [checkpoints_dir, best_dir, latest_dir, logs_dir]:
            os.makedirs(d, exist_ok=True)

        # 1. Checkpoint 回调 - 定期保存
        checkpoint_callback = CheckpointCallback(
            save_freq=self.config.get("checkpoint_freq", 1000), save_path=checkpoints_dir, name_prefix="ckpt"
        )
        callback_list.append(checkpoint_callback)

        # 2. 评估回调 - 保存 best model (EvalCallback 固定保存为 best_model.zip)
        eval_callback = EvalCallback(
            self.simulator,
            best_model_save_path=best_dir,
            log_path=logs_dir,
            eval_freq=self.config.get("eval_freq", 500),
            deterministic=True,
            render=False,
            verbose=1,
        )
        callback_list.append(eval_callback)

        # 3. WandB 回调
        if self.wandb_enabled and WandbCallback is not None:
            try:
                wandb_callback = WandbCallback(model_save_path=None, model_save_freq=0, gradient_save_freq=0, verbose=2)
                callback_list.append(wandb_callback)
                self.logger.info("WandB callback added")
            except Exception as e:
                self.logger.warning(f"Failed to create WandB callback: {e}")

        # 设置日志
        new_logger = configure(logs_dir, ["stdout", "csv", "tensorboard"])
        self.algorithm.set_logger(new_logger)

        # 开始训练
        self.logger.info(f"Starting training for {total_timesteps} timesteps")
        self.algorithm.learn(
            total_timesteps=total_timesteps, callback=CallbackList(callback_list), progress_bar=True, **kwargs
        )

        # 保存 latest model (统一命名为 model.zip)
        latest_path = os.path.join(latest_dir, "model.zip")
        self.algorithm.save(latest_path)
        self.logger.info(f"Latest model saved: {latest_path}")

        # 重命名 best_model.zip -> model.zip (保持一致性)
        best_src = os.path.join(best_dir, "best_model.zip")
        best_dst = os.path.join(best_dir, "model.zip")
        if os.path.exists(best_src) and not os.path.exists(best_dst):
            os.rename(best_src, best_dst)

        # 记录最终结果到 WandB
        if self.wandb_enabled:
            try:
                mean_reward, std_reward = evaluate_policy(self.algorithm, self.simulator, n_eval_episodes=10)
                wandb.log(
                    {
                        "final/mean_reward": mean_reward,
                        "final/std_reward": std_reward,
                    }
                )
                wandb.finish()
            except Exception as e:
                self.logger.warning(f"Failed to log final results to WandB: {e}")

        return {
            "save_dir": self.save_dir,
            "best": os.path.join(best_dir, "model.zip"),
            "latest": latest_path,
        }

    def evaluate(self, n_eval_episodes: int = 10, **kwargs) -> Dict[str, Any]:
        """Evaluate the trained model performance.

        评估训练模型 - 评估模型在环境中的表现

        Args:
            n_eval_episodes: Number of episodes to run for evaluation.
            **kwargs: Additional arguments passed to evaluate_policy().

        Returns:
            Dictionary containing:
                - mean_reward: Average reward across evaluation episodes
                - std_reward: Standard deviation of rewards
        """
        mean_reward, std_reward = evaluate_policy(
            self.algorithm, self.simulator, n_eval_episodes=n_eval_episodes, **kwargs
        )
        return {"mean_reward": float(mean_reward), "std_reward": float(std_reward)}

    def save_model(self, filepath: Optional[str] = None) -> bool:
        """Save the trained model to disk.

        保存训练模型 - 将模型保存到磁盘

        Args:
            filepath: Target file path for saving. If None, saves to
                'latest/model.zip' in the trainer's save directory.

        Returns:
            True if save was successful.
        """
        if filepath is None:
            latest_dir = os.path.join(self.save_dir, "latest")
            os.makedirs(latest_dir, exist_ok=True)
            filepath = os.path.join(latest_dir, "model.zip")

        self.algorithm.save(filepath)
        self.logger.info(f"Model saved: {filepath}")
        return True

    def load_model(self, filepath: str) -> bool:
        """Load a pre-trained model from disk.

        加载预训练模型 - 从磁盘加载模型

        Args:
            filepath: Path to the saved model file (.zip).

        Returns:
            True if load was successful.

        """
        self.algorithm = self.algorithm.__class__.load(filepath, env=self.simulator)

        vec_normalize_path = filepath.replace(".zip", "_vec_normalize.pkl")
        if os.path.exists(vec_normalize_path) and isinstance(self.simulator, VecNormalize):
            self.simulator = VecNormalize.load(vec_normalize_path, self.simulator)

        self.logger.info(f"Model loaded from: {filepath}")
        return True

    def stop(self):
        """Stop the trainer and clean up resources.

        停止训练器 - 停止训练并清理资源

        Cleans up WandB logging session if it was enabled. Safe to call
        multiple times.
        """
        if self.wandb_enabled:
            try:
                wandb.finish(quiet=True)
            except Exception:
                pass
        self.logger.info("Trainer stopped")
