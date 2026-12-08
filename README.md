# FusionControl DINA RL

这个目录只保留 EXL-50U DINA 等离子体的 Ray PPO 训练，以及它会导入的 `fusion_control` 框架。完整的原仓库在同级目录 `FusionControl_backup`，远程仍是 Codeup 上的 `fiatlux/IC/FusionControl`。

## 训练会用到的部分

- `projects/exl_50u/dina_control/`：环境、奖励、Ray 配置、训练入口、监控和诊断。
- `projects/exl_50u/envs/DINAmodel/`：socket 预测器和 Docker 植物上下文。
- `fusion_control/`：`UnitSystem`、Ray 训练器、策略加载、算子和可视化。训练入口会执行 `fusion_control/__init__.py`，所以这个包需要整份保留。
- 本机 plant 不在这个仓库里。`default_ray.py` 启动的是仓库上一级的 `DINA/python/exl-50U/plant_server.py`。

五炮的分工、实验波形和当前策略结果写在 `projects/exl_50u/dina_control/五炮说明.md`。

历史训练结果在 `projects/exl_50u/dina_control/results/`，已纳入本仓库。

## 启动训练

在本目录下：

```bash
env -u PYTHONPATH PYTHONPATH="$PWD" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  DINA_NUM_ITERS=100 DINA_LR=2e-4 DINA_MIN_ITERS=40 \
  python -u -m projects.exl_50u.dina_control.training_runner_rl_ray
```

热启动时再加上 `DINA_INITIAL_CHECKPOINT`，指向含有 `policies/default_policy` 和 `rllib_checkpoint.json` 的检查点目录。
