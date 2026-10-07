# DINA RL 控制

训练：14488 / 14793 / 14794，700–900 ms（200 步）。
验证：14795，同样 200 步。
测试：14079，700–1200 ms（500 步）。

观测 8 维：`Ip、Rmin、Rmax、kappa` 及对应目标。送给策略前，Ip 和 Ip 目标除以 500 kA，其余保持米或无量纲。训练环境对前四路物理量加 HFM 同款噪声（Ip 6000 A、Rmin 0.005 m、Rmax/κ 0.03）和 4 ms 延迟，再做这个缩放。Reward 仍用 kA，满分 100。

动作 6 维：CS、PF1=PF2、PF3=PF4、PF5=PF6、PF7=PF8、PF9=PF10。展开成 11 路电压后送给 plant，VS 仍由 plant 内的 PID 给出。

长训练用本机 plant，并且要脱离 Cursor 的 shell，否则关掉本地电脑会把任务一起停掉。启动、看进度、停训练和从检查点续跑见 [操作手册.md](操作手册.md)。

```bash
# 14079 测试
python test_runner.py --model-path /path/to/checkpoint
```

配置见 `default_ray.py`。
