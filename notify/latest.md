定斜率训练还在跑。第 141/938 轮，约 15%，预计还要约 20 小时。

- 课程已到 L2。第 56 轮升到 L1，升级后 early_frac 峰值 0.18（门槛是不触发 0.3 的停止，目标 ≤0.25）。上次同位置峰值是 0.60，a900k 是 0.36
- 第 112 轮升到 L2，之后 early_frac 峰值 0.10
- 当前 early_frac 0.10（新抽回合 0.074）
- 爬升 Ip 误差 0.050，平顶 0.055
- 没有 Traceback，停止条件还没触发
- 日志：/home/nkuai/data/workarea/dina-fixed-slope-results/train.log
