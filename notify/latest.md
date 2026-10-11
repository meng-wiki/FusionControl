A 阶段训练已经正常结束。938/938 轮，900480 env steps，总时长 22 小时 18 分 49 秒。2026-10-11 06:57:52 打出 Training Complete。

- 回报大约从 6000 升到 1.4 万，峰值在第 600 轮附近（15193），末段停在约 14254
- 平顶段 Ip 误差从 0.228 降到 0.058
- 动作标准差收到 0.073
- 回合长度从 200 增到约 269，survive_800 约 0.89
- eval_return 全程是 n/a（没有另开评估进程）
- 没有导致退出的 Traceback。开跑时 Ray 指标导出连不上，训练仍跑完
- 结果：/home/nkuai/data/workarea/dina-a900k-results/DINA_RAY/a900k_s0_0a3f58b4
- 32 个 plant 进程还在，父进程已变成 init，没有清理
- SSH 关掉后 nkuai worker 仍在线
