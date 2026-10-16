训练正常结束。

938 轮跑完，进程退出码 0。权重一直是有限数，没有从 NaN 接着训，也没有中途重开。

最后一轮：每步跟踪分 45.57，熵 -5.12，价值解释方差 0.76，课程等级 1.0，早破裂比例 0.01，电流超限比例 0.06。两阶段目标的 Ip 爬升误差 0.048，平顶误差 0.046，活过 800 ms 的比例 0.99。

结果目录：`/home/nkuai/data/workarea/dina-r6-results/DINA_RAY/r6_s0_fb8fff90`

日志：`/home/nkuai/data/workarea/dina-r6-results/logs/train.log`

结束时自带诊断图去加载一个还不存在的 best，加载失败，不影响检查点。接下来按存活、跟踪分和电压平滑选 best。

没有动 `cursor-worker`。
