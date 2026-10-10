A 阶段已在 nkuai 上跑起来。第 1 轮采完 960 步，进程还在跑。预计 12–14 小时。

- 32 物理核，32 个 plant
- batch 960，minibatch 32，fragment 30，938 轮，共 900480 env steps，seed 0
- 不用教师；起点单点反演电压开着；观测 v3（22 维）；截停 1200 ms；课程 gated
- 代码 f803f8f，干净检出 /home/nkuai/data/workarea/fusioncontrol-f803f8f
- 日志：/home/nkuai/data/workarea/dina-a900k-results/logs/train.log（tmux dina-a900k）
- 结果：/home/nkuai/data/workarea/dina-a900k-results/DINA_RAY/a900k_s0_0a3f58b4
- 训练 pid 1376219。评估是代码默认的 offline，没有另开评估进程
- 第 1 轮约 22.7 env steps/s。结束或中途失败时再发一封
