情形：早停
时刻：2026-11-04 03:54:14 UTC
训练在 2026-11-03 22:30:48 UTC 自行停下。规则 E3：第 240 轮，230400 步，连续两次快验各有至少 2 条没跑到终点。没有重启。

最后一轮：第 246 轮，236160 步，课程 1.0。回报 105.3，破裂率 0.33，线圈超限 0.08。
四路相对误差 0.052 / 0.048 / 0.033 / 0.075。P_ΔV 10.0。
progress.csv 的 num_remote_worker_restarts 是 7。

第 240 轮快验：存活 2/4，ē4=0.0346，P_ΔV=3.05。历史最好 ē4 没有写成数字，因为没有一次 4/4 都跑完。
运行目录：/home/nkuai/data/workarea/dina-20561-results/DINA_RAY/p20561_s0_5059668c
图：
/home/nkuai/data/workarea/dina-20561-results/DINA_RAY/p20561_s0_5059668c/figures/val_score.png
/home/nkuai/data/workarea/dina-20561-results/DINA_RAY/p20561_s0_5059668c/figures/kl.png
/home/nkuai/data/workarea/dina-20561-results/DINA_RAY/p20561_s0_5059668c/figures/voltage_step_val.png

复核在加载 checkpoint_000001 时失败，best.json 还没有。best/ 是训练器按回报留下的，不是按四路相对误差选的。
没有动 cursor-worker 和别的会话。没有推 main。
