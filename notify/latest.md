情形：早停
时刻：2026-11-04 11:53:14 UTC
训练在 2026-11-04 11:22:17 UTC 自行停下。规则 E1：第 320 轮，307200 步，20 万步之后连续 6 次快验的 ē4 没有低于历史最好的 0.98 倍。没有重启。

停训那次快验：第 320 轮，存活 4/4，ē4=0.03796，P_ΔV=2.30。历史最好 ē4=0.03790，在第 300 轮。E3 计数是 0。
最后写入 diag.csv 的是第 329 轮，315840 步，课程 1.0。回报 140.1，破裂率 0.10，线圈超限 0.06，四路相对误差 0.072 / 0.039 / 0.022 / 0.064，P_ΔV 5.67。nonfinite_rate 0。worker 重启 0 次。

运行目录：/home/nkuai/data/workarea/dina-20561-r2-results/DINA_RAY/p20561r2_s0_6b71a275
图：
/home/nkuai/data/workarea/dina-20561-r2-results/DINA_RAY/p20561r2_s0_6b71a275/figures/val_score.png
/home/nkuai/data/workarea/dina-20561-r2-results/DINA_RAY/p20561r2_s0_6b71a275/figures/kl.png
/home/nkuai/data/workarea/dina-20561-r2-results/DINA_RAY/p20561r2_s0_6b71a275/figures/voltage_step_val.png

复核在加载 checkpoint_000034 的策略时失败，best.json 还没有。三个 tmux 都已随进程退出。
没有动 cursor-worker。没有推 main。没有重开训练。
