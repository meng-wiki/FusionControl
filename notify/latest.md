情形：训练已启动
时刻：2026-11-05 04:18:05 UTC

分支：cursor/allstarts-20561-r5-impl
提交：a02f2eef86a77cc6a7e623ee8bd52b38bd92e01c（训练进程加载的是这一版；监督邮件标题的后续提交是 df87f68，没有重启训练）
tmux：dina-20561-r5-train、dina-20561-r5-eval、dina-20561-r5-monitor
日志：/home/nkuai/data/workarea/dina-20561-r5-results/train.log
运行目录：/home/nkuai/data/workarea/dina-20561-r5-results/DINA_RAY/p20561r5_s0_96359ff2

当前轮次：第 3 轮，2880 步，课程 L0。
训练 plant 在 6100–6131，快验 plant 在 6132–6135。5560–6099 仍有 288 个端口被占，没有动。

观测是 v5，28 维。第 3 轮积分已在记：int_active_frac_ip=0.075，int_abs_mean_ip=0.022，int_cap_frac_ip=0，plant_error_rate=0。快验还没开始（每 20 轮一次）。

没有动 cursor-worker 和别的会话。没有重开 p20561r4 及更早的运行。没有改 /home/nkuai/data/workarea/fc-20561-r4-impl。没有推 main，没有合并 notify。
