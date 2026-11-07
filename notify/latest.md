情形：训练已启动
时刻：2026-11-07 00:53:30 UTC
分支：cursor/allstarts-20561-r9-impl
提交：d959055a2bd7211cfff377b532edd1ec5077d8ff
tmux：dina-20561-r9-train、dina-20561-r9-eval、dina-20561-r9-monitor
日志：/home/nkuai/data/workarea/dina-20561-r9-results/train.log
运行目录：/home/nkuai/data/workarea/dina-20561-r9-results/DINA_RAY/p20561r9_s0_4bcbcbc6
当前轮次：4
步数：3840
课程：L0
端口：训练 127.0.0.1:6250-6281，快验 127.0.0.1:6282-6285。5560–6248 上原有的 plant 没有停。

核对：r8 第 220 轮和第 240 轮检查点，在固定原点上 14795 爬升段存活 8/8，14488 对照爬升段也是 8/8。诊断成立，起点电压偏移幅度保持 (150, 60, 0, 20, 40, 100) V，没有乘 1.5。

没有动 cursor-worker，没有推 main，没有合并，没有重开已停的各轮。
