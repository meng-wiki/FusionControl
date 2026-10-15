训练已经跑起来。

tmux：`dina-r6-train`（评估 `dina-r6-eval`，诊断图 `dina-r6-dash`）。没有动 `cursor-worker`。

日志：`/home/nkuai/data/workarea/dina-r6-results/logs/train.log`

结果目录：`/home/nkuai/data/workarea/dina-r6-results/DINA_RAY/r6_s0_fb8fff90`

种子 0，938 轮，32 台 plant（127.0.0.1:5620–5651）。训练中评估用 5660–5663，每次只跑最新检查点的 4 条。检查点每 5 轮。

第一轮启动时策略均值变成了 NaN，已经修好（缺测电流不再把优势写坏）并重新从零开训。现在第 2 轮已过，熵和解释方差都正常。分支 `cursor/algorithm-r6-impl-0346`，提交 `697b72d`。
