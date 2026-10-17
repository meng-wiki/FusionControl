r7 训练已经跑起来。

分支 `cursor/algorithm-r7-impl-a2c2`，提交 `974297b`。结果目录 `/home/nkuai/data/workarea/dina-r7-results/DINA_RAY/r7_s0_a494c0b2`。种子 0，κ 训练下限 1.45，γ 0.995，每 5 轮存档，最多 938 轮。

tmux 是 `dina-r7-plants`、`dina-r7-train`、`dina-r7-eval`。训练 plant 端口 5700–5731，验证 5732–5735。32 个 worker 都在跑，第 3 轮已经出来。

没有动 `cursor-worker`，也没有动别人的 plant。
