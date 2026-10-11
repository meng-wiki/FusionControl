NaN 已修好，同一配置的训练已重开，第 2 轮 loss 是有限数。预计仍约 22 小时。

- 原因：特权观测里的 NaN 进了价值网络，advantage 整批变成 NaN，策略权重被写成 NaN。策略的 22 维本身没坏
- 修复：非有限的特权分量收到 ±5，不换成 0。提交 804efdb，分支 cursor/asymmetric-critic-9941，PR #9
- 测试 135 通过，1 跳过
- 新训练 pid 2416282，tmux dina-asym-r2-train
- 日志：/home/nkuai/data/workarea/dina-asym-critic-r2-results/train.log
- 结果：/home/nkuai/data/workarea/dina-asym-critic-r2-results/DINA_RAY/asymcritic_s0_dc0bff3f
- 评估仍做 14795 和网格。失败那次的结果还留在 asymcritic_s0_5ec140df
