两个 PR 已合进 main。用满 10 个节点（9 个训练 + 1 个评估）比 4 训练 + 1 评估大约快 2.2 倍：90 万步从 4.2–5.6 小时降到 1.9–2.5 小时。训练还没开始。

- PR #6 镜像：https://github.com/meng-wiki/FusionControl/pull/6 合并提交 93fd773
- PR #7 误差观测：https://github.com/meng-wiki/FusionControl/pull/7 合并提交 f803f8f
- 单节点 29.3 s 和 2 节点 28.3 s 是同一次冒烟（固定 2 个 runner、batch 50），不能当成扩展效率
- 10 节点要用 9+1，并把 DINA_TRAIN_BATCH 提到约 13800、minibatch 约 460。若仍用默认 batch 6000，加速只有约 1.5 倍（约 2.6–3.7 小时），而且 fragment 会短于 GAE 有效视野
- 瓶颈是 DINA 步进本身（714 ms 之后约 3 秒/步），多节点是多并行 plant，单步不会变快
- 评估单独占 1 个节点：一个评估回合要跑到 1200 ms，大约 25–28 分钟，和训练节点数无关
- 更大 batch 下 90 万步是否还够，还没验证

要不要按 9 训练 + 1 评估开始 A 阶段？
