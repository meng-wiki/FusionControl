r8 正式训练已从零启动。

结果目录 `/home/nkuai/data/workarea/dina-r8-results/DINA_RAY/r8_s0_e05abd0b`。分支 `cursor/algorithm-r8-impl-4c1c`，提交 `1495268`。种子 0，最多 938 轮。κ 采样下限 1.45。积分上限 ±5，条件积分的其余规则与 r7 相同。策略观测 25 维。32 个训练 plant 在 5800–5831，小考 plant 在 5832–5835，`roll4`，`grid-every 0`。

第 1 轮已完成，32 个 worker 都在，没有重启。第 200 轮探针目录 `r8probe_s0_229d9b05` 不参与这次训练。

停滞要 L2 满 250 轮且总轮数不少于 450 才开始看，窗口 150 轮。停的时候会存档并正常退出，然后选 best。没有动 `cursor-worker`，也没有动别人的 plant。没有推 main，没有推 Codeup。
