r7 开训前检查做完，还没开训。

κ 分档用 r6 最后 100 个 L2 轮的平顶 κ 误差：低档 0.136，中档 0.066，高档 0.063。低档大于 0.10，中、高档都小于 0.07，所以 κ 训练下限用 1.45。

表变体只换 750–1180 ms 的 κ。500 ms 仍是 0，600 ms 和 700 ms 仍是 1.5，1200 ms 仍是 1.5，没有整列按比例缩放。图在 `/home/nkuai/data/workarea/dina-r7-results/precheck/table_variant_kappa.png`。

条件积分是离线算的，不占 plant：1 个尺度的误差、不泄漏，100 ms 积到 1 个尺度，到 ±3 个尺度截住。误差超过 2 个尺度，或任一路电压到范围的 98%，这一步暂停累加。图在 `/home/nkuai/data/workarea/dina-r7-results/precheck/conditional_integral.png`。

停滞规则用 r6 的训练记录和 4 局小考重放：第一次会在第 543 轮存档停训。若当时不停、一直跑完，结束时仍然满足，停在第 938 轮。

CS 电压是否顶到范围先不做，避免占用正在用的 plant。r6 最后 100 个 L2 轮 sat_mean 约 0.0023。

没有动 `cursor-worker`。
