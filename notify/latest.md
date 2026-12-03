# 五节点训练计划待确认

Opus 5.5 medium 的方案：c2n261 跑 A 分段映射，c2n262 跑 B 线圈惩罚提前起算，c2n263 跑 D 加 1000 ms 起点（不批则 C 积分门），各 5 个种子、每条约 14 小时。nkuai 先重挑权重再跑 C 或补种子；电信服务器做预检和评估。由 grok-4.7-high 执行。

需要你定：D 还是 C；起点 4 个还是 5 个；是否开训。

计划：plans/five-node-variants.plan.md；详情：docs/publishability-and-voltage-reach-zh.md 第 4 节。
