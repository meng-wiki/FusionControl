---
name: 五节点并行变体训练
overview: Opus 5.5 medium 出的方案（详见 docs/publishability-and-voltage-reach-zh.md 第 4 节），Meng 看过确认后由 grok-4.7-high 执行。CS 限幅保持 [-1499, 100] V；每条变体只改一个因素，以 X1 为对照，种子 0–4。训练先排三个 48 核电光云节点，nkuai 32 核其次，电信服务器 12 核只做预检和评估。Meng 已定（12-03 18:26）：c2n263 跑 D；起点用 660/680/700/720/740（D 另加 1000）；暂不开训，等他看完方案。
todos:
  - id: p0-reach-reselect
    content: grok-4.7-high 在 nkuai 和电信服务器上统计各线圈贴边占比，并按 14795 整窗在已有检查点里重挑权重（已在跑）
    status: pending
  - id: preflight
    content: grok-4.7-high 在电信服务器上给 A/B/D（或 C）分别做单测、开环回归和植物探针；确认电信服务器有 IMAS imas-e3442f6
    status: pending
  - id: variant-a
    content: grok-4.7-high 在 c2n261 训练 A（分段映射，action_bias_config 的 map 改为 PIECEWISE_MAP），种子 0–4 依次跑，每条约 14 小时
    status: pending
  - id: variant-b
    content: grok-4.7-high 在 c2n262 训练 B（线圈惩罚提前起算，_ONSET 0.90 改 0.80、_WIDTH 0.10 改 0.20），种子 0–4
    status: pending
  - id: variant-d-or-c
    content: grok-4.7-high 在 c2n263 训练 D（加 1000 ms 起点，需 Meng 同意）；不同意就跑 C（积分门按实际可达边界判断，先 2 个种子筛选）
    status: pending
  - id: nkuai-slot
    content: grok-4.7-high 在 nkuai 先完成重挑权重，再训练 C 或给领先变体补种子
    status: pending
  - id: eval
    content: grok-4.7-high 在电信服务器上对每波权重跑 14795 和 20561（IMAS，650–1150 ms）整段评估，出诊断图和相对误差图到 media/
    status: pending
  - id: decision-42h
    content: 第 3 波结束（约 42 小时）时，前 3 个种子都没有两炮 ē4 的变体停掉；A 和 B 都优于 X1 时开 A+B
    status: pending
---
