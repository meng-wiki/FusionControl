情形：代码已推送
时刻：2026-11-07 08:22:56 UTC
分支：cursor/allstarts-20561-r10-impl
提交：c9f2f6412e41d2759d95dcb5de2e83aefb068b2a
目录：/home/nkuai/data/workarea/fc-20561-r10-impl
基线：d959055（cursor/allstarts-20561-r9-impl）
改动：L1 回合从 1050 ms / 350 步改回 1200 ms / 500 步；起点偏移倍率 L0 0.25、L1 0.5、L1.5 0.75、L2 1.0；学习率衰减还要等 L1.5 里 20 轮未存活率 ≤ 0.30。奖励未改。第 11 轮判读规则没有写进训练逻辑。
没有动 cursor-worker 和别的会话。
