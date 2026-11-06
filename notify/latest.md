情形：代码已推送
时刻：2026-11-06 03:34:57 UTC
分支：cursor/allstarts-20561-r7-impl
提交：dc0e7116c32e9f2f12ff3cd760a637364c043358
基线：cursor/allstarts-20561-r6-impl @ 8934e97
工作目录：/home/nkuai/data/workarea/fc-20561-r7-impl

改动：平顶持续偏差只在四路目标都稳住 30 ms、且回合已过 100 ms 时扣分，门外均值清零，系数 4 改为 2。积分换回 Ip、Rmin、Rmax，截断仍是 ±5。学习率在进入 L2 之前保持 3e-4，从进 L2 的步数起再降。

没有推 main，没有合并，没有动 cursor-worker，没有改 /home/nkuai/data/workarea/fc-20561-r7-plan。
