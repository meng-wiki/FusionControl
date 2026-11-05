情形：代码已推送
时刻：2026-11-05 16:30:12 UTC
分支：cursor/allstarts-20561-r6-impl
提交：8934e9700394a57167c66f09ea8ee3a902bcece9
工作目录：/home/nkuai/data/workarea/fc-20561-r6-impl
改动：学习率按步数分段衰减（0–20 万步 3e-4，20–32 万步降到 1e-4，32–60 万步降到 3e-5）；积分改为 Ip、κ、Rmax，截断 ±5；奖励加平顶持续偏差扣分。
训练还没开。没有动 cursor-worker，没有推 main，没有改 /home/nkuai/data/workarea/fc-20561-r5-plan。
