情形：代码已推送
时刻：2026-11-06 13:30:37 UTC
分支：cursor/allstarts-20561-r8-impl
提交：b16d042b792171b971be073f0daa3ea1197a0d81
基线：cursor/allstarts-20561-r7-impl @ dc0e711
工作目录：/home/nkuai/data/workarea/fc-20561-r8-impl

改动：训练只用炮 14488，验证 14795，测试 20561，起点固定 700 ms。学习率从 min(进 L2, 进 L1.5 后 4 万步) 起，由 3e-4 线性降到 1e-4，再降到 60 万步的 3e-5。L1 起回合长度 500 步，控到 1200 ms，强制晋级失败率上限 0.30。表目标比例 0.50。

没有推 main，没有合并，没有动 cursor-worker，没有改 /home/nkuai/data/workarea/fc-20561-r8-plan。
