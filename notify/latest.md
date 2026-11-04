情形：代码已推送
时刻：2026-11-04 21:25:40 UTC

分支：cursor/allstarts-20561-r4-impl
提交：0c06133526bfecb271e199cac8b5d6a8dcadd8f4
仓库：https://github.com/meng-wiki/FusionControl/tree/cursor/allstarts-20561-r4-impl
基线：cursor/allstarts-20561-r3-impl 的 dbda0d2
比较：https://github.com/meng-wiki/FusionControl/compare/cursor/allstarts-20561-r3-impl...cursor/allstarts-20561-r4-impl

按第 4 轮方案改了三处：时间平滑改成带死区的铰链（δ=0.12，λ_T=1.0），强制晋级改为满 9 万步且最近一次未存活率 ≤ 0.25，四路 wide_bad 从 0.160 放到 0.250。训练还没开。

没有动 cursor-worker 和别的会话。没有重开 p20561_s0_5059668c、p20561r2_s0_6b71a275、p20561r3_s0_2a4b6d44。没有推 main，没有合并 notify。
