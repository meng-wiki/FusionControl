情形：代码已推送
时刻：2026-11-04 13:23:33 UTC

分支：cursor/allstarts-20561-r3-impl
提交：dbda0d2bfd1576d9e0ab68a4ec7cd9dc7b3d1e5d
仓库：https://github.com/meng-wiki/FusionControl/tree/cursor/allstarts-20561-r3-impl
基线：cursor/allstarts-20561-r2-impl 的 d819437
比较：https://github.com/meng-wiki/FusionControl/compare/cursor/allstarts-20561-r2-impl...cursor/allstarts-20561-r3-impl

按第 3 轮方案改了四路等权奖励（bad 0.050、wide_bad 0.160，权重 1/1/1/1）、课程（L0 未存活率 0.20，强制晋级 6 万步）、均值动作时间平滑（λ_T=2.0），并在复核进线程池之前先导入 ray.rllib、串行装好策略。训练还没开。

没有动 cursor-worker 和别的会话。没有重开 p20561_s0_5059668c 和 p20561r2_s0_6b71a275。没有推 main，没有合并 notify。
