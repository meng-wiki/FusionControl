情形：代码已推送
时刻：2026-11-05 04:11:23 UTC

分支：cursor/allstarts-20561-r5-impl
提交：a02f2eef86a77cc6a7e623ee8bd52b38bd92e01c
仓库：https://github.com/meng-wiki/FusionControl/tree/cursor/allstarts-20561-r5-impl
基线：cursor/allstarts-20561-r4-impl 的 0c06133526bfecb271e199cac8b5d6a8dcadd8f4
比较：https://github.com/meng-wiki/FusionControl/compare/cursor/allstarts-20561-r4-impl...cursor/allstarts-20561-r5-impl

按第 5 轮方案改了三处：策略观测在 25 维后面加 Ip、Rmin、Rmax 三路条件积分（τ_I=100 ms，不泄漏，回合清零，κ 不加），变成 28 维；L1.5 每个回合跑到 1200 ms（起点 660/740 对应 540/460 步）；强制晋级改回 6 万步，失败率上限 0.25 保留。训练还没开。

没有动 cursor-worker 和别的会话。没有重开 p20561r4 及更早的运行。没有改 /home/nkuai/data/workarea/fc-20561-r4-impl。没有推 main，没有合并 notify。
