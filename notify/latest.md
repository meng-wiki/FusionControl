按 A 阶段结果改了一处算法：复位时按 0.25 的概率回放曾经在 80 步内破裂的工况。奖励、观测、目标和判据都没动。还没有重新训练。

- 分支 cursor/early-disruption-fix-25ac，提交 2a55dda
- 原因：L2 里早期破裂回合只占 1.7% 的训练步，每个 batch 平均 0.34 个破裂终止；最后 3 万步 early_frac 最大 0.18，门槛是 0.10
- 两段 Ip 误差已经过关（爬升 0.055、平顶 0.047），这次不改跟踪目标
- 测试 132 通过，1 跳过
- Draft PR：https://github.com/meng-wiki/FusionControl/pull/8
- 要不要用这个分支跑下一次训练，等你决定
