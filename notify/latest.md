新方案代码在天河 debug6 上用真实 DINA 联调通过，等你决定是否开始 A 阶段训练。

- PR #7：https://github.com/meng-wiki/FusionControl/pull/7 （draft，未合并）；PR #6 镜像：https://github.com/meng-wiki/FusionControl/pull/6
- 单节点：120 项测试通过；val/14079/grid 短回合正常（22 维误差观测、截停正确）；1 轮 PPO 29 s
- 2 节点：跨节点 plant 连接双向可用；1 轮 PPO 28 s
- 五个起点存点已就绪；RESET 2.0–2.9 s
- 714 ms 后约 3 s/步与线程无关；绑核收益很小（28 plant 时约 0.5%）
- cp6 不限时，最多 10 节点
