非对称评论家和早期破裂回放已经在 nkuai 上开训。第 3 轮已完成。预计约 22 小时。

- Draft PR：https://github.com/meng-wiki/FusionControl/pull/9
- 分支 cursor/asymmetric-critic-9941，提交 3177a01，叠在回放提交 2a55dda 上
- 策略仍只读 22 维误差。价值网络另看线圈电流、真实误差、剩余步数和起点偏置
- 测试 134 通过，1 跳过
- 种子 0，938 轮，900480 步，32 plant，回放概率 0.25
- 训练日志：/home/nkuai/data/workarea/dina-asym-critic-results/train.log
- 结果目录：/home/nkuai/data/workarea/dina-asym-critic-results/DINA_RAY/asymcritic_s0_5ec140df
- 评估在单独 watcher 里，4 台 plant，每个检查点做 14795 和网格。14079 留到结束
- 没有做平滑正则
