误差积分已改成真积分，新训练已开跑。第 1 轮 loss 有限。

- Draft PR：https://github.com/meng-wiki/FusionControl/pull/11
- 分支 cursor/error-integral-obs-63f9，提交 444c012
- 积分时间常数 50 ms，泄漏 1000 ms，状态截断 ±5。维数仍是 22
- 测试 157 通过，1 跳过
- 种子 0，938 轮，32 plant，回放关闭，定斜率
- 训练 tmux dina-integral-train，pid 458916
- 日志：/home/nkuai/data/workarea/dina-integral-results/train.log
- 结果：/home/nkuai/data/workarea/dina-integral-results/DINA_RAY/integral_s0_d7eb801a
- 评估做 14795，网格每 5 个检查点一次。14079 这次训练期间不跑
