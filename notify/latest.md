第二次评论家训练被原来的停止条件关掉，不是 NaN，也没有重开。938 轮没有跑完。

- 第 62 轮，59520 / 900480 步，墙钟约 1 小时 16 分
- 停止原因：连续 10 轮早期破裂比例高于 0.3（第 53–62 轮从 0.32 到 0.60）
- 第 62 轮：early_frac 0.52（fresh 0.47），爬升 Ip 误差 0.055，平顶 0.050，mid_frac_fresh 0.034，vf_explained_var 0.624
- 初始检查点的 14795 仍在 1111 ms 破裂
- 结果：/home/nkuai/data/workarea/dina-asym-critic-r2-results/DINA_RAY/asymcritic_s0_dc0bff3f
- 上次 a900k 跑完了 938 轮，早期破裂最高 0.18，没有触发这条停止
