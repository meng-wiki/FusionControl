非对称评论家这次训练在第 53 轮失败退出，没有跑完，也没有重开。

- 墙钟 58 分，停在 49920 步（第 52 轮）
- 第 53 轮学习时策略均值变成 NaN，Normal 的 loc 全部非法
- 第 52 轮：early_frac 0.29，爬升 Ip 误差 0.049，平顶 0.032，mid_frac_fresh 0.042，vf_explained_var 0.687
- 初始检查点的 14795 在 1111 ms 破裂，没活到 1200 ms
- 结果仍在 /home/nkuai/data/workarea/dina-asym-critic-results/DINA_RAY/asymcritic_s0_5ec140df
- 正在查 NaN 原因。确认是数值问题后，会用同一配置重开，不改算法
