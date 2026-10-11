新方案已开训：偏置映射改成定斜率。前 3 轮 loss 有限。预计仍约 22 小时，除非再次被早期破裂停止条件关掉。

- 上次第 62 轮被停，是 L0 升到 L1 时的冲击。a900k 在同一次升级也到过早期破裂 0.36
- 主改动：v = clip(b + a·半框宽, lo, hi)。b 仍是起点单点反演电压
- 次要：评论家特权输入从 0 开始学
- 回放和评论家保留。停止规则和 22 维误差观测没改
- Draft PR：https://github.com/meng-wiki/FusionControl/pull/10
- 日志：/home/nkuai/data/workarea/dina-fixed-slope-results/train.log
- 结果：/home/nkuai/data/workarea/dina-fixed-slope-results/DINA_RAY/fixedslope_s0_f6d33952
