A 阶段已提交到天河 cp6，作业 11953522，正在排队（优先级）。还没开始跑。

- 10 个节点：9 训练 + 1 评估。训练 460 个 plant（头节点 44，其余 8 个节点各 52）。评估 52 个 plant 只在第 10 个节点
- batch 13800，minibatch 460，fragment 30，65 轮，共 897000 env steps，seed 0
- 不用教师；偏置用起点单点反演电压
- 代码 f803f8f（PR #7，含 PR #6）
- 日志：/fs2/home/mengweiqi/work/tianhe/logs/a90_11953522.out
- 作业目录：/fs2/home/mengweiqi/work/tianhe/runs/job_11953522/
- 跑起来之后预计 2.5–4 小时。结束或失败时再发一封
