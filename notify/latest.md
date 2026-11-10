20561 第 16 轮代码已推到 `cursor/allstarts-20561-r16-impl`，提交 `1fc33ae8556d918e4309900eb30c7c2f04adcece`，基于第 15 轮 `43cf301`。没有开 PR，没有推 main。

Meng 已定：只改偏移尺度上限。尺度从 0.25 线性爬到 0.40，爬升终点仍是环境步 280000。`START_OFFSET_V` 不变。终止惩罚仍是 −600 到 −3000，同一段步数。

另外只加诊断，不进 E1、E3、best，不写 STOP，不传给 `note_fast_eval`：`bias_r0_flat_mm`、`bias_a_flat_mm`、`pf3_ttl_ms`。

其余按第 15 轮：bad 0.050，种子 0，训练炮 14488/14793/14794，验证 14795，四起点 660/700/720/740，200 步，学习率衰减起点 D=260000。植物用 `/home/nkuai/data/workarea/DINA` 的 `2457372`。结果目录 `/home/nkuai/data/workarea/dina-20561-r16-results`。训练还没启动，下一封邮件再说端口和 tmux。
