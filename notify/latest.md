20561 第 16 轮训练已经启动，留在 tmux 里。现在还没有快验，也没有早停。

- 分支 `cursor/allstarts-20561-r16-impl`，提交 `1fc33ae8556d918e4309900eb30c7c2f04adcece`
- 运行目录 `/home/nkuai/data/workarea/dina-20561-r16-results/DINA_RAY/p20561r16_s0_f33198d5`
- 训练端口 `127.0.0.1:6610-6641`，快验端口 `127.0.0.1:6642-6645`，植物 36 个，都在 `/home/nkuai/data/workarea/DINA` 的 `2457372` 上。`DINA_PLANT_ROOT` 没有设置。
- tmux：`dina-20561-r16-train`、`dina-20561-r16-eval`、`dina-20561-r16-monitor`
- 偏移尺度 0.25 → 0.40，爬升终点仍是环境步 280000。终止惩罚 −600 → −3000。种子 0，四起点 660/700/720/740。
- 没有开 PR，没有推 main，没有动 `cursor-worker`，没有重开第 13 到 15 轮。
