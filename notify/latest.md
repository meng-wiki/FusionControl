20561 第 19 轮训练已经启动，留在 tmux 里。现在还没有快验，也没有早停。

开训前预检只看第 480 轮检查点。三路平顶积分门打开比例 ip=1.0000，rmin=1.0000，rmax=1.0000，不是都 < 0.2，所以种子 0 从头开训。

- 分支 `cursor/allstarts-20561-r19-impl`，提交 `0dde6ded4f96de46fe976dc550c86d572f9c6350`
- 运行目录 `/home/nkuai/data/workarea/dina-20561-r19-results/DINA_RAY/p20561r19_s0_71e13b83`
- 训练端口 `127.0.0.1:6686-6717`，快验端口 `127.0.0.1:6718-6721`。`run_meta.json` 里是这 32 个训练端口。植物在 `/home/nkuai/data/workarea/DINA` 的 `245737241b8c31595ca001b2f18e966bfbb91562` 上。`DINA_PLANT_ROOT` 没有设置，没有用 IMAS。
- tmux：`dina-20561-r19-train`、`dina-20561-r19-eval`、`dina-20561-r19-monitor`。监督只读，不写 STOP。
- 种子 0，没有热启动，没有 `DINA_INITIAL_CHECKPOINT`。四起点 660/700/720/740。460800 步之前与第 17 轮相同；从这一步起 CAPS 不再扰动积分列，学习率仍取 3e-5。
- 本轮不跑 14795 正式复测，也不跑 20561。
- 没有开 PR，没有推 main，没有动 `cursor-worker`，没有重开第 16、17、18 轮，没有杀已有 plant。
