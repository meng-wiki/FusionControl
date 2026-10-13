# allstarts 训练结果

这次跑完的目录是 `/home/nkuai/data/workarea/dina-allstarts-results/DINA_RAY/allstarts_s0_05b5c207`。训练 best、`latest/` 和 `checkpoints/tune/trial-0/checkpoint_000093/` 的 `policy_state.pkl`、`algorithm_state.pkl`、`rllib_checkpoint.json` 逐字节相同。下面的闭环图用的就是这个控制器。策略只读 22 维误差观测。控制按该目录的 `run_meta.json`：动作偏置映射是定斜率，偏置电压仍是起点那一行的单点反演电压。残差关闭，不用教师。

数字都来自各次运行的 `progress.csv` 或 `train.log`。第 6 节门槛按 `stage_gate.py` 里 `PHASE_GATES["a900k"]`（源码注明 plan section 6）：早期破裂看最后 3 万 env steps 的 `dina/early_frac` 最大值，两段 Ip 看最后 12 万步 `dina/err_ip_ramp_two_phase`、`dina/err_ip_flat_two_phase` 的均值，并且后半段均值不能比前半段高出 0.005。

## 当前算法

`run_meta.json` 记录的代码是 `600acc9a340aebdba62ff1d20a6f6ca8cd85ee5b`，`dirty=false`，路径 `/home/nkuai/data/workarea/fc-early-fix-25ac`。这是分支 `cursor/all-starts-curriculum-3bb4` 的提交，说明是「课程 L0/L1 起点放开到 660–740 全部五个」。DINA 提交是 `245737241b8c31595ca001b2f18e966bfbb91562`，同样 `dirty=false`。

| 项 | 这次 run 的实际设置 |
|---|---|
| 策略观测 | 环境向量 73 维，策略只取前 22 维。这 22 维是 v3 误差观测：绝对误差、漏积分、差分、目标变化率、上一步电压。`policy_dim=22` |
| 评论家 | `dina_asymmetric_critic`。价值网络另看线圈电流、真实误差、时间、课程、执行器随机和起点偏置；`vf_share_layers=false`，隐藏层 128×128 |
| 动作偏置 | `action_bias.map=fixed_slope`。电压 = 起点单点反演电压 + 动作 × 电压半框宽，再夹到电压框里。斜率不随偏置改变 |
| 早期破裂回放 | 代码里有这个机制。这次 `early_replay.enabled=false`，`prob=0`，没有使用 |
| 策略平滑 | 均值局部平滑，`coeff=2`，`sigma=0.05` |
| 课程 | `gated`。L0/L1/L2 的起点都是 660、680、700、720、740 ms。`curriculum.json` 里 `forced=0` |
| 截停 | `cutoff_ms=1200`，`stop_rules=true`。训练停止条件含 `dina_stop`（连续 10 轮 `early_frac` > 0.3）和 938 轮上限 |
| 教师 | `residual.enabled=false`，`base=none` |

对应代码是从下面这些提交叠上来的，allstarts 实际用的是最后一行：

| 运行 | 分支 | 提交 |
|---|---|---|
| a900k | 当时的 `main`（PR #7） | `f803f8f9f2dd9fc2bb3bb7bc987bbd4dc98fd56d` |
| 评论家 NaN | `cursor/asymmetric-critic-9941` 的父提交 | `3177a01d0f7bd14ce1a8163443a126ce323e34d3` |
| 第 62 轮早停 | `cursor/asymmetric-critic-9941` | `804efdb51a58a6034a337732ceac76f8f6639409` |
| 定斜率第 574 轮早停 | `cursor/fixed-slope-bias-map-3bb4` | `799650d4e94a34cc3dc6f61e8aa4a0c27831045b` |
| 平滑、关掉回放 | `cursor/policy-smooth-no-replay-3bb4` | `1d364a4dab51736fa7a7ef899b44c038d28b10c8` |
| allstarts | `cursor/all-starts-curriculum-3bb4` | `600acc9a340aebdba62ff1d20a6f6ca8cd85ee5b` |

## 训练过程

种子都是 0。每轮 960 步（32 个 plant × fragment 30）。

### a900k

目录 `dina-a900k-results/DINA_RAY/a900k_s0_0a3f58b4`。观测还是 22 维，没有非对称评论家，偏置映射还不是定斜率，残差关闭。

`progress.csv` 938 行，`done=True`，`timesteps_total=900480`，`time_total_s=80050.537`（22 小时 14 分）。日志 `2026-10-11 06:57:52` 写 `Training Complete!`。价值函数损失和解释方差这两列没有 NaN。

课程自己升了两级：第 70 轮、67200 步升到 0.5（当轮 `early_frac=0.01`，爬升 Ip 0.0404，平顶 Ip 0.0513）；第 224 轮、215040 步升到 1.0（`early_frac=0.09`，爬升 0.0559，平顶 0.0600）。

最后 3 万步 `early_frac` 最大 **0.18**（32 轮均值 0.145）。最后 12 万步爬升 Ip 均值 **0.055311**（前半 0.055244，后半 0.055378，差 +0.000134），平顶 Ip 均值 **0.047341**（前半 0.050727，后半 0.043955，差 −0.006771）。末轮 `early_frac=0.12`，爬升 0.0631，平顶 0.0582，`survive_800=0.89`，`disrupted=0.69`，回合回报均值 142.54。

按第 6 节，爬升和平顶 Ip 过了，早期破裂没过。14795 表任务和网格那次没有评估表。

### 评论家 NaN

目录 `dina-asym-critic-results/DINA_RAY/asymcritic_s0_5ec140df`。提交 `3177a01`：非对称评论家，策略仍只读 22 维。回放开着（`prob=0.25`）。偏置映射还不是定斜率。

`progress.csv` 写到第 52 轮就停了，`done=False`，49920 步，`time_total_s=3351.28`。第 42 轮升到课程 0.5。末行 `early_frac=0.29`，爬升 Ip 0.0536，平顶 Ip 0.0323，`vf_explained_var=0.687`（这一列在已写下的 52 行里是有限数）。

下一次 `PPO.train()` 失败。`train.log` 在 `2026-10-11 11:19:54` 记 `Trials did not complete`，异常是策略分布的 `loc` 整批为 NaN：

`ValueError: Expected parameter loc (Tensor of shape (32, 6)) of distribution Normal(...) to satisfy the constraint Real(), but found invalid values`，张量全是 `nan`。

下一提交 `804efdb` 的说明是：非有限特权观测收到截断边界，避免优势变成 NaN。

### 第 62 轮早停

目录 `dina-asym-critic-r2-results/DINA_RAY/asymcritic_s0_dc0bff3f`，提交 `804efdb`。回放仍开，`prob=0.25`。

`progress.csv` 62 行，`done=True`，59520 步，`time_total_s=4558.45`。日志：`dina_stop=1 reason=连续 10 轮早期破裂比例高于 0.3`，`2026-10-11 13:29:25` `Training Complete!`。

第 53–62 轮的 `early_frac` 是 0.32、0.37、0.44、0.50、0.55、0.58、0.60、0.58、0.57、0.52，都高于 0.3。末轮爬升 Ip 0.0571，平顶 Ip 0.0497，课程仍是 0.5（第 42 轮升上去的），`survive_800=0.48`，`disrupted=0.55`，回合回报均值 62.22。`vf_explained_var` 末行 0.624，没有 NaN 行。

### 定斜率，第 574 轮早停

目录 `dina-fixed-slope-results/DINA_RAY/fixedslope_s0_f6d33952`，提交 `799650d`：偏置映射改为定斜率，评论家特权输入列零初始化。回放仍开，`prob=0.25`。

`progress.csv` 574 行，`done=True`，551040 步，`time_total_s=47792.25`（13 小时 16 分）。同样的停止原因：`连续 10 轮早期破裂比例高于 0.3`。日志 `2026-10-12 03:24:26` `Training Complete!`。

第 565–574 轮 `early_frac` 是 0.31、0.32、0.32、0.32、0.32、0.33、0.33、0.31、0.33、0.34。末轮爬升 Ip 0.0757，平顶 Ip 0.0221，课程 1.0，`survive_800=0.64`，`disrupted=0.41`，回合回报均值 181.68。

课程：第 56 轮、53760 步升到 0.5（当轮 `early_frac=0`，爬升 0.0346，平顶 0.0249）；第 112 轮、107520 步升到 1.0（`early_frac=0.02`，爬升 0.0446，平顶 0.0506）。最后 3 万步 `early_frac` 最大 0.34。最后 12 万步爬升 Ip 均值 0.071173，平顶 Ip 均值 0.023988。没有 NaN 行。

### 中间一次：平滑并关掉回放

allstarts 的父提交不是 574 轮那次，而是 `smooth_s0_c849bb63`（提交 `1d364a4`）。这里把回放关掉（`enabled=false`，`prob=0`），并加上平滑项 λ=2、σ=0.05。定斜率保留。

`progress.csv` 83 行，`done=True`，79680 步，`time_total_s=7042.36`。停止原因仍是连续 10 轮 `early_frac` 高于 0.3。第 74–83 轮从 0.31 到末轮 **0.40**。第 63 轮升到课程 0.5（当轮 `early_frac=0`），没有升到 1.0。末轮爬升 Ip 0.0649，平顶 Ip 0.1296，`survive_800=0.55`，`disrupted=0.65`。日志 `2026-10-12 05:37:19` `Training Complete!`。没有 NaN 行。

### allstarts 跑完

目录即本文开头那个。提交 `600acc9`：L0 和 L1 的起点改成和 L2 一样的五个（660–740 ms）。定斜率、关掉的回放、平滑项、非对称评论家都留着。

`progress.csv` 938 行，`done=True`，`timesteps_total=900480`，`time_total_s=66974.183`（18 小时 36 分）。日志从 `2026-10-12 05:58:43` 到 `2026-10-13 00:39:13` 的 `Training Complete!`。日志里没有 `dina_stop=1 reason=`，是 938 轮上限停的，不是早期破裂那条规则。价值函数两列没有 NaN。

`curriculum.json`：`level=1.0`，`forced=0`。第 56 轮、53760 步升到 0.5（当轮 `early_frac=0.02`，爬升 0.0371，平顶 0.0516）；第 77 轮、73920 步升到 1.0（`early_frac=0.06`，爬升 0.0460，平顶 0.0535）。之后在 L2 上走了 826560 步。升级后 30 轮内 `early_frac` 峰值：0.5 之后是第 85 轮的 0.07，1.0 之后是第 100 轮的 0.09。L0 有限值里最大是第 2 轮的 1.0；第 10 轮 0.056，第 30 轮 0.01，第 50 轮 0.01。

## allstarts 最终结果

| 项 | 数 |
|---|---|
| 轮数 | 938，`done=True` |
| 环境步 | 900480 |
| 训练器墙钟 | `time_total_s=66974.183`（18 小时 36 分） |
| 日志起止 | 2026-10-12 05:58:43 → 2026-10-13 00:39:13 |
| 末轮 `early_frac` | 0.10 |
| 最后 3 万步 `early_frac` 最大 | 0.10（32 轮均值 0.0694；第 933–935、937、938 轮为 0.10） |
| 末轮爬升 / 平顶 Ip | 0.048601 / 0.020072 |
| 最后 12 万步爬升 Ip | 均值 0.044274；前半 0.043184，后半 0.045363，差 +0.002179 |
| 最后 12 万步平顶 Ip | 均值 0.019571；前半 0.018882，后半 0.020261，差 +0.001379 |
| 末轮 `survive_800` / `disrupted` | 0.88 / 0.21 |
| 末轮回合回报均值 | 241.96 |
| 课程 | 第 56 轮到 0.5，第 77 轮到 1.0，`forced=0`，结束时 level 1.0 |
| 回放 | 关 |

## 第 6 节门槛

训练列用上面的窗口直接对 `PHASE_GATES["a900k"]`：

| 门槛 | 要求 | allstarts | 结果 |
|---|---|---|---|
| 早期破裂 | 最后 3 万步 `early_frac` 最大 ≤ 0.10 | 0.10 | 过（取等号） |
| 爬升 Ip | 最后 12 万步均值 ≤ 0.10，且后半不比前半高过 0.005 | 0.044274，差 +0.002179 | 过 |
| 平顶 Ip | 最后 12 万步均值 ≤ 0.08，且同样不上升 | 0.019571，差 +0.001379 | 过 |

依赖评估表的项，`stage_gate.py` 要从带 `survive_full`、`ip_800_900`、`mae_ip_rel_*` 和 `split=grid` 的回合表来读。`checkpoint_000093` 下面没有这种表。`eval_watcher` 仍在追更早的检查点（本文写作时 val 写到 `checkpoint_000044` 附近），`eval_node/best.json` 指向的是它当时选中的 `checkpoint_000031`，不是训练 best，不能拿来当第 6 节。

因此这些项没有对 best 单独统计：

- 14795 表任务 800–900 ms 平均 Ip ≥ 450 kA
- 表任务爬升 / 平顶 Ip MAE ≤ 0.08 / ≤ 0.05
- 网格爬升存活 ≥ 0.90、全程存活 ≥ 0.80
- 网格爬升 / 平顶 Ip MAE ≤ 0.08 / ≤ 0.06
- 网格形状：爬升 Rmin ≤ 12 mm、Rmax ≤ 50 mm、κ ≤ 0.08；平顶 Rmin ≤ 10 mm、Rmax ≤ 40 mm、κ ≤ 0.06

无噪声 14795 表任务这一条，best 诊断从 700 ms 控制到 1200 ms，498 步，结束时刻 1200 ms，没有破裂。这只说明这一条存活，没有写成上面那些 MAE 和 800–900 ms Ip。

## 验证集和测试集

划分以这次运行所用代码 `evaluate_suite.py`（提交 `600acc9`）为准。这次 `eval_watcher` 的参数是 `--val-split table14795_clean --grid-every 5`。

- **验证**：`table14795_clean`。炮 **14795**，表任务，无噪声，起点 700 ms，走到 1200 ms，一条。
- **测试**：`split=test`。炮 **14079**，400 kA 表任务，起点 700 ms，走到 1200 ms。代码里这一 split 还有噪声种子 1 和 2；下面的图是无噪声、确定性策略的那一条。
- **网格不在验证集里。** `split=grid` 是另一套：5 个平顶电流 × 3 个形状 × 5 个起点，共 75 条，炮号仍是 14795，由 watcher 每 5 个检查点另跑。不画进验证图。

代码里另有一个更宽的 `split=val`（`VAL_SUITE`）：14795 表任务的无噪声一条和噪声种子，加上 3 条 two-phase 和 1 条 own_experiment，炮号都是 14795。这次 watcher 没有用这个 split。验证集里没有 14795 以外的炮，所以没有再开 plant。

14079 的 κ 目标：750 ms 之前为 1.5，750 ms 及以后为 1.7（`ka400_14079_target`）。诊断图里的目标曲线就是这个台阶。

## 诊断图

best 控制器，时间轴 700–1200 ms。测量和目标都有 Ip、Rmin、Rmax、κ，下面是六路电压。图是原先对这个 best、这个时间窗画的，这里直接收入仓库。没有新开 plant，也没有动仍在 5600–5603 上的 `eval_watcher`。

| 图 | 炮 | 划分 | 结束 | 破裂 |
|---|---|---|---|---|
| [allstarts-14795-control.png](allstarts-14795-control.png) | 14795 | 验证 | 1200 ms | 否 |
| [allstarts-14079-control.png](allstarts-14079-control.png) | 14079 | 测试 | 1200 ms | 否 |

![14795 验证，1200 ms，未破裂](allstarts-14795-control.png)

![14079 测试，1200 ms，未破裂](allstarts-14079-control.png)
