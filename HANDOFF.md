# 交接说明（临时）

本文是给**新 Project** 的交接。旧 Project 的对话和 Context 不会自动带过来。读完本文即可继续，不必回看旧对话。

做完交接后可以删除本文件。它不是论文材料。

- DINARL（本仓库，训练机上的目录名是 `FusionControl`）PR：[meng-wiki/DINARL#1](https://github.com/meng-wiki/DINARL/pull/1)，分支 `cursor/rl-v3-pf34-teacher-79c1`（基于 `569d3a4`）。
- DINA 的配套改动**还没推上去**。补丁在 `projects/exl_50u/envs/DINAmodel/patches/0001-dina-plant-v3.patch`，打在 DINA 的 `01e1c811723bb1c2ffa164f047fd3b9603dcda6d` 上。推送步骤见第 7 节。
- 运行文档：`projects/exl_50u/dina_control/测试说明.md`、`projects/exl_50u/dina_control/训练说明.md`。DINA 侧说明在补丁里：`python/exl-50U/README_RL_plant.md`。

---

## 1. 要做成什么

Meng 在准备一篇学术论文：模拟器已经调好，现在用它训练托卡马克等离子体的 RL 控制器。当前问题是**泛化不够**，不是再去怀疑测试炮本身。

| 用途 | 数据 |
|---|---|
| 训练 | 3 炮 500 kA（14488、14793、14794） |
| 验证 | 1 炮 500 kA（14795） |
| 测试 | 1 炮 400 kA（14079）。Meng 已确认这炮在模拟器里可信，**封存到最后，只对最终选出的检查点测一次**，不要用它挑模型，也不要每次训练结束自动评它 |

训练机上两个仓库并列：

```
work/
├── DINA/            # https://github.com/meng-wiki/DINA.git
└── FusionControl/   # https://github.com/meng-wiki/DINARL.git
```

路径按这个相对布局解析，可用 `DINA_ROOT` 覆盖。不要写死绝对路径。

一次完整训练约 **20 小时**（实测约 8 分钟一轮，不是早先估的 14 小时）。任何算法改动都要先过冒烟和小样本判据，**判据没过不要启动完整训练**。

回复 Meng 用简体中文。

---

## 2. 已经确定的结论（按轮次）

### 2.1 最初的诊断

最终旧策略取自 `results/DINA_RAY/EXL_50U_DINA_RL_ray_trainer_20260927_0714` 第 90 轮 `best_eval`（下文叫 v1 教师 / `0714`）。

- 验证炮 14795：走满 200 步，Ip 平均相对误差 2.4%（训练时 0.92% 的 2.6 倍），总分 16075，低于同一轮任何一个训练回合（最低 16523）。
- 测试炮 14079：约 30 步（约 730 ms）破裂。Ip 比目标高约 10%，κ 高约 20%，PF1/PF2 一开始就打到 +230 V。14079 没有逐步结果文件，这几个数是从图上读的。
- **主因**：三个训练炮和验证炮跟的是同一张 500 kA 控制表。观测里的目标只起时钟作用，策略学的是“按时间出电压”，不是按误差纠正。三次独立训练都把 14079 的 κ 推向 1.83–1.9（控制表的值），而 14079 的 κ 目标只有 1.5–1.7。
- 验证分越高，测试越差：验证分 6315、9375、16075 的三个策略，在 14079 上大约撑 90、115、30 步。用 14795 挑模型，挑到的是对 500 kA 表过拟合最深的那个。
- 训练分布太窄：没有物理参数随机化。14079 的 Ip 目标除以 500 kA 约 0.59，训练范围是 0.8–1.0。Ip 观测只除以常数 500 kA，没有按目标归一化。
- 评估时把噪声和 4 ms 延迟一起关了（旧代码 `dina_simulator.py` 附近），测的是另一套观测动力学。
- `test_runner.py` 里 Ip 误差单位算错了。最终策略是三段热启动接出来的，中途改过奖励和超参，只有一个种子，没有 PID / 前馈基线。这些撑不起论文结论。

### 2.2 第一轮 S1 / M1（提交 `7f49dc8`，方案 v1 落地后）

- S1 第二次 22 项检查全过，226 s。第一次失败是方案里两个参考值写错，Meng 已改对：参考 Ip 序列对应的是电压盒中点（CS ≈ −700 V），不是 0 V；680 ms 起点的第一帧是 682 ms。
- M1 **没有**通过继续条件。5 条里只满足价值函数解释方差 0.86。每步得分 35.7（门槛 55）；第 20 轮后早期破裂 9–21%（门槛 10%）；500 kA 表任务 Ip 误差 37.9%（门槛 8%）。后面的完整训练没有启动。这些绝对门槛当时定得过高，没有参照历史从头训练曲线。
- **策略学会了活下来，没学会跟踪。** 回合长度 89 → 约 173，走满比例 6% → 79–84%，训练 Ip 误差反而从 12% 涨到 19–22%。验证时 CS 停在 +35 到 +88 V，Ip 从 350 kA 降到约 255 kA，κ 降到 1.35，Rmin 贴着约 0.275 m。
- 原因：CS 从 0 V 起步，探索只有约 ±160 V，而 v1 实际用 −240 到 −420 V；破裂惩罚 −1000 约等于 30 步奖励，降电流保命更划算；锚定目标没有限制爬升率，L = 0.5 时约 70% 的目标要求峰值超过 1.5 kA/ms，v1 最好约 1.35 kA/ms。
- 代码问题：课程升级门槛“每步 70 分”按奖励函数达不到（形状误差把得分压在约 53 以下），课程会永远停在 L = 0；`run_campaign.sh` 在 M1 通过后会跳过 M2/M3 直接开 10 个完整训练；每次训练结束仍自动评 14079；`run_meta.json` 记的是旧提交 `9a96f1e`，实际代码是之后才提交的 `7f49dc8`。

### 2.3 第二轮（提交 `569d3a4`，方案 v2 落地后）

两种 CS 先验的 10 轮短训都没过判据，流程按设计停下。

v2 里已经生效的：破裂惩罚随课程变化（L = 0.5 时 −600）、爬升率限制公式、CS 均值偏置、14079 封存、`run_meta` 记录未提交改动、按目标模式分组的指标。相对课程门槛没检验到，因为这轮把课程固定在 0.5。

**这轮先验测试不成立**，两个探针给了错参数，设计缺陷在 v2 方案 §5.2，不是 Meng 实现错了：

- `r_max` 被冻结在 **2.74 kA/ms**（`probes.py`），先验应是 1.2。它来自一组几乎全部破裂的恒定 CS 探针（其余线圈 0 V）。按这个值，限制只对约 17% 的目标起作用，70% 的峰值仍超过 1.5 kA/ms。
- 雅可比探针的基线形状 PID 本身几乎无效（`baseline_pid.py` 增益 25–40 V/m，0.05 m 误差只出约 2 V，符号也没辨识过）。测出的形状增益高达 ±4840 V/m，24 个 PID 回合全部破裂，PID 残差因此被否决。

失败模式和第一轮相反：**先验把 Ip 推上去了，等离子体随即外移破裂。**

- CS 偏置 −300 V 和 −450 V：第 10 轮早期破裂 0.89 和 0.77（上一轮 0.21），回合约 55 步；验证分别在第 50、26 步破裂。
- 爬升段 CS 平均 −242 V 和 −379 V，回合末 Ip 410–460 kA，说明先验确实把电流推上去了。
- 图上 CS 约 −240 V，PF 全在 0 附近，Rmax 从 1.28 m 外移到 1.35 m，约 736 ms 失控，751 ms 破裂。
- v1 教师在同一段 PF1-2 约 +80 V、PF7-8 约 −60 到 −105 V（读图，精度有限）。
- 结论：**只给 CS 先验、PF 不配合，不行。** 必须用教师提供耦合的 CS+PF 先验。

另外：

- 行为克隆回退把 8 维 v1 教师按 28 维配置加载，被维度检查拒绝，实际没执行。
- v1 参照组只在有胜者之后才跑；参照缺失时判据直接放行（当时的 `stage_gate.py`）。这条判据当时是虚设。
- 不含终止惩罚的每步得分按回合平均，没有按步数加权。

### 2.4 读过 DINA 仓库之后（只读，DINA `01e1c81`）

- **PF3/PF4 在实验和模拟器校准里是有意全程断开的**（`gen_full_inputs.py` 约 245–256 行，电阻 1e10 Ω/N²，`volt.dat` 对应列为 0，文件头有 “disconnect → 0”；`run_exl50u_full.py` 约 99–115 行同样设置）。实验里这两路电流约为 0。
- **Meng 的决定（覆盖“训练时也保持断开”的建议）：校准和实验回放保持断开；训练 RL 控制器时要把 PF3/PF4 打开。** v3 已按这个做，见第 4 节。
- 物理参数**没有**固化在检查点里。`equil.txt` 只存平衡和几何（`sh.f` 约 952–1022 行）。每次 RESET 先读工作目录的 `dina_data.dat`（`dina_standalone_init.f` 约 311–588 行），之后才读检查点（约 838–846 行）。所以可以在 RESET 时改写会话里的 `dina_data.dat` 做物理随机化，不必离线生成变体库。
- 700 ms 以后仍起作用、适合随机化的：Te 表、ne 表、ECCD 表、锯齿阈值 `q_threshold`、电阻率系数。`tpl_ramp_ka` 只在 550 ms 之前起作用，**不要**放进随机化列表。
- 本机 `plant_server.py` 和 DINARL Docker 副本在 v3 之前逐文件一致。RESET 原本支持 `shot`、`checkpoint_ms`、`vs_pid_scale`、`variant`；DINA 里没有变体目录，`variant` 实际没用。
- `plant_server.py` 是 2026-10-08 04:52 才第一次提交进 DINA 的。更早的 M1 / M1' / S1+ 用的是 Meng 本地未提交版本，`run_meta` 只记了 DINARL 的提交号。v3 改为两个仓库都记。
- 多起点检查点：`DINA/python/exl-50U/prepare_plant_checkpoints.sh 660,680,700,720,740`。每炮从 0 ms 起用实验反演电压开环跑 745 步，一次写出 5 个时刻。仓库里没有耗时记录；按每步约 1 s 估算，五炮串行约 1 小时，并行约 15 分钟。这些起点在同一条实验轨迹上，物理多样性靠 `dina_overrides`。
- **高危，v3 已修**：旧 plant 每次 RESET 会删除 `DINA_RUN_DIR` 指向的目录（`plant_server.py` 约 149–151 行）。DINARL 用同一个变量存训练结果目录，并会传给 plant。谁先设了这个变量再启动 plant，第一次 RESET 就会删掉整个结果目录。以前没出事，只是因为 plant 启动得更早。**不要在 shell 里 export `DINA_RUN_DIR`。**

---

## 3. 当前代码在哪个分支

### 3.1 DINARL（已推送）

分支 `cursor/rl-v3-pf34-teacher-79c1`，相对 `main`（`569d3a4`）三个提交：

| 提交 | 说明 |
|---|---|
| `dca8cb1` | v3 算法：PF3/PF4 开关、教师残差与蒸馏、`dina_overrides`、两仓库版本记录 |
| `57c6f15` | 中文 `测试说明.md`、`训练说明.md`，README 指向它们 |
| `a329127` | 写入本机 S0 / S1 / 小型 M0 的结果 json |

`main...HEAD` 的改动（+2218 / −597，25 个文件）：

| 文件 | 做什么 |
|---|---|
| `projects/exl_50u/dina_control/default_ray.py` | `DINA_ROOT`、`plant_env()` 去掉 `DINA_RUN_DIR`、PF3/PF4 开关和限幅、教师残差配置 |
| `dina_simulator.py` | 教师电压（PF3=PF4 置 0）、残差合成、死通道、物理随机化采样 |
| `obs_v2.py`、`obs_scales.json` | 接通 28 维 / 断开 26 维；PF3/PF4 尺度改为实测 2073 / 2080 A |
| `bc_pretrain.py` | **新增**。DAgger 蒸馏。删除旧的 `behavior_clone.py` |
| `probes.py` | 重写。探针一律以教师为基线 |
| `stage_gate.py`、`run_campaign.sh` | 参照组先跑，缺失即不通过；相对路径 |
| `train.py`、`train_callback.py`、`profiles.py` | `--residual teacher`、`--init-from-bc`、`--pf34`、两仓库 `run_meta`、按步加权的 `per_step_clean` |
| `evaluate_suite.py`、`smoke_pipeline.py`、`surrogate_plant.py` | 评估与冒烟和训练配置对齐 |
| `projects/exl_50u/envs/DINAmodel/docker/context/python/exl-50U/plant_server.py` | Docker 副本与 DINA 侧 plant 同步 |
| `projects/exl_50u/envs/DINAmodel/patches/0001-dina-plant-v3.patch` | DINA 补丁（见第 7 节） |
| `projects/exl_50u/dina_control/测试说明.md`、`训练说明.md` | 给 Meng 的运行文档 |
| `tests/.../test_v3_algo.py` | 新增 15 项测试 |
| `results/DINA_RAY/campaign_v3/local_check/` | S0、S1、小型 M0 的 json 结果 |

### 3.2 DINA（只在旧机器本地，未推送）

本地提交 `49ac25b6341856c2e6332a0aab531bea42acf900`，基于 `01e1c81`，分支名 `cursor/plant-overrides-pf34-79c1`。只改两个文件：

- `python/exl-50U/plant_server.py`：工作目录改为 `DINA_PLANT_WORK_DIR/run_<pid>`，不再读 `DINA_RUN_DIR`；RESET 参数 `dina_overrides`、`pf34_connect`、`pf34_res_ohm`。
- `python/exl-50U/README_RL_plant.md`：DINA 侧说明。

GitHub 上还没有这个分支。旧 Project 的云端环境只登记了 `meng-wiki/DINARL`，令牌推 DINA 一直是：

```
remote: Permission to meng-wiki/DINA.git denied to cursor[bot].
fatal: unable to access 'https://github.com/meng-wiki/DINA.git/': The requested URL returned error: 403
```

换新机器也一样，因为新机器的令牌仍然只覆盖环境里的 DINARL。Meng 已经在 GitHub App 里加过 DINA，也准备开一个**同时包含两个仓库**的新 Project。新 Project 应能推送。推送命令在第 7 节。

**不打这个补丁的话，DINA main 上的 plant 会静默忽略 PF3/PF4 接通参数，两路其实仍然断开。** S1 的 `pf34_connected_in_plant` 会失败。

---

## 4. v3 算法（当前要接着做的版本）

相对 v2 / 第三轮草案的变化：

| 项 | 之前 | v3 |
|---|---|---|
| 先验 | 只偏置 CS，或 PID 残差。第二轮实测：电流上去后外移破裂 | **v1 教师**提供耦合的 CS+PF。方式 T：教师残差。方式 BC：DAgger 蒸馏后再 PPO |
| PF3/PF4 | 草案里曾准备从动作/观测里删掉（26 维） | **RL 训练、验证、测试默认接通**（28 维，6 维动作都有效）。校准、实验回放、生成检查点保持断开 |
| `r_max` | 恒定 CS 探针给出的 2.74 kA/ms（错的） | 从教师**存活**回合统计，先验 1.3 kA/ms，上限 1.5 |
| 物理随机化 | 离线变体库 | RESET 时 `dina_overrides` 改写会话中的 `dina_data.dat` |
| plant 目录 | RESET 删除 `DINA_RUN_DIR` | `DINA_PLANT_WORK_DIR/run_<pid>`；客户端启动 plant 时去掉 `DINA_RUN_DIR` |
| 参照组 | 有胜者才跑；缺失则判据放行 | **最先跑**；缺失则不通过 |
| `run_meta` | 只记 FusionControl | 两个仓库的提交号、是否有未提交改动、diff |

### 4.1 PPO（RLlib 2.52，旧 API 栈）

`lr` 3e-4（热启动续训 2e-4）；γ 0.99、λ 0.95（500 步阶段 γ 改为 0.995，**【需实测】**）；`clip_param` 0.2；`kl_target` 0.01，`kl_coeff` 初值 0.2、下限 0.01；`vf_loss_coeff` 0.25，`vf_clip_param` 1e4；`entropy_coeff` 0；`grad_clip` 10；batch / minibatch / epoch = 6000 / 200 / 10（30 worker × 200 步）；log σ 初值 log 0.2，上限 log 0.35，下限 log 0.05，**BC 初始化时用 log 0.1**；策略和价值网络都是 [64, 64] tanh，不共享，`free_log_std`；`reward_scale` 0.01。

电压盒（CS、PF1-2、PF3-4、PF5-6、PF7-8、PF9-10）：CS [−1499, 100] V；PF 依次 ±230、±172（`DINA_PF34_VLIM`）、±172、±348、±348 V。

### 4.2 方式 T：教师残差

\[
u_t = \mathrm{clip}\Big(\mathrm{rescale}(\pi_T(o^{v1}_t)) \odot m_{34} + \Sigma a_t,\; V^{lo}, V^{hi}\Big)
\]

- \(o^{v1}\) 是教师训练时的 8 维观测：测量和目标的 Ip/500、Rmin、Rmax、κ。测量带延迟和噪声。
- \(m_{34}\) 把教师的 PF3=PF4 输出换成 0 V。教师是在这两路断开时训练的，它这一路的输出没有意义。
- \(\Sigma = \mathrm{diag}(150, 40, 30, 30, 60, 60)\) V。断开 PF3/PF4 时第三项为 0。
- 每个 worker 用 `Policy.from_checkpoint` 加载一次教师，并检查输入是 8 维。
- 教师路径默认：`results/DINA_RAY/EXL_50U_DINA_RL_ray_trainer_20260927_0714/best_eval/policies/default_policy`（`DINA_TEACHER` 可覆盖）。这个目录在结果里，不一定在 git 中；训练机上要有 `0714` 的检查点。

### 4.3 方式 BC：DAgger 后接 PPO

- 第 0 轮：执行教师输出加 \(\mathcal N(0, 0.1^2 I)\)，标签是教师输出（PF3=PF4 为 0 V）。
- 第 k ≥ 1 轮：执行学生，标签仍是教师。
- 数据：三炮训练炮、table 目标、700 ms 起、200 步、不加噪声但保留延迟。每轮 30 回合，3 轮约 1.8 万样本。
- 损失是加权 MSE，W = 1。Adam 1e-3，200 epoch，batch 256，15% 做验证。
- 学生网络和 PPO 策略同结构，`state_dict` 可以直接载入。载入后 log σ 设为 log 0.1。
- 验收：最后一轮 R² ≥ 0.8；学生在 14795 表任务上闭环存活 200 步，800–900 ms 的 Ip ≥ 450 kA。

### 4.4 观测 v2（接通时 28 维，无时间特征）

| 维 | 内容 |
|---|---|
| 0–3 | 相对误差 \((\hat y - y^*)/y^*\)，Ip、Rmin、Rmax、κ，clip ±1 |
| 4–7 | 目标变化率，τ = 50 ms，clip ±1 |
| 8–10 | 形状目标，相对中心 (0.295, 1.265, 1.685)、半宽 (0.025, 0.065, 0.235) |
| 11–21 | 11 路线圈电流 / 尺度，clip ±5。断开 PF3/PF4 时去掉第 3、4 路，变成 26 维 |
| 22–27 | 上一步动作 |

训练噪声：Ip 6 kA，Rmin 5 mm，Rmax 3 cm，κ 0.03。延迟 4 步，**评估也保留**。评估只关噪声。

### 4.5 奖励

各通道先把相对误差变成 0–1 的代价，再按权重和指数做加权，每步最高约 100 分（实现见 `dina_control` 里现有奖励函数；v3 没有改公式，只改了终止惩罚和汇总方式）。

| 通道 | good | bad | wide_bad | 权重 |
|---|---|---|---|---|
| Ip | 0 | 0.06 | 0.25 | 1.5 |
| Rmin | 0.001 | 0.1 | — | 1.0 |
| Rmax | 0.002 | 0.1 | 0.3 | 1.5 |
| κ | 0.005 | 0.2 | — | 1.0 |

破裂惩罚 \(r_{term}(L) = -200 - 800L\)（L = 0.5 时 −600，评估时固定 −1000）。`per_step_clean` 按**步数**加权，不是按回合平均。

### 4.6 目标

`anchored_random` 70%、原控制表 15%、各炮自己的实验目标 15%。14079 只用 `fixed`，且不参与训练。

锚定目标用 smoothstep，从 reset 时的实测值过渡到随机平顶。平顶 Ip 缩放随课程从大约 0.95–1.05 扩到 0.70–1.10，这样 400 kA（0.8 倍）落在训练范围里。

\[
T_{ip} = \max\big(U[60,140]\ \mathrm{ms},\ 1.5\,|\Delta I_p|/r_{max}\big),\quad
T_{sh} = \max\big(U[30,120],\ 0.6\,T_{ip}\big)
\]

\(r_{max}\) 由 M0 从教师存活轨迹统计，先验 1.3，上限 1.5。不要再用恒定 CS 探针。

### 4.7 课程（相对升级，不要再用绝对 70 分）

| L | Ip 缩放 | 形状范围占比 | 起点 | 物理随机化幅度 | 步数 | 破裂惩罚 |
|---|---|---|---|---|---|---|
| 0 | [0.95, 1.05] | 0.2 | 700 ms | 0 | 200 | −200 |
| 0.25 | [0.89, 1.06] | 0.4 | 700 | 0.25 | 200 | −400 |
| 0.5 | [0.83, 1.08] | 0.6 | 660–740 | 0.5 | 200 | −600 |
| 0.75 | [0.76, 1.09] | 0.8 | 660–740 | 0.75 | 500 | −800 |
| 1 | [0.70, 1.10] | 1.0 | 660–740 | 1.0 | 500 | −1000 |

一轮达标：早期破裂 ≤ 0.10，并且（每步得分 ≥ 65，**或** 本级已训 ≥ 8 轮且得分 ≥ 本级最好的 95%）。连续 3 轮升级；一级满 25 轮强制升级并记下 `curriculum_forced`。升级后 10 轮内不因别的规则停训。

### 4.8 随机化与多起点

幅度乘课程等级 L。执行器增益 1±0.1，偏置 CS ±30 V、PF ±5 V，额外延迟 0–2 步。测量偏置 Ip ±1%、Rmin ±3 mm、Rmax ±1 cm、κ ±0.02，噪声倍数 U[0.5, 1.5]。VS PID 的 kp、kd 倍数 1±0.2。输运：Te/ne 表 ±25%，ECCD ±50%，`q_threshold` 0.935±0.055。输运随机化只有 M0 的 `dr_ok` 为真才在后面的阶段打开。

多起点 660、680、700、720、740 ms，L ≥ 0.5 才用。第一帧是起点 + 2 ms。

### 4.9 模型选择

每 10 轮存检查点，全部保留。训练结束后在 14795 的 6 个回合上挑：表任务、s = 0.8、s = 0.9（680 ms 起点）、`own_experiment`。排序：全部存活，然后平均每步得分 × 存活比例，然后 Ip MAE。`evaluate_suite --run-dir` 要读 `run_meta.json`，观测、PF3/PF4、残差和训练时一致。14079 只评最终检查点一次。

---

## 5. 已经跑过什么，没跑什么

2026-10-08，在 4 核 CPU、15 GB 内存的云主机上：

| 项 | 结果 |
|---|---|
| 单元测试 | 77 通过，1 跳过。新增 `test_v3_algo.py` 15 项 |
| S0 替代模拟器 | 通过，23 s |
| DINA 编译（副本目录，没有替换仓库里已提交的 `libdina.so`） | 成功，约 25 s。新编的 so 和仓库里的 md5 不同；重编译会让 DINA 工作区变脏 |
| S1 | 真实 DINA、4 个 plant、只用仓库自带的 700 ms 检查点。通过，223 s。包括：plant 进程里没有 `DINA_RUN_DIR`、多次 RESET 后结果目录还在、教师接通 PF3/PF4 存活 30 步 |
| 小型 M0（14795，4 个回合，不是完整的 32 plant） | 接通 PF3/PF4：教师存活 200 步，800–900 ms 平均 Ip **496.5 kA**。断开：497.4 kA。接通后感应电流 99 分位数约 2.07 kA，断开约 1e-9 A，说明开关生效。Te/ne ×0.75 和 ×1.25 各 50 步都存活。这一回合的 `r_max` 顶到了 1.5 的上限，**不能**当正式值 |

没有跑、必须在训练机上跑的：多起点检查点生成、32 plant 的完整 M0、正式蒸馏、10 轮短训以及之后所有阶段。蒸馏接 PPO 只用替代模拟器走过流程，说明不了效果。

结果 json 在 `projects/exl_50u/dina_control/results/DINA_RAY/campaign_v3/local_check/`（`s0_smoke_report.json`、`s1_smoke_report.json`、`mini_m0.json`）。

---

## 6. 还要 Meng 确认的参数

| 参数 | 当前默认 | 说明 |
|---|---|---|
| `DINA_PF34_VLIM` | ±172 V | 仓库里没有电源额定值。PF3–PF6 匝数和截面相同，PF5/PF6 就是 ±172 V；14079 实验里 PS3/4 指令到过 −159 V（14488 和 14795 里是 −60 V） |
| `DINA_PF34_RES_OHM` | 0.00277 Ω/路，23 匝 | 来自 `gen_full_inputs.py` 的 `PF_RES_OHM`。请确认实际是串联还是并联，以及电源回路电阻 |
| PF3/PF4 残差幅度 | 30 V | 短训时看动作是否经常顶满，再调 |
| `r_max` | 先验 1.3，上限 1.5 | 以完整 M0 为准 |
| 输运随机化幅度 | Te/ne ±25%，ECCD ±50%，q_threshold [0.88, 0.99] | 由 M0 的 `dr_ok` 决定开不开 |

PF3/PF4 接通后，即使电压给 0，也会作为短路回路感应出约 2 kA 电流，等离子体响应和校准时不完全一样。小型 M0 在 14795 上教师仍然稳定（496.5 vs 497.4 kA）。训练炮上还要用完整 M0 确认。若接通后教师不存活、断开后存活，主线先 `--pf34 off`，接通作为单独消融。

---

## 7. 新 Project 先做这几件事

### 7.1 推送 DINA 并开 PR

在能写 `meng-wiki/DINA` 的环境里（新 Project 应满足这一点）：

```bash
git clone https://github.com/meng-wiki/DINA.git DINA
git clone -b cursor/rl-v3-pf34-teacher-79c1 https://github.com/meng-wiki/DINARL.git FusionControl
cd DINA
git checkout -b cursor/plant-overrides-pf34-79c1 01e1c811723bb1c2ffa164f047fd3b9603dcda6d
git am ../FusionControl/projects/exl_50u/envs/DINAmodel/patches/0001-dina-plant-v3.patch
git push -u origin cursor/plant-overrides-pf34-79c1
```

然后开 DINA 的 draft PR（base `main`），描述里链接 https://github.com/meng-wiki/DINARL/pull/1 。若 `git am` 报冲突，不要改算法，先把冲突原文记下来。

推上去之后，把两份运行文档改成**直接 clone 这个 DINA 分支**（合并后改用 `main`）。补丁留着当备用，不要再作为主路径。文档最上面加一份「快速开始」：每步跑什么、大约多久、怎样算通过、之后按什么顺序进入短训和训练、哪一步要等人确认。

然后在一个全新目录里照文档做一遍：clone 两个分支、装依赖、编译 DINA、跑 S0，条件允许再跑 S1。文档和实际命令不一致就改文档再推。

### 7.2 训练机上的顺序（文档里有命令）

不要跳步。每一步的门槛写在 `测试说明.md` / `训练说明.md`。

1. S0（约 30 s）→ S1（约 5–10 分钟，4 个真实 plant）。
2. 生成多起点检查点（660–740 ms）。
3. M0：教师在 PF3/PF4 接通和断开下是否存活、`r_max`、Te/ne ×0.75 和 ×1.25 的 50 步探针、蒸馏验收。约 30 分钟。`teacher_ok` 和 `r_max_ok` 是硬条件。
4. 10 轮短训，**参照组最先跑**，然后教师残差，然后蒸馏初始化。约 4.5 小时含评估。
5. 第 10 轮判据（对照的是 v1 热启动第 10 轮：Ip 476 kA、误差 6.3%，不是从头训练）：
   - 最后 3 轮早期破裂的最大值 ≤ 0.10（第一轮 M1 是 0.21，第二轮是 0.89）；
   - 验证 800–900 ms 的 Ip ≥ 450 kA，Ip 误差 ≤ 0.08；
   - anchored 目标 Ip 误差 ≤ 0.10，且第 5–10 轮不上升（第一轮是 0.146 且在升）；
   - 按步加权的每步得分不低于参照组；
   - 伪测试 s = 0.8 存活 200 步，MAE ≤ 0.12，并且不差于参照组和教师。
6. 过了再续训到 30 轮，然后 M2、M3。完整训练每个 run 约 20 小时，必须同时满足：前面各阶段都过、配置冻结、两个仓库都没有未提交改动、Meng 明确确认。`run_campaign.sh` 不能再跳过 M2/M3。

### 7.3 论文实验（现在不要跑）

所有 RL 方法共用同一套先验，避免把“有没有先验”混进对比。A 档 19 个 run，单机约 16 天：主方法 5 种子、窄分布基线 B1 5 种子、三项关键消融（目标改回 table、观测改回 v1、去掉物理随机化和多起点）各 3 种子。另有接通 PF3/PF4 的消融（`--pf34 off`）和去掉先验的消融，各 3 种子。统计：按种子分层 bootstrap 的 95% 置信区间和 IQM，存活率用 Wilson 区间，方法间比较用 Welch t / Mann–Whitney U 加 Holm 校正。

### 7.4 不要做的事

- 不要在第 7.2 节的判据通过之前启动完整训练或 10 个种子。
- 不要用 14079 挑模型，也不要在每次训练结束时自动评它。
- 不要在校准、实验回放、生成检查点时接通 PF3/PF4。
- 不要再用恒定 CS、其余线圈 0 V 的探针去定 `r_max` 或形状增益。
- 不要把 plant 的工作目录指到训练结果目录。
- 旧 Project 的云端环境推不了 DINA。不要在那个环境里重试推送。

---

## 8. 风险回退（简表）

| 情况 | 怎么看出来 | 怎么办 |
|---|---|---|
| 接通 PF3/PF4 后教师不稳 | `teacher_ok` 为假，但断开时为真 | 主线先 `--pf34 off`，接通单独做消融 |
| 学生学不会教师 | BC 的 R² < 0.8，或闭环破裂 | 只用方式 T |
| 方式 T 仍然只会跟时钟 | 伪测试误差不低于教师 | 加大残差；论文里写成局限 |
| 改 Te/ne 后第一步就破裂 | `dr_ok` 为假 | M3 只用客户端和 VS PID 随机化，幅度降到 ±10% 再探针 |
| `r_max` 太低，目标太容易 | anchored 误差远好于 table，但 s ≠ 1 的误差大 | `r_max` 提到 1.5 |
| 课程多次被强制升级 | `curriculum_forced` ≥ 2 | 放宽得分门槛或把每级上限加到 35 轮，如实写进论文 |

---

## 9. 旧 Project 里有、但新 Project 读不到的长文

这些文件只在旧 Project 的 Context 里，**新环境访问不到**。本文已经覆盖继续工作所需的结论；只有要核对原始图表或某一行推导时才需要 Meng 从旧 Context 复制：

- `docs/rl-generalization-review.md`：第一份诊断
- `docs/rl-optimization-plan.md`：方案 v1（已被 v3 取代）
- `docs/s1-m1-analysis.md`：第一轮 S1/M1
- `docs/rl-optimization-plan-v2.md`：方案 v2（已被 v3 取代）
- `docs/s1-m1-analysis-round2.md`：第二轮分析，第 7 节是 DINA 核实
- `docs/rl-optimization-plan-v3.md`：v3 方案全文，和本文第 4 节一致，公式更全
