---
name: CEP 投稿前的下一步
overview: "Opus 5.5 只出方案，所有执行（改稿、后处理、评估、出图、训练、翻译、核对）一律交给 grok-4.7-high。依据 docs/next-steps-analysis-zh.md。已定：只用种子 0、1、2；B 不训；CS 盒 [-1499,100] V；20561 只用 IMAS、650–1150 ms；ē4 只在活满且平均 P_ΔV ≤ 2.0 时记；PID/MPC 由同事做，不占孟的算力。必须做的都不训练：盘点 → 补细筛 → 失败归因和暂态后处理 → 补图 → 中文第三稿 → 英文稿和投稿包 → 核对。中文第三稿约 12-04 21:00，英文投稿包约 12-05 23:00，孟审读后约 12-06 中午具备投稿条件，只差 PID/MPC。可选：换 best 后重跑下游、固定温度乘子的对照、DR 幅度 1.25 的训练（等 D4）。时间一律 UTC+8，起点 12-04 08:30。"
todos:
  - id: n00-inventory
    content: "grok-4.7-high｜nkuai worker｜约 1 h（08:45–09:45）｜盘点：(1) nkuai cep-v2/tables/ 下有哪些表，transient.csv 是否含种子 0–2 的 RL 行，current_margin.csv、reach_edge.csv、dv_physical.csv 在不在；(2) 名义和鲁棒性的 episodes.csv 是否存了当条抽到的物理参数（温度、密度、ECCD、q 阈值乘子），以及 V_*、I_PF*、failure_reason、线圈名这几列；(3) P0-2 挑选日志里，种子 0 的 500/800/1000/1100 轮、种子 1 的 600/800 轮、种子 2 的 200/400/500/1200 轮粗筛过了却没进细筛，原因是什么，有没有事先写定的跳过规则（例如按粗筛误差取前 k 个）；(4) nkuai、电光云 c2n261–263、电信能否拉起 dina_plant:imas-e3442f6；(5) 评估代码能否固定某个物理乘子（为 e12 准备）；(6) 推理耗时用的 CPU 型号和线程数；(7) 上一份计划的 t43（PID/MPC 接入脚本和交付规格单）是否完成；(8) 各节点正在跑和已完成的作业，避免重复。产出 internal/cep-v3/inventory.md"
    status: pending
  - id: e10-fine-screen-fill
    content: "grok-4.7-high｜电光云 6703dg62 c2n261，48 plants｜约 1 h（09:45–11:00）｜条件：n00 查明没有事先写定的跳过规则（决策点 D3 的 (b)）；如果有，就跳过本项，只把规则原文记进 inventory.md｜对上面 10 个粗筛过、没进细筛的候选，在 14795 的四个起点 660/680/720/740 ms 各跑一条整窗（共 40 条，一批），协议和原细筛完全相同。按第 3.2 节的门（五条都活到 1200 ms 且平均 P_ΔV ≤ 2.0）重新排序，写明 best 变还是不变。开跑时报预计墙钟。产出 nkuai cep-v2/eval/X1-finefill/ 和 internal/cep-v3/fine-screen-fill.md，更新 fig04_selection（重画后放 media/paper-cep/）"
    status: pending
  - id: a20-failure-attribution
    content: "grok-4.7-high｜nkuai CPU，不跑植物｜约 2 h（09:45–12:00）｜只用种子 0–2 已有的 episodes.csv：(1) 植物 1.5 倍按 client、vs_pid、dina、三者同时拆出每条失败的时刻、类别和线圈名（数据在 out-t21 和 t21-20561 的 summary/episodes）；(2) 噪声 1.5 倍、植物 1.25 倍两档的存活条数、失败时刻、类别和线圈名；(3) CS 磁通证据：dina 单独放大和三者同时放大下，以 CS 超限结束的轨迹，画 CS 电流、CS 电压、Ip 随时间的曲线，判定三件事——CS 电流是否单调逼近限流，失败前 Ip 是否仍贴着目标，CS 电压是否长时间贴在可达下限 −835.3 V；若 episodes.csv 存了抽样乘子，再看失败是否集中在低温度乘子。结论分三档写：与磁通预算一致 / 证据不足 / 证据相反；证据相反就停下来请孟定（D6）。产出 cep-v2/tables/failures_by_factor.csv、internal/cep-v3/failure-attribution.md；CS 证据图配相对误差图，放 media/paper-cep/fig18_cs_flux_*.png"
    status: pending
  - id: a21-transient-margin
    content: "grok-4.7-high｜nkuai CPU，不跑植物｜约 2 h（09:45–12:00）｜种子 0–2 名义档两炮：(1) RL 各通道超调量（物理单位）、±2%/±5% 调节时间（中位数和进入并保持的条数）；(2) 平顶段 950 ms 到窗口终点的平均偏差和最大偏差（Ip kA、Rmin/Rmax mm、κ）；(3) 各线圈最大 r=|I|/I_lim 和 r>0.9 的时间占比；(4) 各线圈 |ΔV| 的均方根和 p99（V/ms），以及噪声 0/0.5/1/1.5/2 倍下 P_ΔV 的变化表；(5) CS 停在 +100 V 的步数占比，20561 在 650–800 ms 的 Ip 上冲峰值时刻与 CS 贴 +100 V 时段是否重合。n00 已有的表直接复用，不重算。产出 cep-v2/tables/transient_rl.csv、flat_offset.csv、current_margin.csv、dv_physical.csv、reach_edge.csv，汇总写 internal/cep-v3/postproc.md"
    status: pending
  - id: f30-figures
    content: "grok-4.7-high｜nkuai CPU｜约 3–4 h（12:00–16:00）｜依赖 a20、a21；e10 换 best 时等 e11｜规格照 docs/paper-figures-and-schedule-zh.md 第 2 节，只画种子 0–2：(1) 把 media/paper-figs/fig01_loop、fig02_voltage_map 复制到 media/paper-cep/，并核对图 1 的维数（28/60/89）和图 2 的原点（14488@700 ms）；(2) 修图 7（开环的 × 移到轴外并注“不记 ē4”；图注改成“动作原点固定为 14488 在 700 ms 的反演电压”）；(3) 修图 11（补星形标记的图例；图注写明误差只在存活条上计）；(4) 新画图 8（种子 0 的线圈电压和可达区间）、图 9（种子 0 的线圈电流和 0.9/1.0 线）、图 10（开环对种子 0）、图 16（电流裕度，种子 0–2）；(5) 种子 1、2 的诊断图和相对误差图，两炮各一对，共 8 张；(6) 图 13 画占位框。每张诊断图都配相对误差图。PNG 300 dpi 加 PDF，放 media/paper-cep/，并列出路径"
    status: pending
  - id: w40-zh-draft-v3
    content: "grok-4.7-high｜不占节点｜约 6–8 h（09:45 开始，21:00 完成）｜新建 docs/cep-draft-v3-zh.md，不覆盖 v2 和 cep-paper-zh.md。(1) 改正分析文档第 3.1 节的 10 处，尤其是偏置来源：统一写成“动作原点固定为训练炮 14488 在 700 ms 的反演电压，训练、验证、测试共用，不读被评炮自己的反演电压，也不读起点之后的反演电压”；(2) 从 cep-paper-zh.md 搬第 1.1–1.2 节（相关工作）、第 2 节（DINA 和两套镜像）、第 3 节（任务、目标表、动作、观测 28/60/89、奖励、PPO 和网络、学习率、E1、域随机化、训练炮 14488/14793/14794），改成只对应种子 0–2 和 P0-2 规则，删掉只对原规则成立的话；旧稿第 5.1 节的镜像参数差表搬进第 2 节；(3) 第 3.2 节写清挑选规则改过这件事（时间、理由、原规则只看 200 步快验、最晚到 940 ms），以及 e10 的结果；种子数按 D2 当时的决定写，默认按现行偏好不提种子 3、4，备选句写进 internal/cep-v3/revision-log.md；(4) 第 5 节补 a20、a21 的表：噪声 1.5 倍和植物 1.25 倍的存活明细、失败按因子拆开、RL 暂态、平顶偏差、电流裕度、ΔV 物理量、CS 贴边；把“活到 1200/1150 ms，超出训练覆盖的 940 ms”写成一条结果；(5) 第 6 节：贡献改成工程表述（球形环全放电植物、一个策略覆盖爬升和平顶、跨镜像留出测试；事先写定的挑选和评估协议；执行器可达审计和鲁棒性边界）；局限写全（只在模拟器、一炮留出、n=3、14795 同时用于挑选、噪声 1.5 倍在训练范围内就丢轨迹、1.25 倍存活约一半、线圈只有软约束、CS 只能用到名义盒约 58%、940 ms 之后是外推、VS 由植物闭合、推理耗时不在目标硬件上）；新增一段部署路径，只写路径不写结论；CS 磁通的口径按 a20 的结论写；(6) 附录重新编号；(7) 不写优于、首次、满足实时；不写与 PID/MPC 的比较。完成后通知协调方，由协调方按 email-notify 发孟"
    status: pending
  - id: w50-en-latex
    content: "grok-4.7-high｜不占节点｜约 10–12 h（12-05 09:00–21:00）｜依赖 w40，以及孟对中文第三稿的意见｜把中文第三稿译成英文，用 Elsevier elsarticle 模板写成 LaTeX；图引用 media/paper-cep/ 的 PDF；术语表统一（survival、smoothness gate P_ΔV、ē4、held-out shot、actuator reach 等）；ē4 的定义和 2.0 门照原文，不改口径。按 CEP Guide for Authors 原文核对字数、摘要长度、图表数量和格式要求，不凭印象。产出放 fusioncontrol 仓库新分支 cursor/cep-manuscript-en-<后缀> 的 paper/cep/ 目录并开 PR，同时复制一份 main.pdf 到 docs/cep-manuscript-en.pdf"
    status: pending
  - id: w51-references
    content: "grok-4.7-high｜不占节点｜约 2–3 h（12-05 09:00–12:00，与 w50 并行）｜逐条核实参考文献：每条查到 DOI 或出版社页面，作者、年份、卷期、页码对上；查不到的删掉，正文相应改写；补 TCV（Degrave 等 2022）、KSTAR 等 RL 磁控和 DINA 验证的文献，只引用查得到的。产出 paper/cep/refs.bib 和 internal/cep-v3/reference-check.md（每条的核实链接）"
    status: pending
  - id: w52-submission-package
    content: "grok-4.7-high｜不占节点｜约 2–3 h（12-05 下午）｜依赖 w50｜Highlights（3–5 条，长度按 CEP 要求）、Keywords、Data availability、Declaration of competing interest、Declaration of generative AI use、CRediT 作者贡献、Cover letter、补充材料清单。作者、单位、基金号、是否公开代码和数据留占位，由孟填（D7）。产出 paper/cep/ 下各文件，以及 docs/cep-submission-checklist-zh.md"
    status: pending
  - id: r60-consistency
    content: "grok-4.7-high｜不占节点｜约 2 h（12-05 21:00–23:00）｜依赖 w50–w52｜中英两版逐个数字对回 cep-v2/tables 的 csv 和注明的 summary json；对照 preferences 逐条检查：只用种子 0–2；CS 盒 [-1499,100] V；20561 只用 IMAS、650–1150 ms；不满足条件的不称 ē4；动作原点写法正确；没有优于、首次、满足实时；没有“待交付”“留空”之类的句子留在投稿版（PID/MPC 未到时按 D1 改写）。产出 internal/cep-v3/number-check.md、internal/cep-v3/review.md，完成后通知协调方发邮件"
    status: pending
  - id: p70-pid-mpc-integrate
    content: "grok-4.7-high｜nkuai CPU，不跑 PID/MPC，不占植物算力｜n00 查明 t43 没完成时先补：约 2 h；同事数据到后约 1 天｜先完成接入和校验脚本（列名、起点、噪声种子、窗口；用本仓库 voltage_step_penalty 重算 P_ΔV，CS 尺度 48.0 V）和交付规格单 docs/pid-mpc-delivery-spec-zh.md（CS 盒 [-1499,100] V、20561 不能参与整定、前馈只能用起点那一行）。数据到后：出图 13，补图 7、图 12 的 PID/MPC 列，改第 5.6 节、第 6 节、摘要（中英两版），再跑一轮 r60"
    status: pending
  - id: e11-rerun-if-best-changes
    content: "可选｜grok-4.7-high｜只在 e10 换了 best 且孟按 D3 选“换”时做｜对新 best 跑完整协议（14795 的 15 条、20561 的 9 条）和 9 档鲁棒性（噪声 0/0.5/1.5/2 倍、延迟 0/8 ms、植物 1.25 倍、植物 1.5 倍及按因子拆开），推理耗时也重测。14795 在 c2n261–263 分担，约 3–4 h；20561 共约 90 条，在 n00 确认有 IMAS 的节点上约 3 h，只在电信（12 plants）上约 8–10 h。开跑时报预计墙钟；结束后重出 a20、a21 的表和 f30 的图，放 media/paper-cep/。已评过的权重不重跑"
    status: pending
  - id: e12-fixed-te-multiplier
    content: "可选｜grok-4.7-high｜只在 a20 的磁通证据不足、n00 确认评估代码能固定物理乘子、且孟同意时做｜只放大 dina，并把温度乘子分别固定为 0.625 和 1.375，其余照名义协议。种子 0–2 的 best：14795 共 90 条，在 c2n262 上约 2 h；20561 共 54 条，在有 IMAS 的节点上约 2 h，只在电信上约 5 h。看 CS 超限是否只出现在低温一侧。开跑时报预计墙钟；结束后出 CS 电流曲线、诊断图和相对误差图，放 media/paper-cep/"
    status: pending
  - id: t80-train-dr125
    content: "可选，等 D4（建议 a20 显示失败主要不是 CS 磁通时再开，结果只进修回）｜grok-4.7-high｜电光云 6703dg62 的 c2n261、c2n262、c2n263 各训一个种子（0、1、2），每作业 48 plants；960 不能被 slot 数整除时减少 plant，不改回 32；每条约 22–24 h，开训时报实测的预计墙钟｜配置：从 f6644e9 加 cep-plant-count.patch 开始，只把物理随机化的课程幅度从 1.0 改成 1.25（client,vs_pid,dina 照开），其余与 X1 相同：训练炮 14488/14793/14794，14795 验证；起点 660/680/700/720/740 ms，每条 200 步，难度只平滑增加；120 万步、1250 轮、batch 960，E1 从第 980 轮起；CS 盒 [-1499,100] V；原点 14488@700 ms；定斜率映射；每 100 轮存检查点。注明幅度同时放宽了噪声和 client 扰动。训练中的诊断图和相对误差图发孟。若早停，就再出方案重训"
    status: pending
  - id: s81-eval-dr125
    content: "可选｜grok-4.7-high｜依赖 t80｜每个种子训完后，在训它的节点上按 P0-2 规则挑选并完整重评 14795，约 2–3 h；20561 的 9 条在有 IMAS 的节点上约 1 h；只评植物 1.25 倍、植物 1.5 倍、噪声 1.5 倍、噪声 2 倍四档：14795 共 180 条约 3 h，20561 共 108 条有 IMAS 时约 3 h、只在电信约 10 h。约 12-06 上午出齐。出诊断图和相对误差图，以及与 X1 并列的存活、ē4、失败类别对比图，放 media/paper-cep/；结果只进修回"
    status: pending
---

# CEP 投稿前的下一步

分析和理由见 [next-steps-analysis-zh.md](/cursor/stores/bc-f136d511-ca95-4895-b0f4-1db35007c135/docs/next-steps-analysis-zh.md)。所有执行一律用 grok-4.7-high。时间一律 UTC+8，起点 12-04 08:30。

## 依赖顺序

1. **n00 盘点**，约 09:45 完成。
2. 三项并行，约 12:00 完成：
   - **e10 补细筛**（c2n261，约 1 h；n00 查明有事先写定的跳过规则就不做）；
   - **a20 失败归因**（nkuai CPU）；
   - **a21 暂态和裕度**（nkuai CPU）。
   
   w40 同时开始，先改错并搬方法一节。
3. **12:00 汇总给孟**：D3（细筛）、D4（要不要训）、D6（磁通口径）的材料。
4. **f30 出图**，12:00–16:00。
5. **w40 中文第三稿**，约 21:00 完成，发孟。
6. **w50 英文稿、w51 参考文献、w52 投稿包**，12-05 09:00–21:00。
7. **r60 核对**，12-05 21:00–23:00。12-06 上午孟审读，约中午具备投稿条件，只差 PID/MPC。
8. **p70**：PID/MPC 到后约 1 天，再跑一轮 r60。

可选项：
- e11：只在换 best 时做，整体顺延约 1 天；
- e12：只在磁通证据不足时做；
- t80、s81：等 D4，不挡投稿。

## 节点

| 节点 | 12-04 上午 | 12-04 下午到晚上 | 12-05 | 12-06 |
|---|---|---|---|---|
| nkuai（32 plants） | n00 → a20、a21（CPU） | f30 出图（CPU）；e12 的 14795 部分若开，可以放这里 | p70 准备 | — |
| c2n261（48） | e10（约 1 h） | 空，或 e11、t80 种子 0 | t80 种子 0 → s81 | s81 |
| c2n262（48） | 空 | 空，或 e12、e11、t80 种子 1 | t80 种子 1 → s81 | s81 |
| c2n263（48） | 空 | 空，或 e11、t80 种子 2 | t80 种子 2 → s81 | s81 |
| 电信（12） | 空 | 只做 20561 的短评估（e11、e12），前提是其他节点不能跑 IMAS | s81 的 20561 部分 | s81 的 20561 部分 |
| 写作（不占节点） | w40 | w40 → 21:00 第三稿 | w50、w51、w52、r60 | 孟审读 |

规则：
- 电光云只提交到 6703dg62 队列，每作业 48 plants；nkuai 32；电信 12，只跑短任务。
- 20561 只用 IMAS 镜像，窗口 650–1150 ms。
- 开新作业前先核对已完成和正在跑的作业，已评过的权重不重跑。
- 电光云作业失败，先看原因，改到能通过预检，再按原实验重交。
- 每个实验开始时报预计墙钟；结束时出诊断图和相对误差图，复制到 media/ 并给出路径。
- 没批 t80、也没有 e11、e12 时，电光云节点照实报空闲，不为了占机器自己开训练。

## 决策点（需要孟拍板，细节见分析文档第 6 节）

- **D1** PID/MPC 不到怎么办。建议定截止日（例如 12-12），有至少一列再投；过期后由孟决定是否按评估协议论文投。
- **D2** 训练了 5 个种子、只报 3 个，正文写不写。建议方法一节写一句“共训练 5 个种子，本文报告种子 0–2”，不给数；在孟改口前按现行偏好不提。
- **D3** 10 个候选没进细筛。建议先找事先写定的规则；找不到就补跑，best 变了就换并重跑下游。
- **D4** 要不要训 DR 幅度 1.25。建议等 a20：失败主要不是 CS 磁通时再开，只进修回。
- **D5** 工程容差。有出处就对照，没有就只报物理量。
- **D6** 磁通证据不足或相反时的写法。由 a20 决定；证据相反时请孟定。
- **D7** 作者、单位、基金号，以及是否公开代码和数据。孟提供，不阻塞 w50。

需要孟决策时，除聊天外还要发邮件，由协调方按 email-notify 流程处理。

## 孟的决定（12-04 08:35）

- D1：和同事定截止日（如 12-12），至少有一列 PID/MPC 再投。
- D2：不提种子 3、4，也不写“共训练 5 个种子”。
- D3：先找事先写定的跳过规则；找不到就补跑，best 变了就换并重跑下游。
- D4：等 a20 失败归因出来再定。
- 其余不需要拍板的项现在开始执行。
