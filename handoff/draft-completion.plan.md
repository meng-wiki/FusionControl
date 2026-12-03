---
name: CEP 中文初稿完成计划
overview: "Opus 5.5 只出方案，所有执行交给 grok-4.7-high。依据 docs/results-analysis-and-draft-plan-zh.md。主结果只用 X1 种子 0–3 的新 best（第 1200/1000/800/900 轮）；CS 限幅 [-1499,100] V；20561 只用 IMAS、650–1150 ms；PID/MPC 由同事做，初稿留空列。按依赖分四步：盘点 → 后处理和补充评估（都不训练）→ 出图 → 改写与合稿。B 变体训练可选，需孟批准，不挡初稿。初稿最早约 12-04 22:00（最小路径），推荐路径约 12-05 中午（UTC+8）。"
todos:
  - id: t00-inventory
    content: "grok-4.7-high｜nkuai worker｜约 1 h｜把名义 96 条和鲁棒性 480 条的 episodes.csv/summary.csv 从电光云、电信汇总到 nkuai 的 /home/nkuai/data/workarea/cep-v2/eval/X1/<种子>-it<轮>/<档>/<炮>/，核对条数，以及 V_*、I_PF*、failure_reason、线圈名、抽样物理参数这几列在不在；查 nkuai 和电光云能否拉起 dina_plant:imas-e3442f6；查 X4 种子 0–3 每 100 轮的检查点是否齐全；确认两炮反演电压文件的位置；核对各节点在跑和空闲的作业，避免重复。产出 internal/cep-v2/inventory.md"
    status: pending
  - id: t10-segment-transient
    content: "grok-4.7-high｜nkuai CPU｜约 1.5 h｜依赖 t00｜分段误差：起点–800、800–940、940–终点三段，四通道用物理单位；覆盖种子 0–3 的名义档和 5 个鲁棒档，加开环。另算各通道的超调量和 ±2%/±5% 调节时间。只计停止之前的毫秒。产出 nkuai cep-v2/tables/segment_error.csv、transient.csv，汇总写入 internal/cep-v2/postproc-results.md"
    status: pending
  - id: t11-failure-detail
    content: "grok-4.7-high｜nkuai CPU｜约 1 h｜依赖 t00｜每条失败轨迹的停机时刻、类别和线圈名；核实噪声 0 倍时三个噪声种子的轨迹是否逐毫秒相同；种子 3 在噪声 0 倍、延迟 0 下的失败，取失败前 50 ms 各线圈的 r 和电压贴边；植物 1.5 倍的失败与当条抽到的物理参数做关联（没有记录就写未记录，不重跑）；噪声 2 倍下种子 1、2 在 14795 上破裂的时刻。产出 cep-v2/tables/failures.csv，并写入 internal/cep-v2/postproc-results.md"
    status: pending
  - id: t12-current-margin
    content: "grok-4.7-high｜nkuai CPU｜约 0.5 h｜依赖 t00｜电流裕度：每条轨迹、每个线圈的最大 r=|I|/I_lim，以及 r>0.9 的步数占比，按种子 × 档 × 炮汇总。产出 cep-v2/tables/current_margin.csv"
    status: pending
  - id: t13-pdv-sensitivity
    content: "grok-4.7-high｜nkuai CPU｜约 1 h｜依赖 t00｜P_ΔV：门限取 1.5/2.0/2.5/3.0 时各档两炮都记 ē4 的种子数（只作敏感性分析，定义仍为 2.0）；按线圈拆开 P_ΔV 的贡献；各线圈 |ΔV| 的均方根和 p99（V/ms）；P_ΔV 随噪声倍数变化的表（R1 完成后补上 0.5、1.5 倍两点）。产出 cep-v2/tables/pdv_sensitivity.csv、dv_physical.csv"
    status: pending
  - id: t14-reach-edge
    content: "grok-4.7-high｜nkuai CPU｜约 0.5 h｜依赖 t00｜新 best 按表 3a 实际可达边界算的贴边占比；CS 停在 +100 V 上的步数占比；20561 在 660–760 ms 的 Ip 上冲峰值，以及它与 CS 贴 +100 V 在时间上是否重合。产出 cep-v2/tables/reach_edge.csv"
    status: pending
  - id: t20-noise-sweep
    content: "grok-4.7-high｜14795 在 c2n261（48 plants），120 条，约 2–3 h；20561 共 72 条，按 t00 的结果放在 nkuai 或电光云（有 IMAS 时约 2–3 h），否则放电信（约 6–8 h）｜依赖 t00｜种子 0–3 的新 best，噪声 0.5 倍和 1.5 倍，其余与名义协议相同。产出 cep-v2/eval/X1/*/{noise05,noise15}/"
    status: pending
  - id: t21-plant-sweep
    content: "grok-4.7-high｜14795 在 c2n262，240 条，约 4–6 h；20561 共 144 条（只有电信能跑 IMAS 时，1.5 倍按因子拆开那部分先只跑种子 0 和 3，共 54 条）｜依赖 t00｜植物参数 1.25 倍全因子；1.5 倍按因子拆开，client、vs_pid、dina 各自单独放大。产出 cep-v2/eval/X1/*/{plant125,plant15_client,plant15_vspid,plant15_dina}/"
    status: pending
  - id: t22-x4-reselect
    content: "grok-4.7-high｜14795 在 c2n263，约 4–6 h；20561 共 36 条在电信或有 IMAS 的节点上，约 3–4 h｜依赖 t00 确认检查点齐全｜X4 种子 0–3 按 P0-2 规则重挑（13 份候选粗筛 → 五起点细筛 → 完整 15 条），再跑 20561 的 9 条。检查点不全就跳过，附录照原规则报并标明。产出 cep-v2/eval/X4/"
    status: pending
  - id: t23-inference-time
    content: "grok-4.7-high｜电信单核｜约 10 min｜种子 0–3 的新 best 各做 10⁴ 次前向，报中位数和 p99，写明 CPU 型号，不写满足实时。产出 cep-v2/tables/inference_time.csv"
    status: pending
  - id: t30-train-b-optional
    content: "可选，需孟批准（决策点 D2，建议等 t11 出结果后再定）｜grok-4.7-high｜种子 0–2 在 c2n261–263（48 plants），每条 22–24 h；种子 3 在 nkuai（32 plants），33–36 h；每条启动时报实测的预计墙钟｜依赖 t20–t22 的 14795 部分完成｜B 变体：从 f6644e9 加 cep-plant-count.patch 开始，只把 coil_limits.py 的 _ONSET 从 0.90 改成 0.80、_WIDTH 从 0.10 改成 0.20，其余与 X1 相同，每 100 轮存一份检查点。如果原先暂停的 B 种子 0 代码和配置完全一致、检查点也完整，可以续跑，否则重开。电光云作业只提交到 6703dg62"
    status: pending
  - id: t31-eval-b-optional
    content: "可选｜grok-4.7-high｜每个种子训完后，在训它的节点上按 P0-2 挑选并完整重评 14795，约 3–4 h；20561 在电信或有 IMAS 的节点上，约 1 h；6 档鲁棒性 14795 约 3 h，20561 6–12 h｜依赖 t30｜只进附录或修回。产出 cep-v2/eval/B/，附录图 A1 放 media/paper-cep/"
    status: pending
  - id: t40-fig-static
    content: "grok-4.7-high｜nkuai CPU｜约 2–3 h｜依赖 t00｜画图 3（种子 0–3 的训练曲线，数据是电光云上的 progress.csv 和快验日志，标出 13 个候选和选中的 best）；重画图 4（用 P0-2 逐个候选的粗筛和细筛记录，s4 那一行按决策点 D1 处理，格内写完整重评的 ē4）；画图 15（两炮 CS 反演电压与可达区间）。PNG 300 dpi 加 PDF，放 media/paper-cep/"
    status: pending
  - id: t41-fig-nominal
    content: "grok-4.7-high｜nkuai CPU｜约 3 h｜依赖 t00、t12、t14｜画图 5、图 6（种子 0，每个起点画中位数加最小–最大阴影，两炮各一张）；图 5c、6c（种子间对比，在 media/reeval 的基础上改版式）；图 8、图 9（种子 0 和 3 的电压与电流）；图 10（开环与新种子 0）；附录 A5（种子 1–3）。诊断图与相对误差图成对出，放 media/paper-cep/"
    status: pending
  - id: t42-fig-summary
    content: "grok-4.7-high｜nkuai CPU｜约 3 h，R1、R2 出数后再改一次约 1 h｜依赖 t10–t13（第一版），t20、t21（定稿）｜画图 7（新规则、原规则、开环，PID/MPC 留空格）；图 11（鲁棒性 3×3，(c) 行加画 1.5/2.5/3.0 门限参考线）；图 12（分段误差）；新图 16（电流裕度）；新图 17（1.5 倍按因子拆开）；附录 A6（X4）；A7（种子 0 的噪声 2 倍、延迟 8 ms、植物 1.5 倍，以及种子 3 的噪声 0 倍）。放 media/paper-cep/"
    status: pending
  - id: t43-pid-ingest
    content: "grok-4.7-high｜nkuai CPU｜约 2 h｜不跑 PID/MPC，不占植物算力｜写同事数据的接入和校验脚本：校验列名和协议，用本仓库的 voltage_step_penalty 重算 P_ΔV（CS 尺度 48.0 V），输出和 RL 同格式的 summary、分段表和裕度表；先用 RL 的 episodes.csv 当同事数据跑通。另把排程文档第 1.6 节整理成给同事的交付规格单，写明 CS 盒 [-1499,100] V、20561 不能参与整定、前馈只能用起点那一行。脚本推到 fusioncontrol 的新分支并开 PR；规格单放 docs/pid-mpc-delivery-spec-zh.md；图 13 先画占位框"
    status: pending
  - id: t50-write-sec1-4
    content: "grok-4.7-high｜不占节点｜约 4 h｜可以马上开始｜改写引言、第 2、3、4 节：贡献改写成工程表述；第 2.2 节补表 3a 和 CS +100 V 硬上限；第 3.3 节换成 P0-2 规则，写明改规则的时间和理由、20561 不参与、种子范围（D1）；第 4 节加超调量、调节时间、电流裕度和新的鲁棒性档位。产出 internal/cep-v2/sections/sec1-4.md"
    status: pending
  - id: t51-write-sec5
    content: "grok-4.7-high｜不占节点｜约 5 h，R1、R2 出数后再改 1 h｜依赖 t10–t14、t41、t42 第一版；定稿依赖 t20–t22｜改写结果一章：表 2（新规则的种子 0–3，加原规则一列）、5.3 开环、5.4 X4、5.5 鲁棒性（新表 4，并写噪声 2 倍、植物 1.5 倍、种子 3 线圈超限这三处的解释）、5.6 分段误差、新增 5.7 参照控制器（占位）。每个数都要注明来自哪个 csv。产出 internal/cep-v2/sections/sec5.md"
    status: pending
  - id: t52-write-sec6-7-abstract
    content: "grok-4.7-high｜不占节点｜约 3 h｜依赖 t51｜第 6.1 节写证据能说到哪一句；第 6.2 节局限：留出只有一炮、14795 的乐观偏差、规则是事后改的、线圈电流只有软约束、噪声会传到电压上、940 ms 之后是外推、VS 由植物闭合、只在模拟器里闭环、推理耗时没在目标硬件上测；第 6.3 节未完成项（X8、B、D）；结论；摘要。不写任何与 PID/MPC 的比较。产出 internal/cep-v2/sections/sec6-7-abstract.md"
    status: pending
  - id: t53-write-appendix
    content: "grok-4.7-high｜不占节点｜约 2 h｜依赖 t40–t42｜附录 A 预算实验、B 训练炮数量保持原文；新写 C（原规则结果、挑选过程、图 3 和图 4）、D（种子 1–3 的图）、E（X4）、F（鲁棒性各档的图）。B 获批并出结果后再加 G。产出 internal/cep-v2/sections/appendix.md"
    status: pending
  - id: t54-merge
    content: "grok-4.7-high｜不占节点｜约 3 h｜依赖 t50–t53｜合成 docs/cep-draft-v2-zh.md，不覆盖 cep-paper-zh.md；统一图表编号，图片用 media/paper-cep/ 的绝对路径；逐个数字和 cep-v2/tables 核对，核对表放 internal/cep-v2/number-check.md"
    status: pending
  - id: t55-consistency-review
    content: "grok-4.7-high｜不占节点｜约 1 h｜依赖 t54｜对照 preferences 逐条检查：只用种子 0–3；CS [-1499,100] V；20561 只用 IMAS、650–1150 ms；不满足条件的不称 ē4；只用起点那一行反演电压；没有写优于 PID/MPC、首次、满足实时。完成后通知协调方，由协调方按 email-notify 流程发邮件。产出 internal/cep-v2/review.md"
    status: pending
---

# CEP 中文初稿完成计划

分析和理由见 [results-analysis-and-draft-plan-zh.md](/cursor/stores/bc-f136d511-ca95-4895-b0f4-1db35007c135/docs/results-analysis-and-draft-plan-zh.md)。执行一律用 grok-4.7-high。时间一律用 UTC+8，起点 12-04 00:00。

## 依赖顺序

1. **t00 盘点**，约 01:00 完成。
2. 两组可以并行：
   - **后处理 t10–t14**（nkuai CPU），约 04:00 完成；
   - **补充评估 t20–t23**：14795 部分在 c2n261–263 上，约 07:00 完成；20561 部分，有 IMAS 的节点能分担时约 08:00 完成，只用电信时约 21:00 完成。
3. **出图 t40–t43**：t40 和 t43 可以马上开始；t41 在后处理之后开始；t42 先用已有数据出第一版，补充评估出数后再定稿。
4. **写作**：
   - t50 可以马上开始；
   - t51 依赖后处理和第一版的图；
   - 然后依次是 t52、t53；
   - 最后 t54 合稿、t55 核查，约 12-05 中午完成。
5. **可选 t30、t31**：孟批准后，在 c2n261–263 和 nkuai 上训练，结果约 12-06 中午出齐，只进附录或修回。

## 最小路径（不做补充评估，也能写初稿）

只做 t00、t10–t14、t23、t40–t43、t50–t55，不做 t20–t22。第 5.5 节只用已有的 6 档鲁棒性数据，对失败的解释写成推测，不写成结论。初稿约 12-04 22:00 完成。

## 节点规则

- 电光云只提交到 6703dg62 队列，每作业 48 plants。
- nkuai 每作业 32 plants，电信每作业 12 plants。电信只跑短评估。
- 20561 只用 IMAS 镜像，不改用旧镜像。
- 每次开新作业之前，先核对已完成和正在跑的任务，避免重复。已评过的权重不重跑。
- 电光云作业失败时，先看原因，改到能通过预检，再按原实验重交。

## 决策点（需要孟拍板）

D1 种子 4 怎么写；D2 是否训练 B；D3 是否批准 R1–R3；D4 PID/MPC 的截止日期；D5 平滑门维持 2.0；D6 X4 检查点不全时的处理。细节见分析文档第 8 节。
