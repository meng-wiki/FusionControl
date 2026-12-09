# 论文图片索引

CEP 中文初稿 `draft-zh.md` 正文中实际插入的全部图片（26 张），文件名与项目存储 `media/` 下的原文件一致。

| 论文图号 | 文件 | 图题 | 原路径 |
|---|---|---|---|
| 图 1 | `geometry_check.png` | DINA 中的 EXL-50U 装置模型（旧版，用于训练炮和验证炮） | `media/paper-figs/geometry_check.png`（取自 DINA 仓库 `python/exl-50U/data/geometry_check.png`，提交 `2457372`） |
| 图 2(a) | `sim-te-1190.png` | 五炮电子温度输入（eV），横轴 t_exp；20561 截到 t_dina 1190 ms | `media/dina-sim/sim-te-1190.png`（FusionControl 分支 `results/dina-sim-figs` 提交 `21ed306` 的 `fig/sim-te-1190.png`） |
| 图 2(b) | `sim-ne-1190.png` | 五炮电子密度输入（10^19 m^-3），横轴 t_exp；20561 截到 t_dina 1190 ms | `media/dina-sim/sim-ne-1190.png`（FusionControl 分支 `results/dina-sim-figs` 提交 `21ed306` 的 `fig/sim-ne-1190.png`） |
| 图 2(c) | `sim-eccd-1190.png` | 五炮 ECCD 幅值 a_j 输入，横轴 t_exp；20561 截到 t_dina 1190 ms | `media/dina-sim/sim-eccd-1190.png`（FusionControl 分支 `results/dina-sim-figs` 提交 `21ed306` 的 `fig/sim-eccd-1190.png`） |
| 图 3(a) | `sim-diag-14488.png` | 14488 模拟与实验对比，2×2：Ip、Rmin/Rmax、Zmag、κ；旧版 DINA，算到 t_dina 1200 ms | `media/dina-sim/sim-diag-14488.png` |
| 图 3(b) | `sim-diag-14793.png` | 14793 模拟与实验对比，2×2：Ip、Rmin/Rmax、Zmag、κ；旧版 DINA，算到 t_dina 1200 ms | `media/dina-sim/sim-diag-14793.png` |
| 图 3(c) | `sim-diag-14794.png` | 14794 模拟与实验对比，2×2：Ip、Rmin/Rmax、Zmag、κ；旧版 DINA，算到 t_dina 1200 ms | `media/dina-sim/sim-diag-14794.png` |
| 图 3(d) | `sim-diag-14795.png` | 14795 模拟与实验对比，2×2：Ip、Rmin/Rmax、Zmag、κ；旧版 DINA，算到 t_dina 1200 ms | `media/dina-sim/sim-diag-14795.png` |
| 图 3(e) | `sim-diag-20561.png` | 20561 模拟与实验对比，2×2：Ip、Rmin/Rmax、Zmag、κ；DINA-IMAS（v58_7），算到 t_dina 1140 ms | `media/dina-sim/sim-diag-20561.png` |
| 图 4 | `fig01_loop.png` | 闭环结构 | `media/paper-figs/fig01_loop.png` |
| 图 5 | `target-compare.jpg` | 20561 炮参考轨迹（灰线：原分段线性参考；彩色：第 6.1 节 ±20 ms 平滑参考） | `media/smooth-target/target-compare.jpg` |
| 图 6 | `fig02_voltage_map.png` | 六组线圈对的定斜率动作–电压映射 | `media/paper-figs/fig02_voltage_map.png` |
| 图 7(a) | `e4-curve-s.png` | 14795 粗筛，S，每检查点 5 条（起点 660–740 ms 配种子 411–415）的 \(\bar e_4\) 连续曲线；实线为相邻两检查点都 5/5 活满，其余虚线；圆点为 best（s0 680、s1 1080、s2 1230 轮） | `media/e4-curve/e4-curve-s.png`（FusionControl 分支 `results/e4-curve-cont` 提交 `6f89dc9`） |
| 图 7(b) | `e4-curve-si.png` | 14795 粗筛，SI，画法同 (a)；圆点为 best（s0 1230、s1 900、s2 720 轮） | `media/e4-curve/e4-curve-si.png`（FusionControl 分支 `results/e4-curve-cont` 提交 `b79931b`） |
| 图 8(a) | `diag-S-seed0-iter0680-nominal-shot14795.jpg` | 控制器 S，种子 0（第 680 轮），14795 炮，名义条件，15 条；(a) 被控量与参考 | `media/s-min/diag-S-seed0-iter0680-nominal-shot14795.jpg` |
| 图 8(b) | `rel-S-seed0-iter0680-nominal-shot14795.jpg` | 控制器 S，种子 0（第 680 轮），14795 炮，名义条件，15 条；(b) 相对误差 | `media/s-min/rel-S-seed0-iter0680-nominal-shot14795.jpg` |
| 图 9(a) | `diag-S-seed0-iter0680-nominal-shot20561.jpg` | 控制器 S，种子 0，DINA-IMAS 中的 20561 炮，名义条件，27 条（三个起点）；(a) 被控量与参考 | `media/s-min/diag-S-seed0-iter0680-nominal-shot20561.jpg` |
| 图 9(b) | `rel-S-seed0-iter0680-nominal-shot20561.jpg` | 控制器 S，种子 0，DINA-IMAS 中的 20561 炮，名义条件，27 条（三个起点）；(b) 相对误差 | `media/s-min/rel-S-seed0-iter0680-nominal-shot20561.jpg` |
| 图 10(a) | `diag-S-seed2-iter1230-noise2-shot20561.jpg` | 控制器 S，种子 2（第 1230 轮），20561 炮，测量噪声 2 倍，27 条；(a) 被控量与参考 | `media/s-min/diag-S-seed2-iter1230-noise2-shot20561.jpg` |
| 图 10(b) | `rel-S-seed2-iter1230-noise2-shot20561.jpg` | 控制器 S，种子 2（第 1230 轮），20561 炮，测量噪声 2 倍，27 条；(b) 相对误差 | `media/s-min/rel-S-seed2-iter1230-noise2-shot20561.jpg` |
| 图 11 | `coil-va-20561.png` | 执行器饱和：S 种子 0（第 680 轮）名义，20561，起点 650 ms，评估种子 511；上为按限幅归一化的线圈电压，下为按限值归一化的线圈电流；横轴为 t_dina，控制窗口 650–1140 ms | `media/actuator-sat/coil-va-20561.png`（FusionControl 分支 `results/actuator-sat` 提交 `260683a`） |
| 图 12(a) | `diag-SI-seed0-iter1230-nominal-shot20561.jpg` | 消融 SI，种子 0（第 1230 轮），20561 炮，名义条件；(a) 被控量与参考 | `media/s-si-min/diag-SI-seed0-iter1230-nominal-shot20561.jpg` |
| 图 12(b) | `rel-SI-seed0-iter1230-nominal-shot20561.jpg` | 消融 SI，种子 0（第 1230 轮），20561 炮，名义条件；(b) 相对误差 | `media/s-si-min/rel-SI-seed0-iter1230-nominal-shot20561.jpg` |
| 图 13(a) | `diag-four-windows.jpg` | 平滑窗口四档（±20/±50/±100/±200 ms）对比：S 种子 0（第 680 轮）名义，20561，起点 650 ms，噪声种子 511；被控量（实线）与平滑参考（虚线），横轴 t_dina | `media/smooth-window/diag-four-windows.jpg`（FusionControl 分支 `results/smooth-window` 提交 `cf78d1b`） |
| 图 13(b) | `rel-four-windows.jpg` | 同上，相对误差 | `media/smooth-window/rel-four-windows.jpg`（同上） |
| 图 14(a) | `fig14a-s-flattop-20561.png` | 平顶段带符号误差（测量减参考），20561，S 原参考，三个选中检查点（第 680、1080、1230 轮）各 27 条，线为中位数、色带 10%–90%，竖线 940 ms，数据到 1140 ms | `media/flattop-drift/fig14a-s-flattop-20561.png`（FusionControl 分支 `results/cutoff-1140-recalc` 提交 `d1f8866`） |
| 图 14(b) | `fig14b-s-flattop-14795.png` | 平顶段带符号误差（测量减参考），14795，S 原参考，名义，三个选中检查点各 15 条（起点 660–740 ms 与评估种子逐对对应），旧版 DINA，横轴 800–1200 ms，线为中位数、色带 10%–90%，竖线 940 ms | `media/flattop-drift/fig14b-s-flattop-14795.png`（FusionControl 分支 `results/cutoff-1140-recalc` 提交 `20dd535`） |

图 2 各图的模拟器版本、yaml 与窗口见 `results/dina-sim-figs` 分支的 `fig/INDEX.md`；图 3 的五张诊断图来自项目存储 `media/dina-sim/sim-diag-*.png`。
