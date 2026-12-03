---
cursor:
  subagentId: "bc-aa46c5e1-5a09-5004-8329-5506780e309c"
---

# 附录

本附录只收种子 0、1、2 已经画进 `media/paper-cep/` 的图，以及第 5 节用过的表。不设变体对照。PID 和 MPC 没有附录表。

## 附录 A 训练曲线和挑选

`media/paper-cep/fig03_training.png` 是种子 0、1、2 的训练曲线。(a) 是每回合回报。(b) 是训练中活到 800 ms 的比例。(c) 是训练四路相对误差的均值。星标在选中的检查点：第 1200、1000、800 轮。竖线在第 960 轮和第 980 轮。快验的存活条数没有写入训练日志，图上没有用另一套存活计数。

`media/paper-cep/fig04_selection.png` 是三份种子、13 个候选的粗筛和细筛。灰是粗筛未过，黄是粗筛过但没有进入细筛，橙是进了细筛没有过门，绿是细筛过门。黑框是选中的检查点。框内两行是完整协议的 \(\bar e_4\)，上为 14795、下为 20561，与 `pdv_sensitivity.csv` 的名义档一致：0.0203 / 0.0271，0.0211 / 0.0277，0.0187 / 0.0288。其余格子没有完整重评，留空。

挑选规则见第 3.2 节。20561 不参与挑选，窗口仍是 650–1150 ms，植物是 IMAS。

## 附录 D 种子 1 和种子 2

种子 1、2 的名义档存活、平均 \(P_{\Delta V}\) 和 \(\bar e_4\) 在第 5.1 节。诊断图和相对误差图只画了种子 0：`media/paper-cep/fig05_diag_14795.png`、`fig05_diag_20561.png`、`fig06_rel_14795.png`、`fig06_rel_20561.png`。种子 1 和种子 2 没有另画一对诊断图。

## 附录 E X4

X4 在种子 0、1、2 上按第 3.2 节的规则重挑。粗筛和细筛的记录见第 5.3 节。完整协议记下 \(\bar e_4\) 的只有种子 1 第 200 轮：14795 为 15/15，平均 \(P_{\Delta V}\) 0.2822，\(\bar e_4\) 0.0591。20561 用 IMAS、窗口 650–1150 ms，九条全部破裂，不记 \(\bar e_4\)。来源是 `summary_14795_all.json` 和 `summary_20561_all.json`，路径写在第 5.3 节。`cep-v2/tables/` 里没有 X4 的 csv。

## 附录 F 鲁棒性图

`media/paper-cep/fig11_robust.png` 是种子 0、1、2 在噪声、延迟和植物 1.5 倍上的存活、相对误差和平均 \(P_{\Delta V}\)。实心标记才是记下了 \(\bar e_4\) 的格子。噪声 2 倍和植物 1.5 倍没有实心点。对应的存活和 \(P_{\Delta V}\) 在 `pdv_sensitivity.csv`。

`media/paper-cep/fig17_plant_split.png` 把植物 1.5 倍拆成 client、vs_pid、dina，并保留三者同时。vs_pid 三份种子两炮都是实心。dina 和三者同时都不是。数字在第 5.4 节，来源是两份 `summary_*_all.json`。

`media/paper-cep/fig12_segment.png` 的分段柱和 `segment_error.csv` 对应。开环在 940 ms 之后没有柱。
