---
cursor:
  subagentId: "bc-aa46c5e1-5a09-5004-8329-5506780e309c"
---

# 数字核对

对照的是初稿 `handoff/cep-v2/docs/cep-draft-v2-zh.md`。评估格子以 `cep-v2/tables/` 的 csv 为准。
表 3a 和反演电压的毫秒数另注来源。图 12 没有重画：八个开环柱顶到上框有 32 像素空白，没有被纵轴切掉。

## csv 格子

| 来源 | 核对 |
| --- | --- |
| pdv_sensitivity nominal 14795 s0 | 通过 | P=1.0184 e4=0.0203 存活 15/15 |
| pdv_sensitivity nominal 20561 s0 | 通过 | P=0.9443 e4=0.0271 存活 9/9 |
| pdv_sensitivity nominal 14795 s1 | 通过 | P=1.0082 e4=0.0211 存活 15/15 |
| pdv_sensitivity nominal 20561 s1 | 通过 | P=0.9386 e4=0.0277 存活 9/9 |
| pdv_sensitivity nominal 14795 s2 | 通过 | P=1.0682 e4=0.0187 存活 15/15 |
| pdv_sensitivity nominal 20561 s2 | 通过 | P=1.0267 e4=0.0288 存活 9/9 |
| pdv both nominal pass_2.0 | 通过 | csv=3 初稿分母 3 |
| pdv both noise0 pass_2.0 | 通过 | csv=3 初稿分母 3 |
| pdv both noise05 pass_2.0 | 通过 | csv=3 初稿分母 3 |
| pdv both noise15 pass_2.0 | 通过 | csv=1 初稿分母 3 |
| pdv both noise2 pass_2.0 | 通过 | csv=0 初稿分母 3 |
| pdv both delay0 pass_2.0 | 通过 | csv=3 初稿分母 3 |
| pdv both delay8 pass_2.0 | 通过 | csv=3 初稿分母 3 |
| pdv both plant125 pass_2.0 | 通过 | csv=0 初稿分母 3 |
| pdv both plant15 pass_2.0 | 通过 | csv=0 初稿分母 3 |
| noise2 14795 s0 | 通过 | 15 P=2.4821 e4空 |
| noise2 20561 s0 | 通过 | 9 P=2.3223 e4空 |
| noise2 14795 s1 | 通过 | 10 P=2.3418 e4空 |
| noise2 20561 s1 | 通过 | 9 P=2.2009 e4空 |
| noise2 14795 s2 | 通过 | 12 P=2.4367 e4空 |
| noise2 20561 s2 | 通过 | 9 P=2.3568 e4空 |
| inference s0 | 通过 | 0.6560 / 0.9489 ms |
| inference s1 | 通过 | 0.6595 / 0.9526 ms |
| inference s2 | 通过 | 0.6417 / 0.9326 ms |
| segment_error 已写入初稿的 mae | 通过 | 86 个 mae_mean 与 csv 一致；csv 里另有 0 个名义或开环均值没有写进初稿 |
| failures plant15 种子0-2 | 通过 | 41 条：CS 20，破裂 12，PF7 6，PF3 2，PF1 1 |
| 图 12 纵轴 | 通过 | 未重画。开环柱顶与上框相距 32 像素 |
| 表 3a / 反演电压 | 通过 | 表 3a 来自定斜率公式，不是评估 csv。反演电压毫秒数由两份 inverted_voltage csv 在控制窗口内重数 |
| X4 | 通过 | 0.0591 与 0.2822 是 summary json 的四位小数；20561 汇总的 e4 为空 |
| 开环 P_ΔV | 通过 | 两份 summary json 的 mean_p_dv 为 0.0，e4 为空 |

## 初稿里的小数

评估格子里的小数都在 csv 或已注明的 json 原值中。下面这些匹配到的小数不是另一套结果：

- `0.5`、`1.25` 是协议里的噪声倍数和植物放大倍数，对应 `pdv_sensitivity.csv` 的 `noise05`、`plant125`。
- `1.729`、`143.443` 是 `transient.csv` 开环 14795 的 \(R_{\min}\)、\(R_{\max}\) 超调量均值，`n_settled_2pct` 和 `n_settled_5pct` 都是 0。
- `2.1` 到 `2.3`、`3.1`、`3.2`、`5.1` 到 `5.7`、`6.1` 到 `6.3` 是节号。

## 不该出现的词

没有出现：种子 3、种子 4、优于、首次、满足实时、B 变体。

## 图文件

- `media/paper-cep/fig03_training.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig04_selection.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig05_diag_14795.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig05_diag_20561.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig06_rel_14795.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig06_rel_20561.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig07_survival.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig11_robust.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig12_segment.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig15_cs_voltage.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig17_plant_split.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig_ol_diag_14795.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig_ol_rel_14795.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig_ol_diag_20561.png` 与 `.pdf` 都在手递分支里。
- `media/paper-cep/fig_ol_rel_20561.png` 与 `.pdf` 都在手递分支里。

