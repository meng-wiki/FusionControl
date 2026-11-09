情形：代码已推送
时刻：2026-11-09 17:24:19 UTC
分支：cursor/allstarts-20561-r15-impl
提交：43cf301de8b079f071f176b56487c913c085ad0e
内容：四路窄 softplus 的 bad 从 0.100 收回 0.050。wide_bad 0.250、四路等权、smooth-max α = −1、偏差项（Ip 2 / Rmax 4 / κ 4）、线圈罚项、E1/E2/E3、200 步、起点权重、动作原点、限幅和学习率都没改。快验存活到窗口终点时 pf3_ratio_end 取最后一行；新增起点 Rmax / Ip 失配、爬升段带符号 Ip 偏差，以及图 13_start_mismatch.png。这些诊断不进 E1、E3、best，不写 STOP。快验破裂仍不计入 E3，线圈超限仍按原 E3。
没有推 main，没有开 PR，没有合并 notify，没有动 r14 的代码和结果、已有 DINA 进程和 cursor-worker。
