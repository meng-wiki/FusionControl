情形：代码已推送
时刻：2026-11-09 07:57:35 UTC
分支：cursor/allstarts-20561-r14-impl
提交：db17b19ef5b9dca1362cf3237b88d8d7bdb978f6
内容：四路窄 softplus 的 bad 从 0.050 改为 0.100。wide_bad 0.250、四路等权、smooth-max α = −1、偏差项、线圈罚项、E1/E2/E3、200 步、起点权重、动作原点、限幅和学习率都没改。快验增加爬升段带符号 Rmin/Rmax 偏差、起点后 20 ms 的 Rmax MAE、窗口末 PF3 电流比和 PF3 斜率，并加图 12_pf3.png。这些诊断不进 E1、E3、best，不写 STOP。快验破裂仍不计入 E3，线圈超限仍按原 E3。
没有推 main，没有开 PR，没有合并 notify，没有动 r13、已有 DINA 进程和 cursor-worker。
