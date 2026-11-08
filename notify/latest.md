情形：代码已推送
时刻：2026-11-08 22:12:15 UTC
分支：cursor/allstarts-20561-r13-impl
提交：8dc5775908d4a450a7b53acf707feca8197f202f
内容：训练回合固定 200 步（终点 660→860、700→900、720→920、740→940 ms）。快验、训练炮对照、复核用同一窗口。每次快验写完 val_history.csv 后再把同样四条滚到 1200 ms，写入 val_history_ext1200.csv 和 figures_zh/11_ext1200.png；这条曲线不进 E1、E3、best，不写 STOP。起点权重各 0.25。BIAS_TAU_MS 30。复核无 4/4 时先按活着条数再按 P_ΔV 补位。E1、E3 阈值、动作原点、学习率 D=260000、偏差系数 2/4/4、线圈和电压硬限制未改。
没有推 main，没有开 PR，没有合并 notify，没有动 r12、已有 DINA 进程和 cursor-worker。
