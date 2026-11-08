情形：训练已启动
时刻：2026-11-08 14:39:38 UTC
分支：cursor/allstarts-20561-r12-impl
提交：50db43607c73ac4597eef059647db6c4802683c3
运行目录：/home/nkuai/data/workarea/dina-20561-r12-results/DINA_RAY/p20561r12_s0_df352d4f
tmux：dina-20561-r12-train、dina-20561-r12-eval、dina-20561-r12-monitor
端口：训练 127.0.0.1:6436-6467，快验 127.0.0.1:6468-6471。已有 plant 没动。

偏差项系数：Ip 2，Rmax 4，κ 4。依据是第 11 轮第 360 轮检查点在 20561 的 700/302 和 740/304 上，平顶 κ 偏差 0.0501 和 0.0568，平顶 Ip 均值 495.81 kA 和 495.45 kA。

训练炮 14488、14793、14794，起点权重 660 为 0.40，其余各 0.20。学习率 D 固定 260000。4 ms 延迟和观测噪声开着。E1、E3 开着。监督不写 STOP。训练模拟器是 /home/nkuai/data/workarea/DINA。

没有推 main，没有开 PR，没有动 cursor-worker。
