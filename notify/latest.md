情形：训练已启动
时刻：2026-11-08 03:53:24 UTC
运行目录：/home/nkuai/data/workarea/dina-20561-r11-results/DINA_RAY/p20561r11_s0_fa7357c3
分支：cursor/allstarts-20561-r11-impl
提交：e272c6ff0d696107657811adf9bdcdd076e1eb1f
tmux：dina-20561-r11-train、dina-20561-r11-eval、dina-20561-r11-monitor
端口：训练 127.0.0.1:6400-6431，快验 127.0.0.1:6432-6435。已有 plant 没动。
开训前核对：14795 四个起点都活到 1200 ms，爬升段死亡 0 条。起点 700 ms、种子 102 的 ē = 0.020708109805858285，和第 10 轮同一条一致。14793、14794 各四个起点都活满，plant_error 为 0。20561 的 660 ms 和 720 ms 在 DINA-IMAS 里没有存点，plant 不能从这两个起点初始化；700 ms 和 740 ms 正在用 IMAS 的 plant 重跑，不挡住开训。
当前进度约 2880 步，难度进度 p ≈ 0.010，偏移倍率 0.258，终止惩罚 −625。训练留在 tmux 里，没有写 STOP。
没有推 main，没有开 PR，没有动 cursor-worker。
