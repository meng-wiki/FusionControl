---
cursor:
  subagentId: "bc-aa46c5e1-5a09-5004-8329-5506780e309c"
---

# n00 盘点

核对时间：北京时间 2026-12-04 08:53。种子只看 0、1、2。没有新开评估，没有改 best。

## 1. 已有的表

`cep-v2/tables/` 里：

| 文件 | 状态 |
| --- | --- |
| `segment_error.csv` | 有，含开环 |
| `transient.csv` | 有。名义档种子 0–2 的超调量和调节时间已经在里面，共 24 行（两炮 × 三份种子 × 四路） |
| `pdv_sensitivity.csv` | 有。噪声、延迟、植物倍数的存活、平均 \(P_{\Delta V}\) 和 \(\bar e_4\) |
| `inference_time.csv` | 有，含 CPU 型号、主频、线程数 |
| `failures.csv` | 有植物 1.5 倍三者同时的失败。种子 0–2 是 41 条。文件里还有别的档、别的种子，正文不用 |
| `current_margin.csv` | 一行「未记录」。旧轨迹没有线圈电流 |
| `reach_edge.csv` | 一行「未记录」。旧轨迹没有线圈电压 |
| `dv_physical.csv` | 原来没有 |

## 2. 轨迹里的物理列

植物倍数的逐条 json 有 `physics.client`、`physics.vs_pid`、`physics.dina`。dina 下面是 `te_scale`、`ne_scale`、`q_threshold`、`eccd_scale`。拆开因子的新轨迹有 11 路线圈电流和电压。名义档和三者同时的旧轨迹没有这两项，不重跑。

## 3. 事先写定的跳过规则：有，e10 不跑

挑选驱动 `p0-reach-reselect/p0_eval_driver.py` 的 `coarse_winners` 在粗筛之后、细筛之前就写成：

```python
alive.sort(key=lambda row: (float(row["e4"]), int(row["iteration"])))
chosen[seed] = [int(row["iteration"]) for row in alive[:3]]
```

活满并且记了相对误差的粗筛条，按相对误差从小到大排，误差相同则轮次小的在前，每个种子只留前 3 个进细筛。`live/selection_coarse.json` 就是这个函数写下的名单：种子 0 是 1200、1250、900，种子 1 是 1000、900、400，种子 2 是 800、1250、600。

用粗筛逐条 json 重排，图 4 里标黄的 10 个正好是前 3 名之外、但粗筛活满的检查点：种子 0 的 500、800、1000、1100，种子 1 的 600、800，种子 2 的 200、400、500、1200。种子 0 的第 900 轮相对误差是 0.020011，第 1100 轮是 0.020037，所以留下 900，不是并列之后再按轮次取舍。

第二稿把规则写成「粗筛过的都进细筛」，和这段代码不一致。第三稿按这段代码写。不补跑 e10，不换 best，不跑 e11。

## 4. IMAS 现在能不能用

- nkuai：18080–18111 共 32 个端口在听。18080 的进程是 `imas-e3442f6-clean` 里的 `plant_server.py`。没有停它们。
- 电信：镜像标签 `imas-e3442f6` 在，容器 `dina_imas_5580`–`5591` 在跑。没有停。
- 电光云：`/data/home/dg006703/cep/imas-e3442f6.sif` 在。这次没有交作业。

20561 仍只用 IMAS。本轮没有新的 20561 评估。

## 5. 评估能不能把一个物理乘子钉死

不能。`full14795_eval.py` 只设置 `physics_dr` 的 `scale` 以及 client、vs_pid、dina 开不开。`dina_simulator.py` 在复位时把 `te_scale` 抽成 \(1+\mathrm{level}\times U(-0.25,0.25)\)。没有把 `te_scale` 固定成 0.625 或 1.375 的开关。e12 要先改评估配置，这一轮没有改，也没有跑。

## 6. 推理 CPU

`inference_time.csv`：Intel Xeon Processor (Icelake)，2593.9 MHz，1 线程，`taskset -c 0`，一次一条，批大小 1，每个权重 10000 次前向。中位数 0.6560、0.6595、0.6417 ms。不写满足实时。

## 7. PID/MPC 摄入

手递分支和本机 `cep-v2` 里没有 `pid-mpc-delivery-spec`，也没有 t43 的摄入脚本。p70 还不能开始。

## 8. 正在跑和已经结束的作业

电光云 `squeue -u dg006703` 是空的。连接时主机密钥提示过变化，没有改 `known_hosts`，随后一次连接成功。nkuai 和电信没有新的评估作业。r19 的 6686–6721 仍是 36 个端口在听，没有动。

本轮 a20、a21 是已有轨迹的离线统计，不开植物。开始前按分钟估计墙钟，实际就在这次盘点之后做完。
