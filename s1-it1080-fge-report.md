---
cursor:
  subagentId: "bc-b05629f7-20a9-5cf5-85f9-6f415c553c71"
---

# S 种子 1 第 1080 轮接入 hfm_control / FGE 部署前验证

结论：S 种子 1 第 1080 轮（`checkpoint_000107`，无积分、无微分）已经按 hfm_control 的配置接到 FGE 上，并跑通了闭环。主配置（PSM 前加逆映射，VS 给 0）跑 100 步（100 ms），四个通道的平均相对误差分别为：Ip 0.8%、Rmin 1.7%、Rmax 2.9%、κ 1.3%。作为对照，只施加固定偏置电压（策略输出 a=0）时这四项为 4.8%、15.8%、13.4%、8.4%，并在约 25 ms 后失控。策略在 FGE 上有效。主要问题是 Rmax 持续偏高约 4–5%。codeup 仓库没有任何改动，也没有推送。

## 1. codeup 访问

用 nkuai 上的 `~/.ssh/id_ed25519_codeup` 访问 `git@codeup.aliyun.com:fiatlux/IC/FusionControl.git`，成功。`feature/sgy` 已克隆到 nkuai 的 `/home/nkuai/data/workarea/codeup-sgy`（提交 fce5765），只读使用。没有 commit、push 或新建分支，也没有改远端。

## 2. fge 是什么、怎么跑

- fge 是 MATLAB 实现的 EXL-50U 自由边界平衡演化模型（FGE，线性化版本）。它封装在 Docker 镜像 `enn_smart/hfm_server:latest` 里，镜像自带完整的 MATLAB R2024a，许可证为 `HOSTID=ANY`。
- 容器入口是 `/app/socket_serve/hfm_server.sh`，它运行 `hfm_socket_server.m`，在环境变量 `LISTEN_PORT` 指定的端口上监听 TCP，协议为 INIT / RESET / STEP / CALL / EXIT。
- Python 端由 hfm_control 的 `HFMSocketPredictor` 连接这个端口，再经 `FGESimulator` 和 `UnitSystem.run_closed_loop` 组成闭环。初始平衡是 20440 炮 400 ms（`ini_20440_400_v4`），`use_pid_z=True`，`z_target=-0.015`，`Lp_scale=0.7`，步长 1 ms。
- **运行位置：电信服务器 ecm-c63f（root@220.154.12.11）。** nkuai 本身是容器，Docker 解包层时报 `unshare` 无权限；chroot 加 proot 的方案下 MATLAB 起不来，已放弃。
  - 电信上用第二个 dockerd 运行容器 `hfm_fge_2241`，配置为 `--net=host`、`LISTEN_PORT=2241`、`--cpuset-cpus 20-23`、`--memory 6g`、`--security-opt seccomp=unconfined`，与主 dockerd 上的 DINA 容器一致。不加 seccomp 时 MATLAB 报 `Operation not permitted` 后退出。
  - 适配层和策略在 nkuai 上运行，通过 `ssh -L 127.0.0.1:2241:127.0.0.1:2241 ecm-c63f` 隧道连接 hfm_server。每步约 0.12–0.19 s，100 步约 20 s。电信上只装了 Python 3.6，跑不了 codeup 环境，所以选了隧道方案。
- 复现命令（在 nkuai 上）：

```bash
cd /home/nkuai/data/workarea/s1-fge/adapter
../.venv/bin/python run_s1_fge.py --port 2241 --psm inverse --vs 0 --steps 100 --mode train --tag xxx
../.venv/bin/python plot_s1_fge.py ../results/xxx --out fig.png
```

## 3. 接口对照表（以 hfm_control 为准）

| hfm_control 字段 | S 模型对应量 | 单位与归一化 | 是否一致 | 本地适配 |
|---|---|---|---|---|
| 控制周期 `dt=0.001` s，`max_steps=100` | DINA 步长 1 ms | 1 ms/步 | 一致 | 无。另跑了 300 步作外推 |
| 目标 Ip / Rmin / Rmax / κ = 500 kA / 0.332 / 1.278 / 1.927（常值） | ref(4) | A, m, m, 无量纲 | 一致（S 内部用 kA） | 从 `info.target` 读取，Ip 换成 kA |
| 观测 `error_penalty`：(meas−T)/T，4 维 | err(4) = (T−meas)/[25 kA, 0.02 m, 0.05 m, 0.1]，截断 ±5 | 相对误差 vs 绝对误差÷尺度 | **不一致** | rel × T 还原出绝对误差，取负号，再除以 S 的尺度 |
| 无 | dref(4) = 50 ms × 目标变化率 / 尺度 | — | hfm 中缺失 | 由相邻步目标差分得到。目标是常值，所以这 4 维恒为 0 |
| 无 | prev(6)：上一步 S 指令电压按电源上下限归一化 | — | hfm 中缺失 | 适配层保存上一步 S 电压，按 S 的电源上下限归一化 |
| 无（`I_PF` 只在 simulator info 里） | coil(11) = I / [30, 14, 14, 12×8] kA，截断 ±1.2 | A | hfm 观测中缺失 | 读 `info[-1].observation.I_PF[:11]`（单位 A）。初值最大比值为 0.77（PF7，−9.27 kA） |
| 无 | 积分 3 维、z_kappa | — | S 中恒为 0 | 填 0 |
| 高斯噪声 std [6000 A, **0.01**, 0.03, 0.03] | 训练时为 [6000 A, **0.005**, 0.03, 0.03]，另加 1% 线圈电流噪声 | — | Rmin 不一致；线圈噪声 hfm 没有 | **按 Meng 决定沿用 hfm 的 0.01**；线圈噪声不加 |
| 观测延迟 **3** 步（run_mode≠deploy） | 训练时 **4** 步 | 步 | 不一致 | **按 Meng 决定沿用 hfm 的 3 步** |
| 动作 7 维 [−1, 1]，rescale 到 min/max | 6 维 tanh，固定斜率 v = bias + a·(hi−lo)/2 | V | 维数和映射不同 | S 先算出电压，再反算 hfm 的 [−1, 1] 值，使 rescale 后恰好等于目标 UOUT |
| 上下限 min [−1499, −230, −172, −172, −348, −348, −270] / max [100, 230, 172, 172, 348, 348, 270] | 前 6 路的 lo / hi 完全相同 | V | 一致，**CS 为 [−1499, 100] V** | 无 |
| `voltage_mapping` [0,1,1,2,2,3,3,4,4,5,5,6]，即 CS 加 5 对 PF 再加 VS | CS、PF1-2、PF3-4、PF5-6、PF7-8、PF9-10 | — | 一致 | 无 |
| 第 7 路 VS（±270 V） | 无（VS 由 DINA 内部处理） | V | S 没有 VS | 给 UOUT=0。见第 5 节：FGE 的 `use_pid_z` 会覆盖这一路 |
| PSM v4：实际电压 = slope·UOUT + intercept（VS 绕过） | 训练时电压直接作用于线圈 | V | 不一致 | 默认在适配层先做逆映射 UOUT = (v−icpt)/slope，使 PSM 之后的实际电压等于 S 的指令电压。不加逆映射的版本作为对照 |
| `uout_to_urec`（变流器 7.2°/步 速率限制） | 训练时没有 | — | hfm 中额外存在 | 保留，未改 |
| 偏置 | S 固定偏置（取自 14488 炮 700 ms）：[−35.8, 16.7, 0, 4.7, −178.1, −222.0] V | V | — | 照搬训练值 |

## 4. 结果

均为 20440@400 ms 起点、常值目标。表中误差为平均 |相对误差|，单位 %。

| 运行 | 步数 | Ip | Rmin | Rmax | κ | 末值 Ip / Rmin / Rmax / κ |
|---|---|---|---|---|---|---|
| **逆映射，VS=0，train 噪声，seed0（主配置）** | 100 | 0.81 | 1.73 | 2.93 | 1.29 | 501.9 kA / 0.327 / 1.342 / 1.962 |
| 同上 seed1 | 100 | 0.69 | 2.09 | 2.56 | 1.44 | 500.9 / 0.322 / 1.335 / 1.964 |
| 同上 seed2 | 100 | 0.91 | 1.96 | 2.85 | 1.28 | 498.2 / 0.321 / 1.335 / 1.960 |
| 逆映射，deploy（无噪声、无延迟） | 100 | 0.69 | 1.69 | 2.84 | 1.41 | 500.3 / 0.324 / 1.337 / 1.965 |
| 不加逆映射（direct） | 100 | 1.68 | 4.53 | 2.69 | 0.65 | 487.8 / 0.314 / 1.342 / 1.943 |
| 仅偏置（a=0，对照） | 100 | 4.82 | 15.80 | 13.44 | 8.36 | 476.1 / 0.270 / 0.978 / 1.657 |
| VS = +40 V 或 −40 V | 100 | 与主配置逐位相同 | | | | |
| 逆映射，主配置 | 300 | 0.84 | 2.42 | 3.71 | 2.04 | 488.1 / 0.318 / 1.315 / 1.974 |

要点：

- **闭环稳定。** 100 步和 300 步都没有 is_failure。线圈电流最大比值从 0.77 逐渐降到约 0.62，CS 电流比从 −0.13 降到 −0.42（300 步），均没有超限。CS 指令电压在 −170 到 −560 V 之间，没有碰到 −1499 V 的下限。
- **Rmax 系统性偏高。** 前 100 ms 内从 1.26 m 升到约 1.34 m，比目标高约 5%，之后缓慢回落到 1.315 m（300 步）。κ 也偏高约 2%。
- **300 步时 Ip 漂到 488 kA（−2.4%）**，后 50 步平均误差 1.7%。整体平均误差随时间从约 1% 升到约 3%。
- **策略输出没有饱和。** |a| 最大约 0.75，其中 CS 一路约 −0.5，PF9-10 一路约 +0.5，说明策略在 FGE 上有持续的偏置补偿。
- **噪声和延迟的影响很小。** 三个 seed 之间以及 train 与 deploy 之间差别不大，Rmin 噪声 0.01 和 3 步延迟不是主要误差来源。
- **PSM 逆映射的影响。** 不加逆映射时，CS 实际电压 = 0.958 × 指令 + 113 V，比 S 指令高 100 V 以上（偏置点上指令 −35.8 V，实际 +78.7 V）。结果是 Ip 掉到 488 kA，Rmin 误差翻倍以上（4.5%）。κ 反而更好（0.65%），但 Ip 和 Rmin 明显更差，所以推荐加逆映射。

图（Meng 的 store，`media/s1-fge/`）：

- `s1_fge_main_100steps.png`：逆映射、不加逆映射和仅偏置三组对比。图中有四个通道的曲线、CS 与 PF 的指令电压和 PSM 之后的实际电压、线圈电流比、策略输出 a，以及平均误差。
- `s1_fge_noise_seeds.png`：train 噪声 seed0/1/2 与 deploy 的对比。
- `s1_fge_300steps.png`：主配置跑 300 步。

## 5. VS 与 PSM 的处理及影响

- **VS：** hfm_control 的配置是 `use_pid_z=True`。在 FGE 的 `FGE_state_env_std.m` 里，第 12 路（VS）的 `u_ref` 被置 0，改由内置 PID 计算，目标是 Z=−0.015。外部给 VS ±40 V 时结果与 0 V 逐位相同，证实 VS 输入被覆盖。所以 VS 给 0 对结果没有影响，与 S 训练时 DINA 内部处理 VS 的做法等价。
- **PSM：** 默认在适配层做逆映射，相当于假设 S 的电压指令就是电源的实际输出。代价是：PSM 拟合本身有误差，而在真实装置上逆映射是否应该放在适配层，需要 Meng 决定（见下一节）。

## 6. 需要 Meng 决定的事项

1. **PSM 放在哪里。** 部署时 S 的电压是否要在适配层先做 PSM 逆映射（本次默认做；不做时 Ip 和 Rmin 明显变差），还是由 hfm_control 或电源侧负责。
2. **PF 线圈电流信号。** S 的观测里有 11 路线圈电流。hfm_control 的部署加载器里没有 PS*_EXP 这一类线圈电流信号进入策略观测，本次是从 FGE 的 info 里取的。上真机前需要确认实时信号名、单位（A）和符号约定与 DINA 训练时一致。本次没有在两套模型之间独立核对符号，只确认了初值量级合理（最大 0.77 倍限流）。
3. **与训练不同的两项（已按 Meng 决定沿用 hfm）：** Rmin 噪声 0.01（训练时 0.005），观测延迟 3 步（训练时 4 步）。此外 hfm 不加 1% 线圈电流噪声，但多了变流器速率限制。
4. **Rmax 偏高约 4–5% 是否可以接受。** 训练环境是 DINA，起点为 660–740 ms；FGE 起点是 20440@400 ms，Lp_scale 0.7，平衡不同，这是模型差异。是否需要在 FGE 上微调，或在部署前另行验证，由 Meng 定。
5. **偏置电压。** 本次照搬训练时 14488@700 ms 的固定偏置。对 20440@400 ms 起点是否需要按该炮重新取偏置，也需要决定。

## 7. 所有本地改动

**codeup 仓库：一行未改，未推送。**

nkuai，都在 `/home/nkuai/data/workarea/s1-fge/` 下：

- `ckpt/`：从 dghpc 只读拷来的 seed_1 运行目录，其中 `checkpoint_000107` 为第 1080 轮。
- `s-code/`：cep-s 训练代码的只读拷贝，用来核对 obs_v7、限流、偏置等定义。
- `adapter/s1_it1080_policy.npz`：从 checkpoint 抽出的 MLP 权重。与 RLlib 推理结果的最大差为 7.6e-8。
- `adapter/s1_adapter.py`：`SAdapterController`，实现观测重建、动作映射和 PSM 逆映射。
- `adapter/run_s1_fge.py`：闭环运行脚本，直接用 hfm_control 的 `get_config()`。只替换了 `docker_start`，因为原函数会关掉主机上所有 hfm 容器再重启新的。
- `adapter/plot_s1_fge.py`：画图脚本。
- `adapter/shims/tkinter.py`：绕过 codeup 中 `base_system.py` 里多余的 `from tkinter import NO`。
- `.venv/`：独立 Python 环境，复用 FusionControl 的 site-packages，另装了 h5py、mdsthin、loguru、colorlog、tabulate。
- `results/<tag>/`：每组运行的 trace.npz、summary.json 和 hfm 的 h5 结果文件。
- `hfm-image/`（约 22 GB）和 `tools/`：已放弃的 chroot 方案留下的镜像层和 rootfs，**可以删除**，删前等 Meng 确认。
- 另有 `/home/nkuai/data/workarea/codeup-sgy-work-pull.log`，是早先的拉取日志，在仓库外。

电信服务器 ecm-c63f：

- `/dev/vdb`：确认无分区、无文件系统、无数据后格式化为 xfs（ftype=1），挂载到 `/data2`。`/etc/fstab` 新增一行 `UUID=0471a19e-6eb4-45a1-ba11-21dc4a720840 /data2 xfs defaults,nofail 0 0`。
- 第二个 dockerd，启动脚本为 `/data2/fge/start-dockerd-fge.sh`，日志 `/data2/fge/dockerd-fge.log`。参数：`-g /data2/docker`、`-H unix:///var/run/docker-fge.sock`、独立的 exec-root 和 pidfile、`--bridge=none --iptables=false`。主 dockerd 没有重启，其上 35 个容器照常运行。
- 镜像 `hfm_server:latest`（约 14 GB）已拉到 `/data2/docker`，并打了本地 tag `hfm-matlab-server:latest`。
- 容器 `hfm_fge_2241` **仍在运行**，占用 4 核、6 GB 内存。端口 2241 避开了 17xxx、18080–18084 和 5564–5571。不用时可以停掉：`docker -H unix:///var/run/docker-fge.sock stop hfm_fge_2241`。
- 防火墙：`iptables` 和 `ip6tables` 的 INPUT 链首加了 `-p tcp --dport 2241 ! -i lo -j DROP`，只允许本机（lo）访问 2241。从 nkuai 直连 220.154.12.11:2241 超时，走 ssh 隧道的闭环正常。规则没有持久化，重启后失效；删除命令为 `iptables -D INPUT -p tcp --dport 2241 ! -i lo -j DROP`（ip6tables 同理）。
- 电信上没有部署 agent worker。nkuai 上的 ssh 隧道进程（`ssh -fN -L 127.0.0.1:2241:...`）还在运行。
