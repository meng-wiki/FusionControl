# S 种子 1 第 1080 轮 · hfm_control 接口 · FGE 上机核验包

本分支只放已经在 FGE 上跑通、并按 hfm_control（codeup `feature/sgy`，提交 `fce5765`）接口对齐的模型与配置：

- **模型**：S 种子 1 第 1080 轮，`checkpoint_000107`，global_timestep 1036800，1036800 / 960 = 1080；无积分、无微分。
- **默认观测扰动**：采用 **hfm_control 的噪声和 3 ms 延迟**，不需要加任何参数：
  - 噪声标准差：Ip 6000 A、Rmin 0.01 m、Rmax 0.03 m、κ 0.03；
  - 延迟：四路观测各延迟 3 步，1 步 = 1 ms。
- **已跑通的配置**：
  - 20440 炮，起点 `ini_20440_150_v4.1`，控制 150–650 ms，共 500 步；
  - PSM 逆映射；
  - 闭环含 hfm 的 `uout_to_urec`（7.2°/步）；
  - VS 由 FGE 内部 PID 控制；
  - 目标为 20440 构造目标表；
  - 偏置为训练偏置 14488@700。

本分支不含密钥、不含 codeup 代码、不含训练 plant 的代码或改动、不含训练检查点目录。只有一个从检查点导出的 28 KB 推理权重文件。

---

## 1. 文件清单

| 文件 | 作用 |
|---|---|
| `adapter/s1_adapter.py` | 适配层，即 hfm_control 控制器 `SAdapterController(BaseController)`，负责：4 维观测 → S 的 28 维观测 → 策略网络 → 6 对线圈电压 → PSM 逆映射 → hfm 7 路动作 [-1, 1]。另含策略网络 `SPolicy`（numpy 前向）和积分器 `ErrorIntegrator`（本模型不启用）。 |
| `adapter/run_s1_fge.py` | 运行脚本。原样调用 hfm_control 的 `get_config()`，构造 `HFMSocketPredictor` → `FGESimulator` → `UnitSystem`，把 `SAdapterController` 挂上去跑闭环，输出 `trace.npz`、`summary.json` 和 hfm 的 h5 结果。只替换了 `docker_start()`，因为原函数会关停主机上所有 hfm 容器。 |
| `adapter/s1_it1080_policy.npz` | 策略权重，从 `checkpoint_000107/policy_state.pkl` 导出。包含 W0 (64×28)、b0、W1 (64×64)、b1、W2 (6×64)、b2、kappa_w（本模型为 0）、log_std、global_timestep。sha256 = `42c6d18e4e7351bce818dd8fa10bf8ef5d207c973abb19b98fd61ce3f9d37754`。 |
| `adapter/shims/tkinter.py` | 占位模块。codeup `fusion_control/system/base_system.py` 有一句未使用的 `from tkinter import NO`；环境里没有 tkinter 时由它顶上，有 tkinter 时不会被加载。 |
| `adapter/plot_urec.py` | 核验用出图脚本：实际电压按速率限制后的 UREC（读 hfm 的 h5）再经 PSM 计算，画四路跟踪、相对误差、指令电压与实际电压对比、线圈电流。 |
| `adapter/plot_s1_fge.py` | 出图公共常量，以及中文字体注册。 |
| `fge-yml/20440_150.yml` | FGE 配置。等于 hfm_control `assets/20440.yml`，只把 `LX_addr` 换成 150 ms 平衡 `ini_20440_150_v4.1.mat`。所有 `.mat` 路径都是 FGE 镜像内部路径。 |
| `reference/run_summary.json` | 参考运行的汇总，可逐项对照，见第 4 节。 |
| `reference/urec_summary.json` | 参考运行的速率限制统计和实际电压统计。 |
| `reference/s1_urec_tracking.png`、`reference/s1_urec_voltage_coils.png` | 参考运行的图。 |
| `codeup_deps.sha256` | 所依赖的 codeup 文件的 sha256，基于 `fce5765`，用于确认同事那边的 codeup 版本一致。 |
| `requirements.txt` | 参考运行使用的 Python 包版本（Python 3.12.3）。 |

codeup 文件不在本分支里。PSM 逆映射所读的系数文件、`uout_to_urec` 算子、噪声和延迟算子都在 codeup `feature/sgy` 中，请直接使用 codeup 的 checkout，并按 `codeup_deps.sha256` 核对版本：

```bash
cd <codeup checkout> && sha256sum -c <本分支>/codeup_deps.sha256
```

---

## 2. 运行

### 2.1 FGE 容器

镜像名用 `hfm-matlab-server:latest`（MATLAB R2024a），与 hfm_control `default_config/default.py` 中的 `config.docker_image` 一致。按 hfm_control `README.md` 的做法，先从阿里云拉取，再打 tag：

```bash
docker pull crpi-q4qg69o2szruzmaa.cn-beijing.personal.cr.aliyuncs.com/enn_smart/hfm_server:latest
docker tag crpi-q4qg69o2szruzmaa.cn-beijing.personal.cr.aliyuncs.com/enn_smart/hfm_server:latest hfm-matlab-server:latest
```

手动启动**单个**容器：

```bash
docker run -d --name hfm_fge_2241 --net=host -e LISTEN_PORT=2241 \
  --cpuset-cpus 20-23 --memory 6g --security-opt seccomp=unconfined hfm-matlab-server:latest
```

- 必须加 `--security-opt seccomp=unconfined`，否则 MATLAB 报 `Operation not permitted` 后退出。
- 端口由 `LISTEN_PORT` 指定，与 `run_s1_fge.py --port` 保持一致。
- 容器启动约需 1 分钟。

**注意容器管理与 hfm_control 不同：**
- 直接运行 hfm_control 的 `training_runner_rl.py` 时，`docker_mode=True`（`default.py` 中的默认值）会触发 `default_config/predictor.py::docker_start`。它先执行 `envs/HFMmodel/close_container.py`，**关掉本机所有 hfm 容器**，再用 `start_container.py` 按 CPU 数重新启动一批。
- 不要在跑着核验容器（或别人的 hfm 容器）的机器上直接运行它。
- 适配包的 `run_s1_fge.py` 把 `docker_start` 替换掉了，不启动也不关闭任何容器，只连接上面手动启动的这一个容器（`--port`）。

`--net=host` 会把端口暴露到外网，请用防火墙只允许本机访问。例如：

```bash
iptables -I INPUT -p tcp --dport 2241 ! -i lo -j DROP
```

ip6tables 同样处理。

### 2.2 跑通的命令（参考运行即为这一条）

以下三点必须照做，否则跑的不是已跑通的配置：

1. **FGE 配置用 `fge-yml/20440_150.yml`**（150 ms 起点，`ini_20440_150_v4.1`），通过 `--fge-yml ../fge-yml/20440_150.yml` 传入。不要用 hfm 默认的 `hfm_control/assets/20440.yml`（`ini_20440_400_v4`，400 ms 起点）：不给 `--fge-yml` 时，读的就是这个默认文件。目标表也要同时给 `--target w20440`。
2. **步数必须 `--steps 500`**，对应 150–650 ms。脚本默认 200 步，hfm_control 的 `config.max_steps` 默认 100 步，都不对。
3. **权重是 `adapter/s1_it1080_policy.npz`**，只能经 `adapter/s1_adapter.py::SAdapterController` 运行（`run_s1_fge.py` 默认就加载它）。
   - 这是 numpy 格式的 28→64→64→6 网络，输入是适配层构造的 28 维 S 观测。
   - **不能**用 hfm_control 的 `RayController`（`config.controller.model_path`）加载，也**不能**当作 `hfm_policy.onnx` / torch 导出物直接加载。hfm 的策略输入是 4 维，输出直接是 7 路动作。

```bash
export CODEUP_ROOT=<codeup feature/sgy checkout>     # 默认 /home/nkuai/data/workarea/codeup-sgy
cd adapter
python run_s1_fge.py --port 2241 --psm inverse --steps 500 \
  --target w20440 --fge-yml ../fge-yml/20440_150.yml --tag check_s1
# 结果在 ../results/check_s1/{trace.npz,summary.json,hfm_results/*.h5}
PYTHONPATH=$CODEUP_ROOT:shims:. python plot_urec.py ../results/check_s1 <输出目录>
```

参数说明：

- **观测扰动**：默认 `--mode train`，即 **hfm 噪声 + 3 ms 延迟**。
  - `--mode deploy`：去掉噪声和延迟；
  - `--obs-noise {zero,hfm,s}`：替换四路噪声标准差，`s` 为 S 训练噪声，即 Rmin 0.005，其余同 hfm；
  - `--obs-delay N`：替换延迟步数。
- **其他**：
  - `--psm inverse` 是默认值；
  - `--seed` 默认 0，是噪声随机种子；
  - `--stub` 不连 FGE，只做管线冒烟测试。
- **注意三个默认值不是已跑通的配置**：
  - `--target` 默认为 `hfm`，即 20440.yml 的常值目标；
  - `--fge-yml` 默认为 codeup 的 `assets/20440.yml`，即 400 ms 起点；
  - `--steps` 默认为 200。

  必须像上面那样显式给出 `--target w20440 --fge-yml ../fge-yml/20440_150.yml --steps 500`。

---

## 3. 接口位置（文件 → 函数 → 行号）

codeup 行号均基于 `fce5765`；适配层行号基于本分支。

### 3.1 四维观测

数据流：FGE 原始观测 → 加噪声 → 延迟 → 相对误差 → 控制器。

| 步骤 | 位置 | 内容 |
|---|---|---|
| 观测通道 | codeup `projects/exl_50u/hfm_control/default_config/default.py` 第 48 行 `config.target_keys` | `["Ip", "Rmin", "Rmax", "kappa"]`，单位 A、m、m、无量纲 |
| 观测算子链 | codeup `hfm_control/default_config/system.py::build_system_config` 第 41–45 行 | `observation_operators = [噪声 ×4, delay, error_penalty]` |
| 噪声 | `system.py::fge_observation_preprocess_operators` 第 7–15 行；算子 `fusion_control/operator/signal_ops.py` 第 57 行 `gaussian_noise`（`np.random.normal`，第 103 行） | std：Ip 6000 A（ch0）、Rmin 0.01 m（ch1）、Rmax 0.03 m（ch2）、κ 0.03（ch3），均值 0 |
| 延迟 | 同一函数第 14 行；算子 `signal_ops.py` 第 330 行 `DelaySignal`（step 第 387–414 行） | `delay_steps: 3`，作用于 ch0–3。第 k 步输出第 k−3 步的带噪值，缓冲区用首个值预填 |
| 噪声和延迟的开关 | `system.py` 第 40 行 | `run_mode != "deploy"` 时启用。`run_s1_fge.py` 默认 train，所以启用 |
| 相对误差 | `system.py::fge_error_penalty_operators` 第 18–25 行；算子 `fusion_control/operator/simple_ops.py` 第 141 行 `error_penalty` | 输出 (meas − T)/T，T 取 context 中的动态目标 |
| 目标 | `adapter/run_s1_fge.py::target_array` 第 56–71 行（`w20440`），第 231–239 行以 trajectory 模式写入 `simulator.config["target"]` | 150 ms 取 [336.05 kA, 0.270, 1.115, 1.574]，400 ms 取 [500 kA, 0.332, 1.278, 1.927]，中间线性插值，之后保持常值 |
| 控制器入口 | `adapter/s1_adapter.py::SAdapterController.policy` 第 209 行 | `observation` 是上面 4 维的 (meas − T)/T；`info` 中的 `I_PF` 给线圈电流（不加噪声、不延迟） |
| 28 维观测 | `adapter/s1_adapter.py::SAdapterController.build_obs` 第 181–207 行 | 见下 |

28 维观测各块：

- **err (4)**：e = clip((T − meas)/scale, ±5)，scale = [25 kA, 0.02, 0.05, 0.1]，Ip 换算成 kA。常量在第 29–31 行。
- **dref (4)**：clip(50 ms × 目标变化率 / scale, ±5)。变化率按目标表逐 ms 中心差分，第 187–200 行。
- **prev (6)**：上一步 S 电压按盒子归一化到 [−1, 1]，第 201 行。
- **coil (11)**：clip(I_PF / 限流, ±1.2)。限流为 CS 30 kA、PF1–2 14 kA、其余 12 kA，第 32–33 行、第 202 行。
- **z (3)**：积分列。本模型不启用积分，恒为 0。

### 3.2 动作到电压（S 训练映射，适配层内）

位置：`adapter/s1_adapter.py::SAdapterController.policy` 第 216–219 行。

```
a   = clip(SPolicy(obs28), -1, 1)                 # SPolicy.__call__ 第 98–102 行：28→64→64→6，tanh
v_S = clip(b + a·(hi − lo)/2, lo, hi)             # 6 对：CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10
```

常量在第 34–37 行：

| 线圈对 | lo [V] | hi [V] | (hi−lo)/2 [V] | b [V]（14488@700 反演电压，成对取均值；PF3-4 为 0） |
|---|---|---|---|---|
| CS | −1499 | 100 | 799.5 | −35.83476 |
| PF1-2 | −230 | 230 | 230 | 16.674495 |
| PF3-4 | −172 | 172 | 172 | 0 |
| PF5-6 | −172 | 172 | 172 | 4.736041 |
| PF7-8 | −348 | 348 | 348 | −178.1175 |
| PF9-10 | −348 | 348 | 348 | −221.9924 |

### 3.3 PSM 逆映射（适配层）及 hfm 侧的正向链

适配层：`adapter/s1_adapter.py::SAdapterController`。

```
# __init__ 第 129–132 行：系数取 fit_params 的第 [0,1,3,5,7,9] 行（CS, PS1, PS3, PS5, PS7, PS9；PAIR_FIRST_SUPPLY 第 41 行）
UOUT_j = (v_S,j − intercept_j) / slope_j          # policy 第 220–221 行（psm_mode = "inverse"）
UOUT7  = [UOUT_0..5, VS=0]                        # 第 224 行（vs_uout 默认 0，VS 由 FGE PID 接管）
UOUT7  = clip(UOUT7, hfm action_min, hfm action_max)   # 第 225 行
a_hfm  = (UOUT7 − min)/(max − min)·2 − 1          # 第 226 行，返回给 hfm_control
```

- 系数文件：hfm 配置的 `config.predictor.psm_config_path`，即 codeup `projects/exl_50u/envs/HFMmodel/psm_config/fitting_coefficients_v4.mat`。路径在 `default.py` 第 61–63 行设定，经 `predictor.py` 第 102–103 行传入，由 `run_s1_fge.py` 第 216 行交给适配层。
- `20440_150.yml` 里的 `psm_config_path` 字段 Python 端不读取。
- v4 中成对电源的系数相同，所以 6 路逆映射是完整的。
- hfm 盒子：`default.py` 第 72–73 行，min = [−1499, −230, −172, −172, −348, −348, −270]，max = [100, 230, 172, 172, 348, 348, 270]。

| 电源 | slope | intercept [V] |
|---|---|---|
| CS | 0.958 | 113 |
| PS1 / PS2 | 0.7733 | −4.3825 |
| PS3 / PS4 | 0.7942 | −6.9658 |
| PS5 / PS6 | 0.9053 | −8.9258 |
| PS7 / PS8 | 0.8621 | 3.5469 |
| PS9 / PS10 | 0.8452 | 27.7839 |
| VS | 0.3528 | −10.5279（hfm 中 VS 绕过 PSM，不使用） |

hfm 侧的正向链（codeup，未改动）：

1. **rescale**：`system.py` 第 50–57 行；`simple_ops.py` 第 329 行 `RescaleOperator`，`forward_mode=False`，step 第 410–418 行。UOUT = (a+1)/2·(max−min) + min，不截断。
2. **voltage_mapping**：`system.py` 第 58 行；`simple_ops.py` 第 588–601 行。7 路展开为 12 路，索引 [0,1,1,2,2,3,3,4,4,5,5,6]。
3. **uout_to_urec**：见 3.4。
4. **PSM 正向**：`envs/HFMmodel/hfm_predictor.py::HFMSocketPredictor._power_model` 第 334–382 行，在 `step()` 第 446–447 行于 `use_psm=True` 时调用。V_act[i] = slope[i]·UREC[i] + intercept[i] + voltage_bias[i]，i = 0…10；voltage_bias 默认 0；VS（i = 11）绕过 PSM。

### 3.4 变化率限制 uout_to_urec

| 项 | 位置 |
|---|---|
| 配置 | codeup `system.py` 第 59–72 行：`um_values = [1500, 231, 231, 173, 173, 173, 173, 348, 348, 348, 348, 80]`，`rate_deg = 7.2`，`previous_voltage_key = "actions"` |
| 实现 | codeup `fusion_control/operator/signal_ops.py` 第 271–327 行 `UoutToUrecOperator.step` |

公式（逐通道，作用在 PSM 之前的 UOUT 上）：

```
θ    = arcsin(clip(UOUT / Um, −1, 1))
θp   = arcsin(clip(UREC_prev / Um, −1, 1))        # 第一步 UREC_prev = clip(UOUT, ±Um)
UREC = Um · sin(θp + clip(θ − θp, −7.2°, +7.2°))
```

- 在 0 V 附近每步最大变化 Um·sin 7.2°：CS 188 V，PF1-2 29 V，PF3-6 21.7 V，PF7-10 43.6 V，VS 10 V。
- 适配层不补偿这一步，S 训练 plant 里也没有这一步。
- 参考运行中，hfm h5 的 `actions`（即 UREC）逐步最大变化为 [187.9, 29.0, 29.0, 21.6, 21.6, 21.5, 21.5, 42.5, 42.5, 43.6, 43.6] V，与上限一致。
- 实际电压的核验方法：`plot_urec.py` 用 h5 的 UREC 计算 slope·UREC + intercept。不要用 `trace.npz` 里的 `expected_actual`，它没有计入速率限制。

### 3.5 延迟与噪声（默认 = hfm）

- **默认**：`run_s1_fge.py` 不加 `--obs-noise` / `--obs-delay` 时，原样使用 hfm 的 `fge_observation_preprocess_operators`，即 3.1 节的 6000 A / 0.01 / 0.03 / 0.03 噪声和 3 步延迟。
- **替换**：`run_s1_fge.py` 第 75–79 行 `OBS_NOISE_STD`，第 82–106 行 `load_hfm_config`。给参数时，运行前替换 hfm `system` 模块里的同名函数，只改噪声 std 和 delay_steps，算子类型和顺序不变。
- 每次运行都会把实际生效的 `observation_operators` 打印到标准输出第一行，可直接核对。
- 随机性：噪声用 `np.random`，种子由 `--seed` 设定（默认 0）。同一环境下结果逐位可复现。

---

## 4. 参考结果（默认 hfm 噪声 + 3 ms 延迟，命令见 2.2 节）

`reference/run_summary.json` 的四路平均 |相对误差|（Ip / Rmin / Rmax / κ）：

| 区间 | Ip | Rmin | Rmax | κ |
|---|---|---|---|---|
| 全程 150–650 ms | 2.41% | 2.30% | 4.59% | 5.49% |
| 爬升 150–400 ms | 3.90% | 2.47% | 5.59% | 7.89% |
| 平顶 400–650 ms | 0.92% | 2.12% | 3.59% | 3.09% |
| 末 50 步 | 1.31% | 1.00% | 2.47% | 4.99% |

其他参考值：

- 跑满 500/500 步，墙钟约 63 s；
- 末值：Ip 492.83 kA、Rmin 0.3262、Rmax 1.3078、κ 2.0183；
- 线圈电流最大为限流的 59%。
- 速率限制生效的步数比例（`reference/urec_summary.json`）：CS 1.6%、PF1-2 33.0%、PF3-4 0.2%、PF5-6 24.6%、PF7-8 7.4%、PF9-10 29.4%。
- 实际电压与 S 指令电压之差：均值 ≤ 5.6 V，最大 77 V（PF9-10）。

相同 codeup 版本、相同包版本、`--seed 0` 时应逐位一致。numpy 版本不同时，噪声序列会不同，数值会有小幅差异。

---

## 5. 已知差异（核验时请留意）

1. **速率限制**：`uout_to_urec` 只在 hfm 闭环里有，S 训练 plant 里没有（训练 plant 未改）。
2. **噪声和延迟**：S 训练用的噪声为 Rmin 0.005（其余三路同 hfm），延迟 4 步；本包默认按 hfm 取 Rmin 0.01、延迟 3 步。6 组对比显示，噪声和延迟对四路平均误差的影响 ≤ 0.5 个百分点。
3. **偏置**：固定为训练偏置 14488@700，没有使用 20440 自己的反演电压，因为拿不到 20440 的数据。
4. **目标**：20440 目标是构造的。hfm_control 和 FGE 镜像里都没有 20440 的时变目标。
5. **Rmax / κ 偏高**：爬升段 Rmax 偏高约 9%、κ 偏高约 15%，平顶段逐步收敛。这在零噪声下同样存在，与观测扰动无关。
