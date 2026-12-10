# S 种子 1 第 1080 轮 · FGE 独立运行包

这是一个独立的包，用来把 S 种子 1 第 1080 轮策略接到 FGE（hfm_server 容器）上跑闭环，供上机同事核验。

- **不依赖 codeup**：运行时不 import、也不调用 codeup 中的 `hfm_control` 或 `fusion_control`。
- **自带全部组件**：闭环所需的算子、PSM 系数、FGE 配置、socket 接口、25 维观测构造、策略权重和运行脚本，都在本包里。
- **与 hfm_control 对齐**：目录、文件名、配置函数名和参数名都照 hfm_control（codeup `feature/sgy`，提交 `fce5765`）。算子的数值实现照 `fusion_control` 同名算子逐行移植，dtype 一致。
- **已在 FGE 上验证**：与原先经 codeup 运行的参考结果（第 10 节配置）逐位一致，见第 4 节。

| 项 | 取值 |
|---|---|
| 模型 | S 种子 1 第 1080 轮，`checkpoint_000107`，global_timestep 1036800（= 1080 × 960）；无积分、无微分 |
| 策略输入 | 25 维（不带积分列），见 3.2 节 |
| 观测扰动（默认） | hfm 噪声：Ip 6000 A、Rmin 0.01 m、Rmax 0.03 m、κ 0.03；四路观测各延迟 3 步（1 步 = 1 ms） |
| FGE 起点 | 20440 炮，`ini_20440_150_v4.1`（150 ms），控制 150–650 ms，共 500 步 |
| 动作链 | PSM 逆映射 → hfm 7 路动作 → rescale → voltage_mapping → `uout_to_urec`（7.2°/步）→ PSM 正向 → FGE |
| VS | 由 FGE 内部 PID 控制（`use_pid_z=True`），策略给 VS 的 UOUT 为 0 |
| 目标 | 20440 构造目标：150 ms → 400 ms 线性爬升，之后保持常值 |
| 偏置 | 训练偏置 14488@700 |

本包不含密钥，不含 codeup 代码，不含训练 plant 的代码或改动，也不含训练检查点目录。权重只有一个从检查点导出的约 27 KB 推理文件。

---

## 1. 目录与文件

目录结构照 codeup：`projects/exl_50u/hfm_control/...` 和 `projects/exl_50u/envs/...` 两棵目录与 codeup 同名。`fc_lite/` 放从 `fusion_control` 移植过来的最小部件，模块路径与 `fusion_control` 的一一对应。这里特意改名为 `fc_lite`，以免与真正的 `fusion_control` 同名而互相遮蔽。

```
README.md
requirements.txt
fc_lite/                                         ← fusion_control 的最小移植
  operator/base_operators.py                     ← BaseOperator / OperatorPipeline / 注册表
  operator/simple_ops.py                         ← extract2numpy, error_penalty, merge_target, rescale, voltage_mapping
  operator/signal_ops.py                         ← gaussian_noise, delay, uout_to_urec
  utils/context_info.py                          ← get_info_value（uout_to_urec 读上一步 UREC 用）
  controller/base_controller.py                  ← BaseController.step（算子管线 → policy → 算子管线）
  predictor/docker_socket_predictor.py           ← TCP 行协议 INIT/RESET/STEP/EXIT
projects/exl_50u/
  envs/HFMmodel/hfm_predictor.py                 ← HFMSocketPredictor（PSM 正向 + FGE 观测解析）
  envs/HFMmodel/psm_config/fitting_coefficients_v4.mat
  envs/Environment_enn/fge_simulator.py          ← FGESimulator + TargetProvider
  hfm_control/
    assets/20440_150.yml                         ← FGE 配置（150 ms 起点）
    default_config/default.py                    ← get_config()
    default_config/system.py                     ← 观测 / 动作算子配置
    default_config/predictor.py                  ← socket 与 fge_init_config
    default_config/simulator.py                  ← 仿真器配置
    default_config/controller.py                 ← 控制器配置
    best/s1_it1080_policy_obs25.npz              ← 策略权重（第一层 25 输入）
    s1_controller.py                             ← S 控制器：4 维 → 25 维 → 策略 → PSM 逆映射 → 7 路动作
    run_s1_fge.py                                ← 闭环运行脚本
    plot_urec.py                                 ← 核验出图
    stub_engine.py                               ← 离线替身引擎（只用于管线自检）
reference/                                       ← 参考运行的 summary 与图
```

### 1.1 每个文件的作用

| 文件 | 作用 | 对应 codeup 文件 |
|---|---|---|
| `projects/exl_50u/hfm_control/default_config/default.py` | `get_config(docker_port, max_steps, run_mode, target)`：读 yml，设定观测名、动作名、hfm 动作盒、PSM 路径、模型路径、目标，再依次调用下面四个 `build_*_config`。另有 `w20440_trajectory(n)`，用来生成 20440 目标表。 | `hfm_control/default_config/default.py::get_config` |
| `.../default_config/system.py` | `fge_observation_preprocess_operators()`（噪声和延迟）、`fge_error_penalty_operators()`、`build_system_config()`（观测、目标、输出、动作四条算子链）。数值与 codeup 相同。 | `hfm_control/default_config/system.py`（同名函数） |
| `.../default_config/predictor.py` | `build_socket_config()`、`build_predictor_config()`：设定端口、`use_psm=True`、`psm_config_path`、`fge_init_config`。只保留 `docker_mode=False` 分支，不启停容器。 | `hfm_control/default_config/predictor.py`（没有移植 `docker_start`） |
| `.../default_config/simulator.py` | `build_simulator_config()`：设定观测名、步数、dt 和目标。没有移植 reward。 | `hfm_control/default_config/simulator.py` |
| `.../default_config/controller.py` | `build_controller_config()`：在 codeup 键（model_path、维度、deterministic）之外，加上 S 控制器所需的键，以及四条算子链。 | `hfm_control/default_config/controller.py` |
| `.../hfm_control/assets/20440_150.yml` | FGE 配置，等于 codeup `assets/20440.yml`，只把 `LX_addr` 换成 150 ms 平衡 `ini_20440_150_v4.1.mat`。所有 `.mat` 路径都是 FGE 镜像内部的路径。 | `hfm_control/assets/20440.yml` |
| `.../hfm_control/best/s1_it1080_policy_obs25.npz` | 策略权重，由 `checkpoint_000107/policy_state.pkl` 导出：W0 (64×25)、b0、W1 (64×64)、b1、W2 (6×64)、b2、log_std、global_timestep、source_npz_sha256。训练时第一层是 64×28，后 3 列接积分通道，本模型积分关闭，这 3 个输入恒为 0；已删去这 3 列和 kappa_w（积分 κ 的输入权重，全为 0），其余权重逐位不变。原 28 输入文件 sha256 `42c6d18e4e7351bce818dd8fa10bf8ef5d207c973abb19b98fd61ce3f9d37754`（记在 `source_npz_sha256`），本文件 sha256 `be2b113591027b261843632409b6476cdcb0c0781a07d1a9a1625d07091a5622`。 | 对应 `config.model_path = <hfm_control>/best` |
| `.../hfm_control/s1_controller.py` | `S1Controller(BaseController)`：在 `policy()` 中构造 25 维观测，前向计算策略均值，再做 PSM 逆映射，输出 7 路 hfm 动作。`build_s_observation()` 负责 4 维 → 25 维，`SPolicy` 是 numpy 实现的 25→64→64→6 网络。 | hfm_control 没有对应文件（hfm 自己的控制器是 RayController） |
| `.../hfm_control/run_s1_fge.py` | 闭环运行脚本。`run_closed_loop()` 的循环与 `fusion_control` `UnitSystem.run_closed_loop` 相同。`main()` 负责命令行参数、组装组件、输出 `trace.npz` 和 `summary.json`。 | 对应 `fusion_control/system/base_system.py::run_closed_loop` |
| `.../hfm_control/plot_urec.py` | 出图：四路跟踪和相对误差；实际电压 = PSM(速率限制后的 UREC)，与 S 指令电压对比；线圈电流。另输出 `s1_urec_summary.json`。图中文字全部为英文，字体 Times New Roman，见 2.3 节。 | — |
| `.../hfm_control/stub_engine.py` | 一阶替身引擎，接口同 `HFMSocketPredictor`。只用于不连 FGE 时检查管线，结果无物理意义。 | 原适配包 `--stub` |
| `projects/exl_50u/envs/HFMmodel/hfm_predictor.py` | `HFMSocketPredictor`：`_power_model()`（PSM 正向）、`_parse_observation()`、`step()`、`reset()`。没有移植可选的 isoflux / Bm 掩膜功能，本模型用不到。 | `envs/HFMmodel/hfm_predictor.py` |
| `projects/exl_50u/envs/HFMmodel/psm_config/fitting_coefficients_v4.mat` | PSM 系数 `fit_params`（12×2）。从 codeup 原样复制，sha256 `2a2e091c2d1f1bc13c8c7f3d26b14d78184e17969cc16b8e6c686d6c444175a7`，与 codeup 文件相同。 | 同路径 |
| `projects/exl_50u/envs/Environment_enn/fge_simulator.py` | `FGESimulator`：`reset()` / `step()`，执行顺序与 codeup 相同（动作先转成 float32，再交给引擎；然后 step 计数加 1，取目标，记录 info）。`TargetProvider`：按步给出 float32 目标。没有 reward，也不写 h5。 | `envs/Environment_enn/fge_simulator.py`、`fusion_control/planner/target_provider.py` |
| `fc_lite/operator/*.py` | 闭环用到的 8 个算子，注册名、参数名和数值都与 `fusion_control/operator/` 中的同名算子一致。 | `fusion_control/operator/{base_operators,simple_ops,signal_ops}.py` |
| `fc_lite/utils/context_info.py` | `get_info_value()`：`uout_to_urec` 用它从历史中取上一步的 UREC。 | `fusion_control/utils/context_info.py` |
| `fc_lite/controller/base_controller.py` | `BaseController.step()`：目标管线 → 观测管线 → 输出管线 → `policy()` → 动作管线。 | `fusion_control/controller/base_controller.py` |
| `fc_lite/predictor/docker_socket_predictor.py` | `DockerSocketPredictor`：TCP 连接、`_protocol_init/reset/step/exit`。没有容器管理。 | `fusion_control/predictor/docker_socket_predictor.py` |
| `reference/run_summary.json` | 本包在 FGE 上的参考运行汇总，见第 4 节。 | — |
| `reference/urec_summary.json`、`reference/*.png` | 由 `plot_urec.py` 生成的速率限制统计和图。 | — |
| `requirements.txt` | 参考运行使用的包版本（Python 3.12.3）。 | — |

---

## 2. 运行

### 2.1 FGE 容器

镜像名用 `hfm-matlab-server:latest`（MATLAB R2024a），与 hfm_control 的 `config.docker_image` 一致。先从阿里云拉取，再打 tag：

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
- `LISTEN_PORT` 要与 `run_s1_fge.py --port` 一致。
- 容器启动约需 1 分钟。
- `--net=host` 会把端口暴露到外网，请用防火墙只允许本机访问，例如 `iptables -I INPUT -p tcp --dport 2241 ! -i lo -j DROP`。ip6tables 同样处理。

本包**不启动、也不关闭**任何容器，只连接 `127.0.0.1:--port`。

注意：如果直接运行 codeup 中 hfm_control 的 `training_runner_rl.py`，并且 `docker_mode=True`（codeup 中的默认值），会先执行 `close_container.py`，**关掉本机所有 hfm 容器**。不要在跑着核验容器的机器上这样做。

### 2.2 跑通的命令（参考运行即为这一条）

```bash
pip install -r requirements.txt
python projects/exl_50u/hfm_control/run_s1_fge.py --port 2241 --steps 500 --seed 0 --out results/check_s1
# 输出：results/check_s1/{trace.npz, summary.json}
TNR_FONT_DIR=<Times New Roman .ttf 所在目录> python projects/exl_50u/hfm_control/plot_urec.py results/check_s1 results/check_s1/plots
```

在包的根目录执行即可，不需要设置 `PYTHONPATH`，脚本会自己把包根目录加入 `sys.path`。

- 默认值就是跑通的配置：`assets/20440_150.yml`、`--steps 500`、20440 目标、hfm 噪声加 3 ms 延迟、PSM 逆映射、`uout_to_urec`、VS 由 PID 控制。
- `--mode deploy`：去掉噪声和延迟，与 codeup 中 `run_mode="deploy"` 的行为相同。
- `--seed`：numpy 全局随机种子，决定观测噪声序列，默认 0。
- `--stub`：不连 FGE，用替身引擎检查管线。
- 运行时，标准输出的第一行会打印实际生效的 `observation_operators`，可以直接核对。
- 一次 500 步约 61 s（4 核容器）。

**权重只能经 `S1Controller` 运行。** 它是 numpy 格式的 25→64→64→6 网络，输入是 `build_s_observation()` 构造的 25 维 S 观测。不能用 hfm_control 的 RayController 加载，也不能当作 onnx 或 torch 导出物加载：hfm 自己的策略输入是 4 维，输出直接是 7 路动作。

### 2.3 绘图字体

`plot_urec.py` 的标题、坐标轴、图例、标注和表头全部为英文，字体为 Times New Roman，图中没有中文。

- 系统里装有 Times New Roman 时可以直接运行。
- 没装时，把 Times New Roman 的 `.ttf` 文件放到一个目录，并用环境变量 `TNR_FONT_DIR` 指向它（例如从微软 core fonts 的 `times32.exe` 中解出的 `Times.TTF` 等）。
- 找不到该字体时脚本直接报错退出，不会换用其他字体。字体文件不随本包分发。

---

## 3. 接口在哪里（文件 → 函数）

### 3.1 闭环一步的数据流

```
run_s1_fge.py::run_closed_loop
  ├─ controller.step(obs4, target4, history)            fc_lite/controller/base_controller.py::BaseController.step
  │    ├─ 观测管线（default_config/system.py::build_system_config → observation_operators）
  │    │    extract2numpy[Ip,Rmin,Rmax,kappa] (float32)
  │    │    → gaussian_noise ch0..3                     fc_lite/operator/signal_ops.py::GaussianNoise.step
  │    │    → delay 3 步                                fc_lite/operator/signal_ops.py::DelaySignal.step
  │    │    → error_penalty (meas−T)/T                  fc_lite/operator/simple_ops.py::ErrorPenaltyOperator.step
  │    │    → merge_target("default")                   fc_lite/operator/simple_ops.py::MergeTargetOperator.step
  │    ├─ policy(rel4, …, history)                      hfm_control/s1_controller.py::S1Controller.policy
  │    │    → 25 维观测                                 hfm_control/s1_controller.py::build_s_observation
  │    │    → a = clip(SPolicy(obs25), ±1)              hfm_control/s1_controller.py::SPolicy.__call__
  │    │    → v_S → PSM 逆映射 → UOUT7 → a_hfm（7 路，[-1,1]）
  │    └─ 动作管线（system.py::build_system_config → action_operators）
  │         rescale(forward_mode=False)                 fc_lite/operator/simple_ops.py::RescaleOperator.step
  │         → voltage_mapping 7→12                      fc_lite/operator/simple_ops.py::VoltageMappingOperator.step
  │         → uout_to_urec 7.2°/步                      fc_lite/operator/signal_ops.py::UoutToUrecOperator.step
  └─ simulator.step(UREC12)                             envs/Environment_enn/fge_simulator.py::FGESimulator.step
       → float32 → PSM 正向                             envs/HFMmodel/hfm_predictor.py::HFMSocketPredictor._power_model
       → STEP 到 FGE                                    fc_lite/predictor/docker_socket_predictor.py::_protocol_step
       → 观测解析                                       envs/HFMmodel/hfm_predictor.py::HFMSocketPredictor._parse_observation
```

### 3.2 四维观测 → 25 维（`s1_controller.py::build_s_observation`）

输入：

- `rel_err4`：观测管线的输出 (meas − T)/T，已加噪声并延迟 3 步；
- `target_raw`：本步目标，由 `S1Controller._target` 从 `history["info"][-1]["target"]` 读取；
- `coil_amps`：`I_PF[:11]`，由 `S1Controller._coil_amps` 从 `history["info"][-1]["observation"]` 读取，不加噪声、不延迟；
- `prev_volts`：上一步的 S 电压，第一步为偏置；
- `target_traj`、`k`：目标表和步号。

输出 25 维，分四块，顺序即下标：

| 下标 | 分量 | 公式 |
|---|---|---|
| 0–3 | e：Ip、Rmin、Rmax、κ 的跟踪误差 | clip((T − meas)/scale, ±5)，其中 T − meas = −rel·T，Ip 换算成 kA；scale = [25 kA, 0.02 m, 0.05 m, 0.1]（`S_ERR_SCALE`） |
| 4–7 | dref：Ip、Rmin、Rmax、κ 的目标变化率 | clip(50 ms × (T[k+1] − T[k−1])/2 / scale, ±5)，按目标表逐 ms 中心差分 |
| 8–13 | prev：上一步 S 电压，依次为 CS、PF1-2、PF3-4、PF5-6、PF7-8、PF9-10 | 按 [lo, hi]（3.3 节）归一化到 [−1, 1]（`box_normalized`）；第一步取偏置 |
| 14–24 | coil：CS、PF1 … PF10 的线圈电流 | clip(I_PF / 限流, ±1.2)，限流为 CS 30 kA、PF1–2 14 kA、其余 12 kA（`S_COIL_LIMIT_A`） |

训练时的观测是 28 维，最后 3 维是积分列（Ip、Rmin、Rmax 的条件积分）。本模型不启用积分，这 3 维恒为 0，所以本包去掉了这 3 维，同时删去第一层对应的 3 列输入权重（见 1.1 节权重文件）。其余 25 维的构造、动作和电压映射都不变。

### 3.3 动作 → 电压（`s1_controller.py::S1Controller.policy`）

```
a     = clip(SPolicy(obs25), -1, 1)                  # 25→64→64→6，tanh 隐层，取策略均值
v_S   = clip(b + a·(hi − lo)/2, lo, hi)              # 6 对：CS, PF1-2, PF3-4, PF5-6, PF7-8, PF9-10
UOUT  = (v_S − intercept) / slope                    # PSM 逆映射，取 fit_params 第 [0,1,3,5,7,9] 行
UOUT7 = clip([UOUT, VS=0], action_min, action_max)
a_hfm = (UOUT7 − action_min)/(action_max − action_min)·2 − 1   # 返回 float32，交给动作管线
```

| 线圈对 | lo [V] | hi [V] | b [V]（14488@700） | PSM slope | PSM intercept [V] |
|---|---|---|---|---|---|
| CS | −1499 | 100 | −35.83476 | 0.958 | 113 |
| PF1-2 | −230 | 230 | 16.674495 | 0.7733 | −4.3825 |
| PF3-4 | −172 | 172 | 0 | 0.7942 | −6.9658 |
| PF5-6 | −172 | 172 | 4.736041 | 0.9053 | −8.9258 |
| PF7-8 | −348 | 348 | −178.1175 | 0.8621 | 3.5469 |
| PF9-10 | −348 | 348 | −221.9924 | 0.8452 | 27.7839 |

- 常量 `S_ACTION_MIN/MAX`、`S_BIAS_V` 和 `PAIR_FIRST_SUPPLY` 定义在 `s1_controller.py` 文件开头。
- PSM 系数在 `S1Controller.__init__` 中从 `psm_config_path` 读取。v4 中成对电源的系数相同。
- VS 的系数是 0.3528 / −10.5279，但 hfm 中 VS 绕过 PSM，不使用。
- hfm 动作盒 `action_min/max` 定义在 `default.py`：[−1499, −230, −172, −172, −348, −348, −270] / [100, 230, 172, 172, 348, 348, 270]。

### 3.4 hfm 动作链（`system.py::build_system_config` → `action_operators`）

1. **rescale**（`forward_mode=False`，float32）：UOUT = (a+1)/2·(max − min) + min，不截断。
2. **voltage_mapping**：7 路展开为 12 路，索引 [0,1,1,2,2,3,3,4,4,5,5,6]。
3. **uout_to_urec**：参数为 `um_values = [1500, 231, 231, 173, 173, 173, 173, 348, 348, 348, 348, 80]`、`rate_deg = 7.2`、`previous_voltage_key = "actions"`。

   ```
   θ    = arcsin(clip(UOUT/Um, −1, 1))
   θp   = arcsin(clip(UREC_prev/Um, −1, 1))     # 第一步 UREC_prev = clip(UOUT, ±Um)
   UREC = Um·sin(θp + clip(θ − θp, ±7.2°))
   ```

   - 上一步的 UREC 来自 `run_closed_loop` 记录的 `history["actions"][-1]`，由 `fc_lite/utils/context_info.py::get_info_value` 读取。
   - 在 0 V 附近，每步最大变化为 Um·sin 7.2°：CS 188 V，PF1-2 29 V，PF3-6 21.7 V，PF7-10 43.6 V，VS 10 V。

4. **PSM 正向**（`hfm_predictor.py::HFMSocketPredictor._power_model`）：V[i] = slope[i]·UREC[i] + intercept[i] + voltage_bias[i]，i = 0…10，`voltage_bias` 默认为 0；VS（i = 11）直通。UREC 先在 `FGESimulator.step` 中转成 float32，再交给 PSM。

### 3.5 噪声与延迟（`system.py::fge_observation_preprocess_operators`）

- 噪声：`gaussian_noise` 依次作用于 ch0（Ip，std 6000 A）、ch1（Rmin，0.01 m）、ch2（Rmax，0.03 m）、ch3（κ，0.03），均值为 0。每路每步调用一次 `np.random.normal`，结果转成 float32。
- 延迟：`delay` 作用于 ch0–3，`delay_steps = 3`。第 k 步输出第 k − 3 步的带噪值；缓冲区在第一步用第一个带噪值预先填满。
- 开关：`run_mode != "deploy"` 时启用。
- 改噪声或延迟：直接改 `system.py` 中这个函数的 std 或 `delay_steps`。

### 3.6 目标（`default.py::w20440_trajectory`，`fge_simulator.py::TargetProvider`）

- 150 ms 取 [336.05 kA, 0.270, 1.115, 1.574]（FGE 在 150 ms 起点的输出），400 ms 取 [500 kA, 0.332, 1.278, 1.927]（codeup `assets/20440.yml`）。两点之间线性插值，400 ms 之后保持常值。
- 目标以 trajectory 模式写入 `config.targets`，`TargetProvider` 按步给出 float32 值。
- 同一张表也作为 `controller.target_trajectory` 传给控制器，用于计算 dref。

### 3.7 FGE 接口（`fge_init_config`，`default_config/predictor.py::build_predictor_config`）

INIT 时发送的字段依次为：L_addr、LX_addr、signeo、output_shape=True、debug_mode=False、use_pid_z=True、z_target（来自 yml 的 Z，即 −0.015）、use_linear=True、Lp_scale（0.7）。其余字段取自 `assets/20440_150.yml`。RESET 时不带参数。

---

## 4. 参考结果与一致性

`reference/run_summary.json` 是用本包按 2.2 节命令在 FGE 上跑出来的结果：跑满 500/500 步，墙钟约 61 s。

四路平均 |相对误差|（由 `reference/urec_summary.json` 换算为百分比）：

| 区间 | Ip | Rmin | Rmax | κ |
|---|---|---|---|---|
| 全程 150–650 ms | 2.41% | 2.30% | 4.59% | 5.49% |
| 爬升 150–400 ms | 3.90% | 2.47% | 5.59% | 7.89% |
| 平顶 400–650 ms | 0.92% | 2.12% | 3.59% | 3.09% |
| 末 50 步 | 1.31% | 1.00% | 2.47% | 4.99% |

- 末值：Ip 492.83 kA、Rmin 0.3262、Rmax 1.3078、κ 2.0183。
- 线圈电流最大为限流的 59%。
- 速率限制生效的步数比例：CS 1.6%、PF1-2 33.0%、PF3-4 0.2%、PF5-6 24.6%、PF7-8 7.4%、PF9-10 29.4%。

**与原经 codeup 运行的结果对比**：原运行用 codeup `fce5765` 的 hfm_control 加适配器，28 维观测（`v20440_S_s1_it1080_urec`）。本包改为 25 维后，在 FGE 上重跑了同一配置，并与原运行的 `trace.npz` 逐项比较：

- FGE 原始观测（四路、I_PF、Z）、发给 FGE 的 12 路 UREC、相对误差：最大差均为 0，逐位一致。
- 四路误差 2.41 / 2.30 / 4.59 / 5.49 % 和末值也逐位相同。
- 策略网络的 float64 输出 `a` 有 ULP 级差异：最大 2.8e-16，最大相对差 1.8e-13。由此带来的 S 电压差最大 1.7e-13 V，prev 观测块的差最大 4.4e-16。
  - 原因是 OpenBLAS 对 64×28 和 64×25 两种矩阵向量乘的累加顺序不同。补上的 3 个输入恒为 0，本身不改变数值。
  - 试过逐列顺序累加、numpy 求和、einsum 等写法，都不能逐位复现 OpenBLAS 在 28 列时的结果。
  - 控制器输出给 hfm 动作链的 7 路动作是 float32，ULP 级差异在这一步被舍入抹平，500 步全部逐位相同。所以发给 FGE 的电压和 FGE 的全部输出都与 28 维时逐位一致。

用同样的包版本（`requirements.txt`）并且 `--seed 0` 时，应得到逐位相同的结果。numpy 版本不同时，噪声序列可能不同，数值会有小幅差异。

---

## 5. 已知差异（核验时请留意）

1. **速率限制**：`uout_to_urec` 只在本闭环里有，S 训练 plant 里没有（训练 plant 未改）。
2. **噪声和延迟**：S 训练用的噪声 Rmin 为 0.005（其余三路同 hfm），延迟 4 步；本包默认按 hfm 取 Rmin 0.01、延迟 3 步。6 组对比显示，噪声和延迟对四路平均误差的影响不超过 0.5 个百分点。
3. **偏置**：固定为训练偏置 14488@700，没有用 20440 自己的反演电压，因为拿不到 20440 的数据。
4. **目标**：20440 目标是构造的。hfm_control 和 FGE 镜像里都没有 20440 的时变目标。
5. **Rmax 和 κ 偏高**：爬升段 Rmax 偏高约 9%，κ 偏高约 15%，平顶段逐步收敛。零噪声下同样如此，与观测扰动无关。
6. **与 hfm_control 的结构差异**：
   - 没有 RL 训练、reward、h5 输出和容器启停；
   - `hfm_shot` 取 `"20440_150"`，因为 yml 文件名带起点；
   - `docker_port` 默认 2241；
   - `max_steps` 默认 500；
   - `model_path` 直接指向 npz 文件。
