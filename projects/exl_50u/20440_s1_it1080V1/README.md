# 20440_s1_it1080V1：S 策略（种子 1，第 1080 轮）+ HFM 部署包

本包按 MPC 部署示例 `20440_isoflux_mpcV1` 的格式整理，只有 `default_config/` 下的六个 py 文件和 `assets/`。

- 控制器用 codeup 现成的 `RayController`（`controller_backend = "ray"`）。它读取 `assets/s1_it1080_policy.onnx`，即 S 种子 1 第 1080 轮策略的均值网络。
- 不另带控制器类和运行脚本。
- 观测和动作的前后处理全部写在 `system.py` 的算子配置里，其中两步是本包自定义的算子（原因见后文）。
- 与示例相同，默认**不加测量噪声、无观测延迟**。噪声和延迟算子在 `system.py` 里已经生成，但默认不接入，打开方法见“噪声与延迟开关”一节。

## 运行

跑法与示例相同：

- 用 codeup 的通用闭环入口 `cross_valid/closed_loop/run_system.py`，它按 `controller_backend` 选控制器。
- 需要一个已在监听的 HFM 容器，端口为 `default.py` 中的 `config.docker_port`（2241）。
- 本包不负责启动容器（`docker_mode=False`）。

```bash
conda activate fusioncontrol
cd <codeup 仓库根目录>                # 含 fusion_control/ 和 projects/ 的那一层
cp -r <本分支>/projects/exl_50u/20440_s1_it1080V1 projects/exl_50u/
export PYTHONPATH=$PWD
python projects/exl_50u/cross_valid/closed_loop/run_system.py \
    --config projects/exl_50u/20440_s1_it1080V1/default_config/default.py
```

运行环境需要安装 `onnxruntime`（codeup 的 requirements.txt 已列出 1.22.0）。

结果写到 `results/S1_it1080_HFM/`，包括：

- `Closed Loop Test_*.h5`：其中 `actions` 是 N×12 的执行电压 UREC，`plot_info/observation` 是 HFM 的原始输出。
- tracking / actions 两张图。

默认配置没有随机项，每次运行结果相同。打开噪声后要注意，`run_system.py` 不设随机种子，每次运行的噪声都不同。

## 噪声与延迟开关

写法与示例一致：`build_system_config` 中先算出 `disturbance_operators = fge_observation_preprocess_operators(config)`，但 `system.observation_operators` 只接入 `policy_operators`。

`fge_observation_preprocess_operators` 生成两类算子，都只作用于通道 0–3：

- `gaussian_noise`：标准差按 `default.py` 的 `config.noise_std_groups`，即 hfm 的 6000 A / 0.01 / 0.03 / 0.03。
- `delay`：`config.obs_delay_steps = 3` 步。

要打开时，把 `system.py` 中这一句

```python
system.observation_operators = [
    *policy_operators,
]
```

改为

```python
system.observation_operators = [
    *disturbance_operators,
    *policy_operators,
]
```

噪声和延迟必须排在前面，作用在原始测量值上。只要延迟不要噪声，就把 `noise_std_groups` 设为空列表 `[]`。`run_mode = "deploy"` 时 `disturbance_operators` 为空。

## 文件对照

| 本包文件 | 对应示例文件 | 作用 | 接口 |
|---|---|---|---|
| `assets/20440.yml` | `assets/20440.yml` | FGE 初始化参数，与示例逐字节相同（LX 为 `ini_20440_400_v4.mat`） | `default.py` 用 `yaml.safe_load` 读成 `config.fge_config` |
| `assets/fitting_coefficients_v4.mat` | 同名文件（sha 相同） | PSM 系数，平台 predictor 用它做正向映射（`use_psm = True`）；逆映射所需的 6 行系数已作为常量抄进 `controller.py`，不另读文件 | `config.psm_config_path` |
| `assets/s1_it1080_policy.onnx` | `assets/fgel_mpc_20440.npz` | S 策略均值网络：26→64→64→7，输入为 float32 | `config.model_path` → `controller.model_path`，由 `RayController.load_model` 读取 |
| `default_config/__init__.py` | 同名（空） | — | — |
| `default_config/default.py` | 同名 | 配置入口：路径、端口、目标、步数、噪声、维度 | `get_config(docker_mode=False)` |
| `default_config/controller.py` | 同名 | RayController 配置和 S 的常数；文件头写明观测布局 | `build_controller_config(config)` |
| `default_config/predictor.py` | 同名 | HFM socket 与 FGE 初始化 | `docker_start(...)`、`build_socket_config(config)`、`build_predictor_config(config)` |
| `default_config/simulator.py` | 同名 | simulator 配置；奖励为空 | `build_reward_config(config)`、`build_simulator_config(config)` |
| `default_config/system.py` | 同名 | 观测与动作算子，以及两个自定义算子 | `fge_observation_preprocess_operators(config)`、`fge_policy_observation_operators(config)`、`fge_action_operators(config)`、`build_system_config(config)`；算子类 `SPolicyObservation`、`SPolicyCommand` |

## 每步的数据流

观测从 simulator 出来时是 16 维：`target_keys = [Ip, Rmin, Rmax, kappa, I_PF]`，与示例一样按键展平，I_PF 占 12 维。依次经过：

1. （默认不接入）`gaussian_noise` 和 `delay`，见上一节。
2. `error_penalty`（penalty_flag=False）得到 meas − T。
3. `scale`（−1/err_scale）和 `clamp`（±5）得到 e。
4. 对通道 4–14：`scale`（1/线圈限值）和 `clamp`（±1.2）得到 coil。第 15 路 VS 线圈电流原样保留，ONNX 中它的权重为 0。
5. `SPolicyObservation` 追加 dref（4 维）和 prev（6 维），得到 26 维，送入 ONNX。

动作从 `RayController` 出来：ONNX 输出 7 路，按 [-1, 1] 裁剪，第 7 路 VS 恒为 0。依次经过：

1. `rescale`：[-1, 1] 直接映射到 UOUT，PSM 逆映射已并进它的 min/max（见下）。VS 的 min、max 都为 0，输出 0。
2. `SPolicyCommand` 把 UOUT 换算回 6 路指令电压并记下：v = clip(s·U + c, u_min, u_max)。
3. `clamp`（UOUT box）。
4. `voltage_mapping`（按 u_map 展开为 12 路）。
5. `uout_to_urec`（每步最多变化 7.2°），得到 UREC 并发给 HFM；平台 predictor 再做 PSM 正向映射，正向 PSM 照常开启。

**PSM 逆映射并进 rescale 常量**：包里没有逆映射系数文件，也不用 `psm_inverse` 算子。

- S 的指令电压是 v = u_init + a·half，其中 half = (u_max − u_min)/2。PSM 正向为 v = s·U + c，逆映射 U = (v − c)/s 是逐通道仿射变换。
- 因此 `rescale` 的 min/max 直接写成 ((u_init ∓ half) − c)/s。
- s、c 取 `fitting_coefficients_v4.mat` 中 `fit_params` 的第 0/1/3/5/7/9 行，即 CS、PS1、PS3、PS5、PS7、PS9；成对线圈用前一个的系数。它们作为数值常量 `controller.psm_slope`、`controller.psm_offset` 写在 `controller.py` 中。
- 原链先把 v 裁到 [u_min, u_max]，逆映射后再把 U 裁到同一 box。s > 0 时，两次裁剪等于把 U 裁到两个区间的交集，所以第 3 步 clamp 的上下限取这个交集。
  - 与 UOUT box 相比只有 CS 上限不同：(100 − 113)/0.958 = −13.57 V。
  - 400–500 ms 场景中这两个 box 都没有触发。

## 两个自定义算子（`system.py`）

| 算子 | 所在管线 | 作用 |
|---|---|---|
| `SPolicyObservation` | 观测管线末尾 | 追加 dref = clip(50 ms × dT/dt / err_scale, ±5)，dT/dt 是目标表的中心差分 (T[k+1] − T[k−1])/2；追加 prev = 上一步 6 路指令电压按 [u_min, u_max] 归一化到 [-1, 1]，第一步取偏置 u_init |
| `SPolicyCommand` | 动作管线，`rescale` 之后、`clamp` 之前 | 由 UOUT 和常量 s、c 换算回本步 6 路指令电压 clip(s·U + c, u_min, u_max) 并记下，供下一步使用 |

必须自定义的原因：

- **prev**：S 的观测里有上一步的指令电压，但 codeup 已有算子拿不到它。`history["actions"]` 存的是经过 PSM 逆映射、UOUT 裁剪和 7.2°/步 变化率限制之后的 UREC，从它反推不出指令电压；`append_info_value` 只能读 HFM 观测中的标量；ONNX 无状态。
- **dref**：中心差分需要下一步的目标。控制器管线的 context 只有 `target` 和 `info`，没有步数，`table_reference`、`append_sim_time` 拿不到当前步；HFM 观测中也没有时间。

注册方式：

- `build_system_config` 设 `system.operator_plugins = [system.py 自身的路径]`。
- `UnitSystem` 初始化时由 `fusion_control/operator/external_ops.py` 的 `register_operators_from_module` 加载本文件，按类名注册。
- 该函数会把文件中所有公开类和函数都注册为算子名，所以 `build_system_config` 等函数也会被注册，但不会被用到。
- 两个算子通过模块内的 `_S_COMMAND` 交换数据。观测管线 reset 时把它置为 u_init。

## 与示例不同之处及原因

1. **观测**：示例展平 125 路；本包展平 16 路。噪声与示例一样只定义、不接入。
   - 噪声仍用示例的 `noise_std_groups` 键，值改为 hfm 的 4 路标准差。
   - 新增 `obs_delay_steps`（示例没有延迟算子），同样默认不接入。
   - 示例的 `noise_std_default`、磁通乘 2π 算子 `fge_flux_scale_operators` 不用，已去掉。
2. **动作**：
   - 示例的控制器直接给 12 路 UOUT，`action_operators` 为空，`action_low`/`action_high` 是 12 路电压上下限，`enforce_action_space=True`。
   - 本包的 RayController 输出 7 路 [-1, 1]，所以 `action_dim=7`、`action_low`/`action_high = ±1`。
   - 发给 HFM 的是 12 路 UREC，`enforce_action_space` 改为 False，限幅由动作算子完成。
3. **目标与步数**：照搬 codeup feature/sgy 的 `projects/exl_50u/hfm_control/default_config/default.py`：
   - `config.initial_values`、`config.target_values` 从 `config.fge_config`（`assets/20440.yml`）的 `Ip`、`Rmin`、`Rmax`、`kappa` 键读出，即 500e3 A、0.332、1.278、1.927（与 hfm_control 的 `assets/20440.yml` 数值相同）。
   - `config.targets` 为 `mode: "constant"`，`config.max_steps = 100`，`config.dt = 0.001`，即从 400 ms 平衡态控制到 500 ms。
   - 与 hfm_control 不同处：`target_keys` 多了 `I_PF`（目标值为 12 维 0 占位，不使用）；另加 `target_trajectory` 键（每行都是上面的常值，长度 `max_steps + 5`），供 `SPolicyObservation` 算 dref（常值目标下 dref 为 0）。
4. **controller.py**：
   - 示例中 MPC 专用的 `mpc_type`、`mpc_model_path`、`obs_model_path`、`du_max`、`meas_index`、`mpc_y_index`、`fb_index`、`ip_target`、`mpc`、`observer`、`delay_comp` 已去掉。
   - 换成 RayController 的 `model_path` 和 `deterministic`。
   - 保留并沿用含义的键：`u_map`、`u_min`、`u_max`、`u_init`（S 起步偏置）、`u_inactive`。
   - 新增 `psm_slope`/`psm_offset`（v4.mat 中 6 行 PSM 系数的数值常量）、`target_trajectory`，以及 `policy`（S 观测归一化常数）。
5. **default.py**：
   - `controller_backend = "ray"`。
   - 模型路径键为 `model_path`（hfm_control 的键名）。
   - 去掉示例的 `mpc_type`、`ip_target`、`obs_model_path`，以及末尾的 `controller.bm_keep_index`。
6. **predictor.py**：与 codeup `hfm_control` 相同，不发 `bp`、`q0`，发 `Lp_scale`；去掉 MPC 专用的 `bm_keep_index`、`isoflux`。
   - 按示例发 `bp`、`q0` 时，同一闭环的四路误差为 4.03 / 1.84 / 6.54 / 6.50 %，与参考结果不一致。
7. **assets/20440.yml**：与示例 `20440_isoflux_mpcV1/assets/20440.yml` 逐字节相同（含 LX `ini_20440_400_v4.mat`），sha256 为 `625622aa4fae7cf24b5aeffc1566f9bbb8491cb03c61ea2b56d65df4bbcb954d`。

## FGE 运行（默认配置：400 ms 起步、常值目标、100 步、无噪声、0 延迟）

用上面的 `run_system.py --config` 在 FGE 上跑满 100 步（400–500 ms），无报错。四路实测对目标的图见 meng-wiki/FusionControl `results/s1-fge` 分支的 `media/s1-fge/mpcfmt_400_500ms_psm_in_rescale.png`。

把逆映射并进 rescale 前后（提交 bcb2e71 用 `psm_inverse` 算子），在同一场景下对比：

- 100×12 路 UREC 最大差为 2.96e-4 V，UREC 最大幅值约 600 V。
- ONNX 输出最大差 5.1e-7；prev 输入最大差 4.4e-7。
- 四路平均相对误差 0.689 / 1.685 / 2.839 / 1.409 %（Ip / Rmin / Rmax / kappa），两版差别小于 2e-6 个百分点。
- 实测相对差最大为 2.7e-8。
- 这些差异来自 float32 的 `rescale` 在 UOUT 量级上的舍入。

## 旧结果（yml 的 LX 为 150 ms 起步、目标为 150→400 ms 轨迹、500 步时，提交 f455e05 及之前）

以下数字是旧配置下得到的，与当前默认配置不可比，仅作记录。

用上面的 `run_system.py --config` 跑。表中为平均相对误差 |meas − T| / T：爬升段为第 0–249 步（150–400 ms），平顶段为第 250–499 步。

**默认配置（无噪声、0 延迟）**

| | Ip | Rmin | Rmax | kappa |
|---|---|---|---|---|
| 全程 | 1.90 % | 1.68 % | 4.36 % | 5.55 % |
| 爬升段 | 2.96 % | 1.88 % | 5.09 % | 7.71 % |
| 平顶段 | 0.83 % | 1.48 % | 3.63 % | 3.39 % |
| 末 50 步 | 1.10 % | 1.02 % | 2.43 % | 5.05 % |

- 第 500 步：Ip 494575 A，Rmin 0.32789，Rmax 1.30940，kappa 2.01939。
- 线圈电流最大为限值的 0.594 倍。
- ONNX 与 float64 npz 网络在相同输入上的最大差为 2.5e-7（6 路动作，范围 [-1, 1]）。

**对照：打开开关后的结果**（同一包，按上一节接入 `disturbance_operators`，调用前设 `np.random.seed(0)`）

| 全程 / 爬升 / 平顶 / 末 50 步 | Ip | Rmin | Rmax | kappa |
|---|---|---|---|---|
| 无噪声、3 步延迟 | 2.21 / 3.44 / 0.98 / 1.24 % | 1.86 / 1.99 / 1.73 / 1.11 % | 4.45 / 5.30 / 3.59 / 2.34 % | 5.64 / 7.83 / 3.45 / 5.07 % |
| hfm 噪声、3 步延迟 | 2.41 / 3.90 / 0.92 / 1.31 % | 2.30 / 2.47 / 2.12 / 1.00 % | 4.59 / 5.59 / 3.59 / 2.47 % | 5.49 / 7.89 / 3.09 / 4.99 % |

hfm 噪声、3 步延迟这一组与原参考结果 `results/v20440_S_s1_it1080_urec`（2.41 / 2.30 / 4.59 / 5.49 %）一致：

- 500×12 路 UREC 的最大差为 0.50 mV。
- 差异来自 ONNX 的 float32 推理，以及 `rescale` 和当时 `psm_inverse` 算子的舍入方式与原实现不同。

0 延迟与 3 步延迟（都无噪声）相比，全程误差的变化为：

- 四路都下降：Ip 0.31、Rmin 0.18、Rmax 0.09、kappa 0.09 个百分点。
- 差别主要在爬升段：Ip 3.44 → 2.96 %。
- 平顶段：Ip、Rmin 略降，Rmax、kappa 变化在 ±0.06 个百分点以内。
- 末 50 步：Ip 1.24 → 1.10 %，其余三路变化在 0.1 个百分点以内。
