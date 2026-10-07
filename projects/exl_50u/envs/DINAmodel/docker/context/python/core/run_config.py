#!/usr/bin/env python3
"""
run_config.py
=============

EXL-50U 算例统一配置加载器 (取代 EXL50U_* 环境变量).

所有可调参数集中在一个 YAML 场景配置文件里 (默认
``python/exl-50U/config/{shot_id}.yaml``), 由 ``gen_full_inputs.py`` /
``run_exl50u_full.py`` / ``controller.py`` 共同读取.

用法
----
命令行::

    python gen_full_inputs.py --config config/13910.yaml
    python run_exl50u_full.py --config config/13910.yaml \
        --override coil_drive.mode=current --override vertical_control.force_kzref=true

代码::

    from run_config import load_config
    cfg = load_config("config/13910.yaml",
                      overrides=["eccd.j_eccd_user_table=[[0,0.025]]"])
    print(cfg.ecrh.power_mw, cfg.coil_drive.mode)

设计
----
- 嵌套 dataclass 定义全部参数, dataclass 默认值 = run.sh 已验证的推荐配置,
  即使 YAML 缺某键也能回落到可用值.
- ``load_config`` 读 YAML -> 合并到 dataclass -> 应用 ``--override`` -> 校验
  + 计算派生默认 (ecrh.power_break_mw=power/10, vs_pid.v_min=-vmax, …).
- 未知键 (拼写错误) 会直接报错, 避免静默忽略.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

# 与 gen_full_inputs.py 的 DT_DINA_MS 一致 (tay_dw 缺省回落值).
_DT_DINA_MS = 1.0
# 历史默认时间网格末端 [t_dina ms]; 短炮仍生成这么长 (超出 duration 后置 0),
# 长炮 (duration_ms > 该值) 则把网格拉到 duration_ms.
DEFAULT_DURATION_MS = 1500.0


def default_run_subdir(shot_id: int, variant: str = "full") -> str:
    """按炮号生成运行子目录名, 如 ``run_13910_full`` / ``run_13910_phaseI``."""
    return f"run_{shot_id}_{variant}"


# =====================================================================
#                          配置区块 (dataclass)
# =====================================================================

@dataclass
class EfitConfig:
    """EFIT 重建时间轴 (csv 的 time 列不可用, 非零点按出现顺序对齐).

    规则网格 = t_start, t_start+dt, ... 直到 t_end (含) 或共 n_grid 个点,
    再去掉 skip_ms. ``n_grid`` 若给出则优先于 ``t_end_ms``.
    """
    t_start_ms: float = 600.0
    t_end_ms: Optional[float] = 1400.0
    dt_ms: float = 10.0
    skip_ms: list[float] = field(default_factory=lambda: [700.0])
    n_grid: Optional[int] = None

    def times_ms(self, n_points: int | None = None) -> list[float]:
        start = int(round(self.t_start_ms))
        dt = int(round(self.dt_ms))
        if dt <= 0:
            raise ValueError(
                f"experiment.efit.dt_ms 必须 > 0, 得到 {self.dt_ms}")
        skip = {int(round(float(t))) for t in (self.skip_ms or [])}

        if n_points is not None:
            n = int(n_points)
            if n < 1:
                raise ValueError(
                    f"experiment.efit n_points 必须 >= 1, 得到 {n_points}")
            times: list[float] = []
            t = start
            t_lim = start + dt * (n + len(skip) + 1000)
            while len(times) < n and t <= t_lim:
                if t not in skip:
                    times.append(float(t))
                t += dt
            if len(times) != n:
                raise ValueError(
                    f"experiment.efit 无法从 t_start={start} dt={dt} "
                    f"skip={sorted(skip)} 填满 {n} 点")
            return times

        if self.n_grid is not None:
            n = int(self.n_grid)
            if n < 1:
                raise ValueError(
                    f"experiment.efit.n_grid 必须 >= 1, 得到 {self.n_grid}")
            end = start + (n - 1) * dt
        elif self.t_end_ms is not None:
            end = int(round(float(self.t_end_ms)))
            if end < start:
                raise ValueError(
                    f"experiment.efit.t_end_ms ({end}) < t_start_ms ({start})")
        else:
            raise ValueError("experiment.efit 需提供 t_end_ms 或 n_grid")
        return [float(t) for t in range(start, end + 1, dt) if t not in skip]


@dataclass
class ExperimentConfig:
    # 实验炮号 -> machines/exl-50U/{shot_id}.csv (13844 优先 data_13844.csv).
    shot_id: int = 14795
    # 有效实验信号时长 [t_dina ms]; null = 1500. 短炮在之后将 CS/PF/TF/IP 等置 0;
    # 长炮 (如 14079=1700) 把输入时间网格从 1500 拉长到该值.
    duration_ms: Optional[float] = None
    # EFIT_RMIN/RMAX/KAPPA 非零点对齐到 t_dina 的规则 (按炮号在 YAML 里改).
    efit: EfitConfig = field(default_factory=EfitConfig)


@dataclass
class MachineConfig:
    # 限制器 / Green 函数来源: 'dinaxh168' (默认) 或 'diname12'.
    limiter_source: str = "dinaxh168"
    # 装置大半径 [m], 用于 Bt0 = μ0 N_TF ⟨TF⟩ / (2π R0) 以及 dina_data.rs0.
    # 默认 0.8 = EXL-50U 设计 R0. 不要用 csv R_REF (那是等离子体控制目标,
    # 14386 平顶 ~1.29 m, 会把 Bt0 估低、rs0 放到网格中心).
    # null = 恢复旧行为 (R_REF 在 t_exp [-0.4, 0.5] s 的中位数).
    r0_m: Optional[float] = 0.8


@dataclass
class CoilDriveConfig:
    # 线圈驱动模式: 'volt' (全电压驱动) 或 'current' (CS+PF1-10 电流驱动).
    mode: str = "current"
    # 电源电压来源: 'inverted' (反演电压, 推荐) 或 'csv_uout' (V_SCALE×UOUT 电源模型).
    volt_source: str = "inverted"
    # 反演电压 csv 路径; None -> gen 用 data/inverted_voltage_{shot_id}.csv.
    inverted_volt_csv: Optional[str] = None
    # 11 路电源效率系数 (CS, PF1..PF10); volt_source=inverted 时强制 [1.0]×11.
    v_scale_list: list[float] = field(default_factory=lambda: [
        0.5087, 0.4865, 0.4773, 0.8, 0.8,
        0.4145, 0.4063, 0.5850, 0.6206, 0.6878, 0.6878])
    # 0D ramp Ip 增量 [kA] (替换 ITER 硬编码 +100 kA).
    tpl_ramp_ka: float = 135.0


@dataclass
class PhaseConfig:
    # Phase B→C (0D 击穿 → 1D equil) 切换时刻 [t_dina ms].
    # 写入 dina_data.dat phase_times 的 t_end; 典型 550 ms (= csv 击穿 +50 ms).
    bc_end_ms: float = 550.0
    # Phase B 0D 持续时长 [ms] (= phase_times.tt_br). 击穿启动 = bc_end_ms - tt_br_ms.
    tt_br_ms: float = 50.0
    # Phase C→D (equil → equil2) 切换时刻 [t_dina ms].
    tt_kavin_ms: float = 570.0
    # ramp-down (下降段) 起始时刻 tt_dw [t_dina ms], 经 dina.step(tt_dw=) 注入.
    #   0 = 当前行为: 下降段门控(betap/emoe 等)从 Phase D 起即生效 (与既有
    #       EXL-50U 全程运行一致; 注: 实测把 tt_dw 置极大"彻底关闭"反而破坏平顶
    #       数值稳定, 故默认 0).
    #   >0 = 把下降段门控推迟到该 t_dina[ms] 才触发 (tt>=ramp_down_ms 后:
    #        vic_dens 密度下降 / betap 下降 / H→L 切换; tay 自适应缩步需另解除
    #        a_dina_standalone 的 tay=tay_c 包夹). 详见 docs/physics/RAMP_DOWN_GUIDE.md.
    #   注: 密度下降模型还受 fixed_ne 旁路; Ip 下降本身由 coil_drive=current 的
    #       实验线圈电流驱动, 与本项无关.
    ramp_down_ms: float = 0.0


@dataclass
class VsPidConfig:
    circuit: int = 12               # VS 电路号 (1-based)
    vmax: float = 150.0             # 电压绝对上限 [V]
    vmin: Optional[float] = None    # 电压下限 [V]; None -> -vmax
    z_ref_m: float = 0.0
    start_ms: float = 600.0
    end_ms: float = 1.0e10
    kp: float = 500.0
    ki: float = 0.0
    kd: float = 6.0
    sign: float = 1.0
    integral_limit: float = 0.05
    deadband_m: float = 0.001
    deriv_tau_s: float = 0.006
    slew_v_per_ms: float = 8.0
    feedforward: bool = False
    bump_start_ms: float = 0.0
    bump_end_ms: float = 0.0
    bump_v: float = 0.0


@dataclass
class VerticalControlConfig:
    # VS 控制方式: 'pid' (推荐) 或 'feedforward'/'volt' (纯 volt.dat).
    vs_control: str = "pid"
    # Phase D 强制 kzref=1/krref=0 垂直钉扎 (诊断用), 默认关.
    force_kzref: bool = False
    kzref_zref_m: float = 0.0
    # VS PID Z 参考来源: 'constant' (用 vs_pid.z_ref_m) 或 'exp' (读 Z_EXP).
    vs_pid_z_ref_source: str = "constant"
    vs_pid: VsPidConfig = field(default_factory=VsPidConfig)


@dataclass
class EcrhChannelConfig:
    """单路 ECRH 加热通道 (EXL-50U: ECRH0/ECRH3/ECRH4)."""
    id: str = "ECRH0"
    power_mw: float = 0.16                   # 全功率 [MW]
    power_break_mw: Optional[float] = None   # 击穿/低功率期; None -> power_mw/10
    t_on_ms: float = 0.0                     # 开启 [t_dina ms]; t_on>=t_off => 关闭
    t_off_ms: float = 750.0                  # 关闭 [t_dina ms]
    ramp_t1_ms: float = 550.0                # break->full 线性 ramp 起点
    ramp_t2_ms: float = 570.0                # ramp 终点
    ro_ech: float = 0.425                    # 共振层中心 rho (0=轴, 1=边界)
    del_ech: float = 0.14                    # 高斯沉积半宽 (rho)

    def power_break_mw_resolved(self) -> float:
        if self.power_break_mw is None:
            return self.power_mw / 10.0
        return self.power_break_mw

    @property
    def enabled(self) -> bool:
        return self.power_mw > 0.0 and self.t_on_ms < self.t_off_ms


@dataclass
class EcrhConfig:
    # 旧版单通道字段 (channels 缺省时自动合成 1 路, 便于兼容旧 YAML).
    power_mw: float = 0.250                  # 全功率 [MW]
    power_break_mw: Optional[float] = None   # 击穿期功率; None -> power_mw/10
    t_off_ms: float = 710.0                  # EC 关闭时刻 [t_dina ms]
    ramp_t1_ms: float = 575.0                # 25->250 kW ramp 起点
    ramp_t2_ms: float = 625.0                # ramp 终点
    ro_ech: float = 0.425                    # 单通道 fallback 沉积中心
    del_ech: float = 0.14                    # 单通道 fallback 沉积宽度
    # 多通道列表; 非空时优先于上方单通道字段.
    channels: list[Any] = field(default_factory=list)


@dataclass
class EccdConfig:
    # 非感应 ECCD 电流密度表 [[t_dina_ms, aj_eccd_user], ...], 结点间线性插值.
    # 全为 0 -> 禁用 (kae=0, ITER 默认). 标定: aj_eccd_user×4600 ≈ 注入电流[kA].
    j_eccd_user_table: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0], [575.0, 0.0], [800.0, 0.0]])


@dataclass
class TransportConfig:
    tau_scaling_mode: int = 1       # 0=ITER-89P L-mode, 1=球形环定标
    test_phase_d: int = 1           # [当前无效] 消费端已回退, 设 0/1 都不影响
    ne_scale: float = 1.0
    gamma_z1_be: float = 0.095
    k_bohm: int = 0
    tay_simul_ms: float = 0.0
    tay_dw_ms: Optional[float] = None   # None -> DT_DINA_MS (1.0)
    # 0=正常; 1=每步输运后将 Te/Ti 保形缩放到 te_target_table 体平均目标
    # (径向形状由 DINA 输运演化).
    fixed_te: int = 0
    # [[t_dina_ms, Te_avg_eV], ...]; fixed_te=1 时写入 dina_data.dat.
    te_target_table: list[list[float]] = field(default_factory=list)
    # [[t_dina_ms, ne_avg_1e19], ...]; fixed_ne=1 时写入 dina_data.dat.
    ne_target_table: list[list[float]] = field(default_factory=list)
    # 0=正常; 1=ne 拉成平坦剖面后缩放到 ne_target_table 体平均,
    # pt0=0、全阶段 Zeff=zeff_fixed.
    fixed_ne: int = 0
    # fixed_ne=1 时使用的固定有效电荷数 (EXL-50U 实验约 2.5).
    zeff_fixed: float = 2.5
    # fixed_ne=1 杂质电荷数 (氢硼: 硼=5). 用于: (a) 由 zeff_fixed 反算杂质含量
    #   coef=(zeff-1)/(Z(Z-zeff)) 写入 gamma_z1.dat (native 准中性/辐射用硼);
    #   (b) 算主离子稀释因子 f_dil=(Z-zeff)/(Z-1), 使主离子密度=f_dil*ne_goal、
    #   电子密度=ne_goal 自洽 (离子压强不再高估). imp_z<=1 时 f_dil=1 (不稀释).
    imp_z: int = 5
    # 0=legacy DINA HH/Hirshman sigk; 1=MAST-U Spitzer×0.5; 2=Spitzer+Sauter neo.
    fixed_resistivity: int = 0
    # 等离子体电阻率额外缩放: η_∥ *= (a * n_e^b + c); n_e 单位 10^19 m^-3.
    # 默认 a=0, b=0, c=1 => 无缩放.
    resistivity_ne_scale_a: float = 0.0
    resistivity_ne_scale_b: float = 0.0
    resistivity_ne_scale_c: float = 1.0
    # Kadomtsev 锯齿混合触发阈值: 径向最小 q <= q_threshold 时调用 zyb (ITER 默认 0.97).
    q_threshold: float = 0.97


@dataclass
class PlasmaInitConfig:
    init_p_pa: float = 3.0e-4
    init_te_kev: float = 0.015
    init_ti_kev: float = 0.001
    init_gam: float = 0.10
    init_g_gain: float = 30.0
    r_ves_m: float = 0.95
    a_ves_m: float = 0.72
    e_ves: float = 2.32
    psi_n: float = 0.99
    # 0D 击穿 CX/S_iz 主离子原子质量数 (H=1, D=2, T=3); break_new.f AMd.
    main_ion_amu: float = 1.0


@dataclass
class OutputConfig:
    # 运行/结果子目录 (python/runs/exl-50U/<run_subdir>/).
    # None 或省略时自动设为 run_{shot_id}_full.
    run_subdir: Optional[str] = None


@dataclass
class RunConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    machine: MachineConfig = field(default_factory=MachineConfig)
    coil_drive: CoilDriveConfig = field(default_factory=CoilDriveConfig)
    phase: PhaseConfig = field(default_factory=PhaseConfig)
    vertical_control: VerticalControlConfig = field(
        default_factory=VerticalControlConfig)
    ecrh: EcrhConfig = field(default_factory=EcrhConfig)
    eccd: EccdConfig = field(default_factory=EccdConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    plasma_init: PlasmaInitConfig = field(default_factory=PlasmaInitConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # ----- 派生 / 便捷访问 -----
    @property
    def ecrh_channels(self) -> list[EcrhChannelConfig]:
        return self.ecrh.channels

    @property
    def ecrh_power_break_mw(self) -> float:
        if self.ecrh.power_break_mw is None:
            return self.ecrh.power_mw / 10.0
        return self.ecrh.power_break_mw

    @property
    def vs_pid_v_min(self) -> float:
        vp = self.vertical_control.vs_pid
        return -vp.vmax if vp.vmin is None else vp.vmin

    @property
    def tay_dw_ms(self) -> float:
        if self.transport.tay_dw_ms is None:
            return _DT_DINA_MS
        return self.transport.tay_dw_ms


def experiment_duration_ms(cfg: RunConfig) -> float:
    """YAML experiment.duration_ms; null 回落 1500."""
    if cfg.experiment.duration_ms is not None:
        return float(cfg.experiment.duration_ms)
    return DEFAULT_DURATION_MS


def experiment_grid_end_ms(cfg: RunConfig) -> float:
    """输入时间网格末端 [t_dina ms].

    短炮仍生成 DEFAULT_DURATION_MS (超出 duration 后置 0);
    长炮把网格拉到 duration_ms.
    """
    return max(DEFAULT_DURATION_MS, experiment_duration_ms(cfg))


# =====================================================================
#                       YAML -> dataclass 合并
# =====================================================================

def _apply_dict(obj: Any, data: dict, path: str) -> None:
    """把 dict 合并进 dataclass 实例 obj (递归处理嵌套 dataclass, 校验未知键)."""
    if not isinstance(data, dict):
        raise ValueError(f"配置节 '{path or 'root'}' 应为映射, 得到 {type(data).__name__}")
    valid = {f.name: f for f in fields(obj)}
    for key, val in data.items():
        if key not in valid:
            raise ValueError(
                f"未知配置键 '{(path + '.' if path else '') + key}'; "
                f"该节合法键: {sorted(valid)}")
        cur = getattr(obj, key)
        sub_path = (path + "." if path else "") + key
        if is_dataclass(cur) and not isinstance(cur, type):
            _apply_dict(cur, val if val is not None else {}, sub_path)
        elif isinstance(cur, list) and val is not None:
            if not isinstance(val, list):
                raise ValueError(
                    f"配置键 '{sub_path}' 应为列表, 得到 {type(val).__name__}")
            setattr(obj, key, val)
        else:
            setattr(obj, key, val)


def _normalize_ecrh_channels(cfg: RunConfig) -> None:
    """把 ecrh.channels 的 dict 项转为 EcrhChannelConfig; 缺省则合成单通道."""
    ecrh = cfg.ecrh
    valid_keys = {f.name for f in fields(EcrhChannelConfig)}
    if ecrh.channels:
        normalized: list[EcrhChannelConfig] = []
        for item in ecrh.channels:
            if isinstance(item, EcrhChannelConfig):
                normalized.append(item)
            elif isinstance(item, dict):
                unknown = set(item) - valid_keys
                if unknown:
                    raise ValueError(
                        f"ecrh.channels 未知键 {sorted(unknown)}; "
                        f"合法键: {sorted(valid_keys)}")
                normalized.append(EcrhChannelConfig(**item))
            else:
                raise ValueError(
                    f"ecrh.channels 每项应为映射, 得到 {type(item).__name__}")
        ecrh.channels = normalized
    else:
        ecrh.channels = [EcrhChannelConfig(
            id="ECRH_total",
            power_mw=ecrh.power_mw,
            power_break_mw=ecrh.power_break_mw,
            t_on_ms=0.0,
            t_off_ms=ecrh.t_off_ms,
            ramp_t1_ms=ecrh.ramp_t1_ms,
            ramp_t2_ms=ecrh.ramp_t2_ms,
            ro_ech=ecrh.ro_ech,
            del_ech=ecrh.del_ech,
        )]


def _parse_scalar(text: str) -> Any:
    """用 YAML 标量解析把 --override 的值转成合适类型 (int/float/bool/str/list)."""
    return yaml.safe_load(text)


def _apply_override(cfg: RunConfig, spec: str) -> None:
    """应用单条 'a.b.c=value' 覆盖."""
    if "=" not in spec:
        raise ValueError(f"--override 需形如 key.path=value, 得到 {spec!r}")
    dotted, raw = spec.split("=", 1)
    keys = dotted.strip().split(".")
    obj: Any = cfg
    for k in keys[:-1]:
        if not (is_dataclass(obj) and hasattr(obj, k)):
            raise ValueError(f"--override 路径无效: {dotted!r} (在 '{k}' 处)")
        obj = getattr(obj, k)
    last = keys[-1]
    if not (is_dataclass(obj) and last in {f.name for f in fields(obj)}):
        raise ValueError(f"--override 路径无效: {dotted!r} (末段 '{last}')")
    setattr(obj, last, _parse_scalar(raw))


# =====================================================================
#                              校验
# =====================================================================

_LIMITER_ALIASES = {
    "", "dinaxh", "dinaxh168", "new", "168", "default",
    "diname", "diname12", "old", "old12", "12",
}


def _validate(cfg: RunConfig) -> None:
    cd = cfg.coil_drive
    if cd.mode not in ("volt", "current"):
        raise ValueError(f"coil_drive.mode 必须为 'volt' 或 'current', 得到 {cd.mode!r}")
    if cd.volt_source not in ("csv_uout", "inverted"):
        raise ValueError(
            f"coil_drive.volt_source 必须为 'csv_uout' 或 'inverted', 得到 {cd.volt_source!r}")
    if len(cd.v_scale_list) != 11:
        raise ValueError(
            f"coil_drive.v_scale_list 必须 11 路 (CS+PF1..PF10), 得到 {len(cd.v_scale_list)}")

    vc = cfg.vertical_control
    if vc.vs_control not in ("pid", "feedforward", "volt", "volt_dat",
                             "openloop", "open_loop", "vs_pid", "vspid"):
        raise ValueError(
            f"vertical_control.vs_control 必须为 'pid' 或 'feedforward', 得到 {vc.vs_control!r}")
    if vc.vs_pid_z_ref_source not in ("constant", "const", "fixed", "none",
                                      "exp", "z_exp", "experiment", "experimental"):
        raise ValueError(
            f"vertical_control.vs_pid_z_ref_source 必须为 'constant' 或 'exp', "
            f"得到 {vc.vs_pid_z_ref_source!r}")

    if cfg.machine.limiter_source.strip().lower() not in _LIMITER_ALIASES:
        raise ValueError(
            f"machine.limiter_source 必须为 'dinaxh168' 或 'diname12', "
            f"得到 {cfg.machine.limiter_source!r}")
    if cfg.machine.r0_m is not None and not (0.3 <= float(cfg.machine.r0_m) <= 2.0):
        raise ValueError(
            f"machine.r0_m 必须在 [0.3, 2.0] m 或 null, 得到 {cfg.machine.r0_m}")

    ph = cfg.phase
    if ph.tt_br_ms <= 0:
        raise ValueError(f"phase.tt_br_ms 必须 > 0, 得到 {ph.tt_br_ms}")
    if ph.bc_end_ms <= ph.tt_br_ms:
        raise ValueError(
            f"phase.bc_end_ms ({ph.bc_end_ms}) 必须 > tt_br_ms ({ph.tt_br_ms})")
    if ph.tt_kavin_ms < ph.bc_end_ms:
        raise ValueError(
            f"phase.tt_kavin_ms ({ph.tt_kavin_ms}) 必须 >= bc_end_ms "
            f"({ph.bc_end_ms})")

    exp = cfg.experiment
    if exp.shot_id <= 0:
        raise ValueError(f"experiment.shot_id 必须为正整数, 得到 {exp.shot_id}")
    if exp.duration_ms is not None and exp.duration_ms <= 0:
        raise ValueError(
            f"experiment.duration_ms 必须 > 0 或 null, 得到 {exp.duration_ms}")
    # 触发 efit 网格校验 (dt/n_grid/t_end); 顺带规范化 skip_ms
    efit_times = exp.efit.times_ms()
    if not efit_times:
        raise ValueError("experiment.efit 时间网格为空 (检查 t_start/t_end/skip)")
    exp.efit.skip_ms = [float(t) for t in (exp.efit.skip_ms or [])]

    _normalize_ecrh_channels(cfg)
    for ch in cfg.ecrh.channels:
        if ch.ramp_t2_ms < ch.ramp_t1_ms:
            raise ValueError(
                f"ecrh.channels[{ch.id!r}].ramp_t2_ms ({ch.ramp_t2_ms}) "
                f"必须 >= ramp_t1_ms ({ch.ramp_t1_ms})")
        if ch.del_ech <= 0.0:
            raise ValueError(
                f"ecrh.channels[{ch.id!r}].del_ech 必须 > 0, 得到 {ch.del_ech}")
        if not (0.0 < ch.ro_ech < 1.0):
            raise ValueError(
                f"ecrh.channels[{ch.id!r}].ro_ech 必须在 (0, 1), "
                f"得到 {ch.ro_ech}")
        if ch.enabled and ch.t_off_ms <= 0.0:
            raise ValueError(
                f"ecrh.channels[{ch.id!r}] 启用时 t_off_ms 必须 > 0, "
                f"得到 {ch.t_off_ms}")
    if not cfg.ecrh.channels:
        raise ValueError("ecrh.channels 不能为空")
    if cfg.ecrh.ramp_t2_ms < cfg.ecrh.ramp_t1_ms:
        raise ValueError(
            f"ecrh.ramp_t2_ms ({cfg.ecrh.ramp_t2_ms}) 必须 >= ramp_t1_ms "
            f"({cfg.ecrh.ramp_t1_ms})")

    if cfg.transport.tau_scaling_mode not in (0, 1):
        raise ValueError(
            f"transport.tau_scaling_mode 必须为 0 或 1, 得到 {cfg.transport.tau_scaling_mode}")
    if cfg.transport.test_phase_d not in (0, 1):
        raise ValueError(
            f"transport.test_phase_d 必须为 0 或 1, 得到 {cfg.transport.test_phase_d}")
    if cfg.transport.fixed_te not in (0, 1):
        raise ValueError(
            f"transport.fixed_te 必须为 0 或 1, 得到 {cfg.transport.fixed_te}")
    if cfg.transport.fixed_te == 1:
        table = cfg.transport.te_target_table
        if len(table) < 2:
            raise ValueError(
                f"transport.te_target_table 在 fixed_te=1 时至少 2 个点, "
                f"得到 {table!r}")
        norm = sorted((float(t), float(v)) for t, v in table)
        for (t0, _), (t1, _) in zip(norm, norm[1:]):
            if t1 <= t0:
                raise ValueError(
                    f"transport.te_target_table 时间必须严格递增: {table!r}")
        cfg.transport.te_target_table = [[t, v] for t, v in norm]

    if cfg.transport.fixed_ne not in (0, 1):
        raise ValueError(
            f"transport.fixed_ne 必须为 0 或 1, 得到 {cfg.transport.fixed_ne}")
    if cfg.transport.fixed_ne == 1:
        table = cfg.transport.ne_target_table
        if len(table) < 2:
            raise ValueError(
                f"transport.ne_target_table 在 fixed_ne=1 时至少 2 个点, "
                f"得到 {table!r}")
        norm = sorted((float(t), float(v)) for t, v in table)
        for (t0, _), (t1, _) in zip(norm, norm[1:]):
            if t1 <= t0:
                raise ValueError(
                    f"transport.ne_target_table 时间必须严格递增: {table!r}")
        cfg.transport.ne_target_table = [[t, v] for t, v in norm]
        if cfg.transport.zeff_fixed <= 0:
            raise ValueError(
                f"transport.zeff_fixed 必须 > 0, 得到 {cfg.transport.zeff_fixed}")

    if cfg.plasma_init.main_ion_amu <= 0:
        raise ValueError(
            f"plasma_init.main_ion_amu 必须 > 0, 得到 {cfg.plasma_init.main_ion_amu}")

    if cfg.transport.fixed_resistivity not in (0, 1, 2):
        raise ValueError(
            f"transport.fixed_resistivity 必须为 0、1 或 2, "
            f"得到 {cfg.transport.fixed_resistivity}")

    if not (0.0 < cfg.transport.q_threshold <= 2.0):
        raise ValueError(
            f"transport.q_threshold 必须在 (0, 2], "
            f"得到 {cfg.transport.q_threshold}")

    # ECCD 表: 规范化 + 严格递增校验
    table = cfg.eccd.j_eccd_user_table
    if not table:
        raise ValueError("eccd.j_eccd_user_table 不能为空")
    norm = sorted((float(t), float(v)) for t, v in table)
    for (t0, _), (t1, _) in zip(norm, norm[1:]):
        if t1 <= t0:
            raise ValueError(f"eccd.j_eccd_user_table 时间必须严格递增: {table!r}")
    cfg.eccd.j_eccd_user_table = [[t, v] for t, v in norm]

    if not cfg.output.run_subdir:
        cfg.output.run_subdir = default_run_subdir(cfg.experiment.shot_id)


# =====================================================================
#                              加载入口
# =====================================================================

def load_config(path: Optional[str | Path] = None,
                overrides: Optional[list[str]] = None) -> RunConfig:
    """读取 YAML 配置文件, 应用 overrides, 校验后返回 RunConfig.

    path=None 时返回全默认 (= run.sh 推荐配置) 的 RunConfig.
    """
    cfg = RunConfig()
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"配置文件不存在: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _apply_dict(cfg, data, "")
    for spec in (overrides or []):
        _apply_override(cfg, spec)
    _validate(cfg)
    return cfg


# ----- argparse 集成 -----

def add_config_arguments(parser: argparse.ArgumentParser,
                         default_config: str | Path) -> None:
    """给 argparse 加 --config / --override 选项."""
    parser.add_argument(
        "--config", type=str, default=str(default_config),
        help="YAML 场景配置文件路径")
    parser.add_argument(
        "--override", action="append", default=[], metavar="KEY.PATH=VALUE",
        help="覆盖单个配置项 (可重复), 如 --override coil_drive.mode=current")


def load_config_from_args(args: argparse.Namespace) -> RunConfig:
    """从已解析的 argparse Namespace 构建 RunConfig."""
    return load_config(getattr(args, "config", None),
                       getattr(args, "override", None))


def load_config_from_argv(default_config: str | Path) -> RunConfig:
    """模块级使用: 扫描 sys.argv 的 --config/--override 并返回 RunConfig.

    用 parse_known_args, 不干扰调用脚本自身的其它参数解析.
    """
    parser = argparse.ArgumentParser(add_help=False)
    add_config_arguments(parser, default_config)
    args, _ = parser.parse_known_args()
    return load_config_from_args(args)
