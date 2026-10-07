"""
controller.py
DINA 控制器接口 — 可插拔设计。

支持的控制器:
  - ZeroController:    零电压 (自由演化/VDE研究)
  - SimplePController: 简单比例控制 (仅Ip反馈)
  - KMCController:     Kavin's Magnetic Controller (完整ITER PF反馈控制)
"""

import ctypes
import json
import numpy as np
import os
import sys
from pathlib import Path


def _suppress_c_stdout():
    """重定向 C 层 stdout (fd=1) 到 /dev/null，抑制 printf 输出"""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.close(devnull_fd)
    return saved_fd


def _restore_c_stdout(saved_fd):
    """恢复 C 层 stdout"""
    os.dup2(saved_fd, 1)
    os.close(saved_fd)


class BaseController:
    """控制器基类"""

    def __init__(self, num_pf_coils):
        self.num_pf_coils = num_pf_coils

    def init(self, **kwargs):
        """初始化控制器 (可选, 默认无操作)"""
        pass

    def get_voltages(self, current_state, target_state):
        """
        根据当前和目标等离子体状态计算 PF 线圈电压。

        参数:
            current_state: dict, 当前 DINA 输出的等离子体状态
            target_state:  dict, 目标等离子体状态

        返回:
            np.ndarray (float64, size=num_pf_coils): PF 线圈电压 [V]
        """
        raise NotImplementedError


class ZeroController(BaseController):
    """零控制器: 所有 PF 线圈电压为零"""

    def get_voltages(self, current_state, target_state):
        return np.zeros(self.num_pf_coils, dtype=np.float64)


class SimplePController(BaseController):
    """简单比例控制器: 基于等离子体电流误差"""

    def __init__(self, num_pf_coils, kp_ip=1e-3):
        super().__init__(num_pf_coils)
        self.kp_ip = kp_ip

    def get_voltages(self, current_state, target_state):
        current_ip = current_state.get("ip_A", 0.0)
        target_ip = target_state.get("ip_A", 0.0)
        error = target_ip - current_ip
        voltage = self.kp_ip * error
        return np.full(self.num_pf_coils, voltage, dtype=np.float64)


class VoltDatController(BaseController):
    """
    预编程电压前馈控制器: 从 volt.dat 读取电压波形并按时间插值。

    volt.dat 格式 (ITER / EXL-50U 通用):
      - 第 1 行: 头部 (跳过)
      - 后续行: time[ms]  V1  V2  ...  Vk
        k = 实际驱动电路数 (ITER 11, EXL-50U 11)
        列数自动检测: len(line.split()) - 1 = k

    DINA 内部电路索引 i ∈ [1..npf] 与外部电压源索引 j ∈ [1..k] 的映射:
      约定与 [dina_standalone_init.f] coil2circ 一致 — 前 min(k, npf) 个
      电路从 volt.dat 列 1..k 取电压, 其余电路 (ITER 12 = VS3 / EXL-50U
      12 = VS active 与 13 = passive) 不接电源 → vchopper = 0.

    单位约定:
      - ITER (nt = ±1, 1 安匝模型): vchopper = V/turn
      - EXL-50U (nt = ±N_total, 物理 SI 模型): vchopper = 端子物理电压 V
      Fortran 内部 vchopper(i) = vchopper_xx(i) / pf_turns(i), 在 standalone
      下 pf_turns 经 vic_turn() 强制 = 1.0, 所以传入数值即原样使用.
    """

    def __init__(self, num_pf_coils=12, volt_file="volt.dat"):
        super().__init__(num_pf_coils)
        self.volt_file = volt_file
        self._times = None
        self._voltages = None
        self._n_ext_circ = None

    def init(self, **kwargs):
        """读取 volt.dat 并存储电压波形, 自动检测电压列数."""
        if not os.path.exists(self.volt_file):
            raise FileNotFoundError(f"VoltDat 控制器需要 {self.volt_file}")

        times = []
        volts = []
        n_ext = None
        with open(self.volt_file) as f:
            for line in f:
                stripped = line.lstrip()
                if not stripped or stripped[0] in ("!", "#"):
                    continue   # 跳过所有注释行 (! 或 #)
                vals = stripped.split()
                if len(vals) < 2:
                    continue
                if n_ext is None:
                    n_ext = len(vals) - 1  # 自动检测列数
                times.append(float(vals[0]))
                row = [float(v) for v in vals[1:1 + n_ext]]
                while len(row) < n_ext:
                    row.append(0.0)
                volts.append(row)

        self._times = np.array(times)
        self._voltages = np.array(volts)
        self._n_ext_circ = n_ext
        print(f"[VoltDat] 加载 {self.volt_file}: {len(times)} 个时间点, "
              f"t=[{self._times[0]:.1f}, {self._times[-1]:.1f}] ms, "
              f"n_ext_circ={n_ext}, n_pf={self.num_pf_coils}")

    def get_voltages(self, current_state, target_state):
        if self._times is None:
            self.init()

        t_ms = current_state.get("time_ms", 0.0)
        n_circ = self._voltages.shape[1]

        if t_ms <= self._times[0]:
            circ_v = self._voltages[0]
        elif t_ms >= self._times[-1]:
            circ_v = self._voltages[-1]
        else:
            circ_v = np.array([
                np.interp(t_ms, self._times, self._voltages[:, j])
                for j in range(n_circ)
            ])

        # 前 min(n_circ, num_pf_coils) 个 DINA 电路从 volt.dat 列 1..n_circ 拿电压
        # 其余电路 (undriven) 保持 0
        vchopper = np.zeros(self.num_pf_coils, dtype=np.float64)
        n_drive = min(n_circ, self.num_pf_coils)
        vchopper[:n_drive] = circ_v[:n_drive]

        return vchopper


class CoilCurrentTargets:
    """线圈电流驱动目标加载器 (current-drive 模式)。

    从实测电流 CSV (默认 results/exp_currents.csv) 读取 CS / PF1..PF10 的实测
    电流并按 DINA 时间插值, 供 run loop 作为 ``DinaCore.step`` 的电流目标输入。

    与 ``VoltDatController`` 不同, 这里返回的是 **电流 [A]**, 不是电压; 由
    Fortran ``gen()`` 内部反解出对应 vchopper (见 src/scenario/gen.f /
    a_dina_standalone.f 的 ``/c_curr_drive/`` 实现)。

    设计约定:
      - 受控线圈 = CS (电路 1) + PF1..PF10 (电路 2..11), 共 11 路;
      - VS (电路 12) / 被动板 (电路 13) **不** 电流驱动 (mask=0, 保持电压驱动);
      - 断开窗口内的线圈 (开路) 也 **不** 电流驱动 (mask=0), 由电路方程自然衰减,
        避免反解矩阵因大电阻病态。断开窗口由外部 (run 脚本) 传入。

    CSV 列约定 (gen_full_inputs.py::write_exp_currents_csv 产出):
      t_dina_ms, CS_EXP, PS1_EXP, ..., PS10_EXP  (电流单位 A)
    """

    EXP_COLS = ["CS_EXP"] + [f"PS{i}_EXP" for i in range(1, 11)]

    def __init__(self, csv_path, num_pf_coils=13, n_driven=11):
        self.csv_path = str(csv_path)
        self.num_pf_coils = int(num_pf_coils)
        self.n_driven = int(n_driven)   # 前 n_driven 路 (CS+PF1-10) 可电流驱动
        self._times = None
        self._currents = None           # shape (nt, n_driven) [A]

    def init(self):
        import csv as _csv
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"电流驱动目标 CSV 未找到: {self.csv_path} "
                f"(先跑 gen_full_inputs.py 生成 exp_currents.csv)")
        times, rows = [], []
        with open(self.csv_path, newline="") as f:
            reader = _csv.DictReader(f)
            missing = [c for c in (["t_dina_ms"] + self.EXP_COLS)
                       if c not in reader.fieldnames]
            if missing:
                raise ValueError(
                    f"{self.csv_path} 缺列 {missing} (需 t_dina_ms + "
                    f"CS_EXP + PS1..PS10_EXP)")
            for r in reader:
                times.append(float(r["t_dina_ms"]))
                rows.append([float(r[c]) for c in self.EXP_COLS])
        self._times = np.asarray(times, dtype=np.float64)
        self._currents = np.asarray(rows, dtype=np.float64)
        print(f"[CoilCurrent] 加载 {os.path.basename(self.csv_path)}: "
              f"{len(times)} 点, t=[{self._times[0]:.1f},{self._times[-1]:.1f}] ms, "
              f"{self._currents.shape[1]} 路受控目标电流")

    def targets_at(self, t_ms):
        """返回 t_ms 时刻的目标电流数组 [A], 长度 = num_pf_coils。

        前 n_driven 路 (CS+PF1-10) = 插值实测电流; VS/被动 = 0 (不使用)。
        """
        if self._times is None:
            self.init()
        out = np.zeros(self.num_pf_coils, dtype=np.float64)
        for j in range(self._currents.shape[1]):
            out[j] = float(np.interp(t_ms, self._times, self._currents[:, j]))
        return out


class VSPIDController(BaseController):
    """PID feedback for the EXL-50U active VS circuit.

    The controller wraps an existing feed-forward controller, usually
    VoltDatController. It leaves all circuits untouched except the VS circuit
    (circuit 12 by default, Python index 11).

    Units:
      - zmag, z_ref: m
      - time: ms from DINA state
      - kp: V / m
      - ki: V / (m*s)
      - kd: V / (m/s), because d(error)/dt has units m/s
    """

    TRUE_STRINGS = {"1", "true", "yes", "on", "y"}

    def __init__(
        self,
        base_controller,
        num_pf_coils=None,
        vs_index=11,
        z_ref_m=0.0,
        start_ms=600.0,
        end_ms=1.0e10,
        kp=500.0,
        ki=0.0,
        kd=6.0,
        sign=1.0,
        v_min=-150.0,
        v_max=150.0,
        integral_limit=0.05,
        deadband_m=0.001,
        derivative_tau_s=0.006,
        slew_v_per_ms=8.0,
        feedforward=False,
        transition_bump_start_ms=0.0,
        transition_bump_end_ms=0.0,
        transition_bump_v=0.0,
    ):
        if num_pf_coils is None:
            num_pf_coils = base_controller.num_pf_coils
        super().__init__(num_pf_coils)
        self.base_controller = base_controller
        self.vs_index = int(vs_index)
        self.z_ref_m = float(z_ref_m)
        self.start_ms = float(start_ms)
        self.end_ms = float(end_ms)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.sign = 1.0 if float(sign) >= 0.0 else -1.0
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.integral_limit = abs(float(integral_limit))
        self.deadband_m = abs(float(deadband_m))
        self.derivative_tau_s = max(0.0, float(derivative_tau_s))
        self.slew_v_per_ms = max(0.0, float(slew_v_per_ms))
        self.feedforward = bool(feedforward)
        self.transition_bump_start_ms = float(transition_bump_start_ms)
        self.transition_bump_end_ms = float(transition_bump_end_ms)
        self.transition_bump_v = float(transition_bump_v)

        if not 0 <= self.vs_index < self.num_pf_coils:
            raise ValueError(
                f"VS PID circuit index {self.vs_index} is outside "
                f"0..{self.num_pf_coils - 1}"
            )
        if self.end_ms <= self.start_ms:
            raise ValueError("VS PID end_ms must be greater than start_ms")
        if self.v_max < self.v_min:
            raise ValueError("VS PID v_max must be >= v_min")

        self.reset()

    @classmethod
    def from_config(cls, base_controller, vp):
        """Build a VS PID controller from a VsPidConfig (run_config.py)."""
        v_max = float(vp.vmax)
        v_min = -v_max if vp.vmin is None else float(vp.vmin)
        return cls(
            base_controller=base_controller,
            vs_index=int(vp.circuit) - 1,
            z_ref_m=float(vp.z_ref_m),
            start_ms=float(vp.start_ms),
            end_ms=float(vp.end_ms),
            kp=float(vp.kp),
            ki=float(vp.ki),
            kd=float(vp.kd),
            sign=float(vp.sign),
            v_min=v_min,
            v_max=v_max,
            integral_limit=float(vp.integral_limit),
            deadband_m=float(vp.deadband_m),
            derivative_tau_s=float(vp.deriv_tau_s),
            slew_v_per_ms=float(vp.slew_v_per_ms),
            feedforward=bool(vp.feedforward),
            transition_bump_start_ms=float(vp.bump_start_ms),
            transition_bump_end_ms=float(vp.bump_end_ms),
            transition_bump_v=float(vp.bump_v),
        )

    def reset(self):
        self._last_t_ms = None
        self._last_error = None
        self._integral = 0.0
        self._d_error_filt = 0.0
        self._last_cmd = 0.0
        self._last_diag = {
            "vs_pid_active": 0.0,
            "vs_pid_z_ref_m": self.z_ref_m,
            "vs_pid_z_m": np.nan,
            "vs_pid_error_m": np.nan,
            "vs_pid_ff_V": 0.0,
            "vs_pid_bump_V": 0.0,
            "vs_pid_feedback_V": 0.0,
            "vs_pid_p_V": 0.0,
            "vs_pid_i_V": 0.0,
            "vs_pid_d_V": 0.0,
            "vs_pid_cmd_raw_V": 0.0,
            "vs_pid_cmd_V": 0.0,
        }

    def init(self, **kwargs):
        self.base_controller.init(**kwargs)
        print("[VS-PID] " + self.describe())

    def describe(self):
        mode = "feedforward+feedback" if self.feedforward else "feedback-only"
        return (
            f"circuit={self.vs_index + 1}, mode={mode}, "
            f"window=[{self.start_ms:.1f},{self.end_ms:.1f}) ms, "
            f"z_ref={self.z_ref_m:+.4f} m, sign={self.sign:+.0f}, "
            f"kp={self.kp:.4g}, ki={self.ki:.4g}, kd={self.kd:.4g}, "
            f"limit=[{self.v_min:.1f},{self.v_max:.1f}] V, "
            f"slew={self.slew_v_per_ms:.3g} V/ms"
        )

    def _target_z(self, target_state):
        if target_state:
            if "z_ref_m" in target_state:
                return float(target_state["z_ref_m"])
            if "zmag_m" in target_state:
                return float(target_state["zmag_m"])
        return self.z_ref_m

    def _transition_bump(self, t_ms):
        if self.transition_bump_end_ms <= self.transition_bump_start_ms:
            return 0.0
        if self.transition_bump_start_ms <= t_ms < self.transition_bump_end_ms:
            return self.transition_bump_v
        return 0.0

    def _store_diag(self, **items):
        self._last_diag.update(items)

    def get_last_diagnostics(self):
        return dict(self._last_diag)

    def export_state(self):
        """Serialize integrator / derivative / slew state for checkpoint resume."""
        return {
            "last_t_ms": None if self._last_t_ms is None else float(self._last_t_ms),
            "last_error": None if self._last_error is None else float(self._last_error),
            "integral": float(self._integral),
            "d_error_filt": float(self._d_error_filt),
            "last_cmd": float(self._last_cmd),
        }

    def load_state(self, state):
        """Restore integrator / derivative / slew state from export_state()."""
        if not state:
            self.reset()
            return
        last_t = state.get("last_t_ms")
        last_err = state.get("last_error")
        self._last_t_ms = None if last_t is None else float(last_t)
        self._last_error = None if last_err is None else float(last_err)
        self._integral = float(state.get("integral", 0.0))
        self._d_error_filt = float(state.get("d_error_filt", 0.0))
        self._last_cmd = float(state.get("last_cmd", 0.0))

    def get_voltages(self, current_state, target_state):
        vchopper = np.array(
            self.base_controller.get_voltages(current_state or {}, target_state),
            dtype=np.float64,
            copy=True,
        )
        if len(vchopper) < self.num_pf_coils:
            padded = np.zeros(self.num_pf_coils, dtype=np.float64)
            padded[:len(vchopper)] = vchopper
            vchopper = padded

        base_vs = float(vchopper[self.vs_index])
        if current_state is None:
            if not self.feedforward:
                vchopper[self.vs_index] = 0.0
            self.reset()
            return vchopper

        t_ms = float(current_state.get("time_ms", 0.0))
        z_ref = self._target_z(target_state)
        active = self.start_ms <= t_ms < self.end_ms
        bump = self._transition_bump(t_ms)

        if not active:
            if t_ms < self.start_ms:
                self.reset()
            cmd = (base_vs if self.feedforward else 0.0) + bump
            cmd = float(np.clip(cmd, self.v_min, self.v_max))
            vchopper[self.vs_index] = cmd
            self._store_diag(
                vs_pid_active=0.0,
                vs_pid_z_ref_m=z_ref,
                vs_pid_z_m=float(current_state.get("zmag_m", np.nan)),
                vs_pid_ff_V=base_vs,
                vs_pid_bump_V=bump,
                vs_pid_cmd_raw_V=cmd,
                vs_pid_cmd_V=cmd,
            )
            return vchopper

        z_m = float(current_state.get("zmag_m", z_ref))
        if not np.isfinite(z_m) or not np.isfinite(z_ref):
            cmd = (base_vs if self.feedforward else 0.0) + bump
            cmd = float(np.clip(cmd, self.v_min, self.v_max))
            vchopper[self.vs_index] = cmd
            self._store_diag(
                vs_pid_active=0.0,
                vs_pid_z_ref_m=z_ref,
                vs_pid_z_m=z_m,
                vs_pid_ff_V=base_vs,
                vs_pid_bump_V=bump,
                vs_pid_cmd_raw_V=cmd,
                vs_pid_cmd_V=cmd,
            )
            return vchopper

        if self._last_t_ms is None or t_ms <= self._last_t_ms:
            dt_s = 1.0e-3
        else:
            dt_s = max((t_ms - self._last_t_ms) * 1.0e-3, 1.0e-6)

        raw_error = z_ref - z_m
        error = 0.0 if abs(raw_error) < self.deadband_m else raw_error

        if self._last_error is None:
            d_error = 0.0
        else:
            d_error = (error - self._last_error) / dt_s

        if self.derivative_tau_s > 0.0:
            alpha = dt_s / (self.derivative_tau_s + dt_s)
            self._d_error_filt += alpha * (d_error - self._d_error_filt)
        else:
            self._d_error_filt = d_error

        self._integral += error * dt_s
        if self.integral_limit > 0.0:
            self._integral = float(np.clip(
                self._integral, -self.integral_limit, self.integral_limit))

        p_term = self.kp * error
        i_term = self.ki * self._integral
        d_term = self.kd * self._d_error_filt
        feedback = self.sign * (p_term + i_term + d_term)
        ff = base_vs if self.feedforward else 0.0
        raw_cmd = ff + bump + feedback

        cmd = float(np.clip(raw_cmd, self.v_min, self.v_max))
        if self.slew_v_per_ms > 0.0 and self._last_t_ms is not None:
            max_delta = self.slew_v_per_ms * dt_s * 1000.0
            cmd = float(np.clip(
                cmd, self._last_cmd - max_delta, self._last_cmd + max_delta))
            cmd = float(np.clip(cmd, self.v_min, self.v_max))

        vchopper[self.vs_index] = cmd
        self._last_t_ms = t_ms
        self._last_error = error
        self._last_cmd = cmd
        self._store_diag(
            vs_pid_active=1.0,
            vs_pid_z_ref_m=z_ref,
            vs_pid_z_m=z_m,
            vs_pid_error_m=raw_error,
            vs_pid_ff_V=base_vs,
            vs_pid_bump_V=bump,
            vs_pid_feedback_V=feedback,
            vs_pid_p_V=self.sign * p_term,
            vs_pid_i_V=self.sign * i_term,
            vs_pid_d_V=self.sign * d_term,
            vs_pid_cmd_raw_V=raw_cmd,
            vs_pid_cmd_V=cmd,
        )
        return vchopper


def save_vs_pid_state(controller, path):
    """Write VSPIDController.export_state() to JSON next to equil.txt."""
    if not hasattr(controller, "export_state"):
        raise TypeError(f"{type(controller).__name__} has no export_state()")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(controller.export_state(), indent=2) + "\n")
    return dest


def load_vs_pid_state(controller, path):
    """Restore VSPIDController state from JSON written by save_vs_pid_state()."""
    if not hasattr(controller, "load_state"):
        raise TypeError(f"{type(controller).__name__} has no load_state()")
    src = Path(path)
    controller.load_state(json.loads(src.read_text()))
    return controller


class KMCController(BaseController):
    """
    Kavin's Magnetic Controller (KMC)
    ITER 完整 PF 线圈反馈控制器。

    基于 Simulink 生成的 C 代码 (t15_2.c)，通过 Fortran 封装调用。

    工作原理:
      1. 从 DINA 输出提取控制器输入量 (z_cur, elong, Ip, gaps, PF电流)
      2. 调用 kav_contr() → t15_2 Simulink 控制器
      3. 输出 12 个电路的电压命令
      4. 映射回 15 个 DINA 线圈电压

    需要:
      - libdina.so 中包含 kmc_init, kmc_step_standalone, kmc_set_vchopper 符号
      - 工作目录中有 control_init_1.dat, scr_data.dat, volt.dat 文件

    DINA 12-circuit 模型 (npf=12, tokamak_config.dat 自洽):
      Circuit 1:  CS3U         → KMC Circuit 1
      Circuit 2:  CS2U         → KMC Circuit 2
      Circuit 3:  CS1U+CS1L    → KMC Circuit 3  (merged)
      Circuit 4:  CS2L         → KMC Circuit 4
      Circuit 5:  CS3L         → KMC Circuit 5
      Circuit 6:  PF1          → KMC Circuit 6
      Circuit 7:  PF2          → KMC Circuit 7
      Circuit 8:  PF3          → KMC Circuit 8
      Circuit 9:  PF4          → KMC Circuit 9
      Circuit 10: PF5          → KMC Circuit 10
      Circuit 11: PF6          → KMC Circuit 11
      Circuit 12: VS3U+VS3L    → KMC Circuit 12 (merged, opposite turns)

    单位约定 (standalone with pf_turns=1):
      - pf_currents_A = ±A·turn (not A/turn)
      - vchopper output = V·turn (Fortran get_contr_signals divides by pf_turns=1)
    """

    # 12 DINA circuits → 12 KMC circuits (1:1 mapping)
    NCIRC = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    DIRCIRC = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    VMULT = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
             1.0, 1.0, 1.0, 1.0]

    PF_TURN = [554., 554., 554., 554., 554., 248.6,
               115.2, 185.9, 169.9, 216.8, 459.4, 4.0]

    NPFA = 12   # DINA 电路数 (= npf)
    NACT = 12   # KMC 电路数
    NPF_KMC = 15  # KMC Simulink 接口固定的 PF 槽位数

    TPL_DIR = -1.0

    V_MAX_DEFAULT = 100.0  # V/turn (DINA vchopper units after get_contr_signals)

    def __init__(self, num_pf_coils=12, lib=None, v_max=None):
        """
        参数:
            num_pf_coils: PF 线圈数 (默认 15 = DINA ITER 配置)
            lib: ctypes.CDLL 对象 (libdina.so)，如果不传则尝试自动加载
            v_max: float, 最大线圈电压限幅 (per-turn), None 表示使用默认值
        """
        super().__init__(num_pf_coils)
        self.lib = lib
        self._initialized = False
        self.v_max = v_max if v_max is not None else self.V_MAX_DEFAULT
        self._call_count = 0

    def _ensure_lib(self):
        """确保 ctypes 库已加载"""
        if self.lib is not None:
            return
        lib_path = os.path.join(os.path.dirname(__file__), "libdina.so")
        if not os.path.exists(lib_path):
            raise FileNotFoundError(
                f"KMC 控制器需要 libdina.so (含 KMC 符号)，未找到: {lib_path}")
        self.lib = ctypes.CDLL(lib_path)

    def _setup_kmc_interface(self):
        """设置 ctypes 函数签名"""
        INT = ctypes.c_int
        DBLP = ctypes.POINTER(ctypes.c_double)

        # kmc_init()
        self.lib.kmc_init.argtypes = []
        self.lib.kmc_init.restype = None

        # kmc_step_standalone(input1, input2, output2, n1, n2, n_out)
        self.lib.kmc_step_standalone.argtypes = [
            DBLP, DBLP, DBLP, INT, INT, INT
        ]
        self.lib.kmc_step_standalone.restype = None

        # kmc_set_vchopper(vchopper_arr, npf_in)
        self.lib.kmc_set_vchopper.argtypes = [DBLP, INT]
        self.lib.kmc_set_vchopper.restype = None

    def init(self, **kwargs):
        """初始化 KMC 控制器。
        
        需要工作目录中有 control_init_1.dat, scr_data.dat, volt.dat。
        """
        self._ensure_lib()
        self._setup_kmc_interface()

        for fname in ["control_init_1.dat", "scr_data.dat", "volt.dat"]:
            if not os.path.exists(fname):
                print(f"[WARN] KMC 控制器配置文件缺失: {fname}")

        print("[KMC] 初始化 Simulink 控制器...")
        sys.stdout.flush()
        saved = _suppress_c_stdout()
        self.lib.kmc_init()
        _restore_c_stdout(saved)
        self._initialized = True
        print("[KMC] 控制器初始化完成。")

    def get_voltages(self, current_state, target_state):
        """
        使用 KMC 控制器计算 PF 线圈电压。

        参数:
            current_state: dict, DINA 输出的当前等离子体状态
                必需: ip_A, z_cur_m, zmag_m, elong, klim, xleft_m, xright_m,
                       rsep_m, time_ms, zsep, pf_currents_A, gaps_m, ntay, ncam
            target_state: dict (未使用 — KMC 自带参考波形)

        返回:
            np.ndarray (float64, size=num_pf_coils): PF 线圈电压 vchopper_xx
                单位: V/turn (不含 PF_TURN 乘法, 因为 Fortran pf_turns=1 时
                get_contr_signals 中 /pf_turns 为恒等变换, PF_TURN 会被抵消)
        """
        if not self._initialized:
            self.init()

        # ---- 组装 input_1 (15 个全局量, KMC 固定格式) ----
        input_1 = np.zeros(15, dtype=np.float64)

        z_cur = current_state.get("z_cur_m", 0.0)
        zmag = current_state.get("zmag_m", 0.0)
        elong = current_state.get("elong", 1.0)
        ip_A = current_state.get("ip_A", 0.0)
        klim = current_state.get("klim", 0)
        xleft = current_state.get("xleft_m", 0.0)
        xright = current_state.get("xright_m", 0.0)
        rsep = current_state.get("rsep_m", 0.0)
        time_ms = current_state.get("time_ms", 0.0)
        zsep = current_state.get("zsep", 0.0)

        input_1[0] = z_cur
        input_1[1] = zmag
        input_1[2] = elong
        input_1[3] = self.TPL_DIR * ip_A
        input_1[4] = float(klim)
        input_1[5] = xleft
        input_1[6] = xright
        input_1[7] = rsep
        input_1[8] = time_ms
        input_1[9] = zsep
        input_1[10] = float(self.NPF_KMC)
        input_1[11] = 6.0
        input_1[12] = 1.0
        input_1[13] = float(current_state.get("ncam", 102))
        input_1[14] = 0.0

        # ---- 组装 input_2 (gaps + PF 电路电流 + tcam) ----
        # KMC Simulink expects: 6 gaps + 15 PF + 102 tcam = 123
        gaps = current_state.get("gaps_m", np.zeros(6))
        pf_currents_A = current_state.get("pf_currents_A", np.zeros(self.NPFA))
        n_gaps = min(len(gaps), 6)

        # 12 DINA circuits → 15 KMC PF slots (1:1 for first 12, rest zero)
        pf_circuit = np.zeros(self.NPF_KMC, dtype=np.float64)
        for i in range(min(self.NPFA, len(pf_currents_A))):
            circ_idx = self.NCIRC[i] - 1
            if circ_idx < 0:
                continue
            pf_circuit[circ_idx] += (
                self.TPL_DIR * self.DIRCIRC[i] *
                pf_currents_A[i]
            )

        input_2_size = n_gaps + self.NPF_KMC + 102  # 6 + 15 + 102 = 123
        input_2 = np.zeros(max(input_2_size, 200), dtype=np.float64)

        kk = 0
        for i in range(n_gaps):
            input_2[kk] = gaps[i]
            kk += 1
        for i in range(self.NPF_KMC):
            input_2[kk] = pf_circuit[i]
            kk += 1

        # ---- 调用 KMC 控制器 (抑制 Simulink C 代码的 ~170 行 printf) ----
        output_2 = np.zeros(38, dtype=np.float64)

        sys.stdout.flush()
        saved = _suppress_c_stdout()
        self.lib.kmc_step_standalone(
            input_1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            input_2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            output_2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(15),
            ctypes.c_int(len(input_2)),
            ctypes.c_int(38),
        )
        _restore_c_stdout(saved)

        # ---- 映射输出电压 (12 KMC circuits → 12 DINA circuits) ----
        vchopper = np.zeros(self.num_pf_coils, dtype=np.float64)
        for i in range(min(self.NPFA, self.num_pf_coils)):
            circ_idx = self.NCIRC[i] - 1
            if circ_idx < 0:
                continue
            vchopper[i] = (self.TPL_DIR * self.VMULT[i] *
                           output_2[circ_idx])

        self._call_count += 1

        # ---- NaN 检测 ----
        if np.any(np.isnan(vchopper)) or np.any(np.isinf(vchopper)):
            print(f"  [KMC WARN] 控制器输出包含 NaN/Inf (call#{self._call_count}), 置零")
            vchopper[:] = 0.0

        # ---- 电压限幅 (防止场景不匹配导致过大电压) ----
        if self.v_max > 0:
            clipped = np.clip(vchopper, -self.v_max, self.v_max)
            if not np.array_equal(clipped, vchopper):
                n_clip = np.sum(clipped != vchopper)
                max_raw = np.max(np.abs(vchopper))
                if self._call_count <= 3 or self._call_count % 50 == 0:
                    print(f"  [KMC] 电压限幅: {n_clip} 个线圈被裁剪, "
                          f"max|V|={max_raw:.2f} → ±{self.v_max:.1f}")
                vchopper = clipped

        # 保存最近一次输出供调试
        self._last_output2 = output_2.copy()
        self._last_vchopper = vchopper.copy()

        return vchopper

    def set_vchopper_in_dina(self, vchopper):
        """将计算的电压直接写入 DINA 的 common block /cont1/。

        参数:
            vchopper: np.ndarray, 线圈电压数组
        """
        if self.lib is None:
            return
        n = min(len(vchopper), self.num_pf_coils)
        arr = np.ascontiguousarray(vchopper[:n], dtype=np.float64)
        self.lib.kmc_set_vchopper(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(n),
        )
