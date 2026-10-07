"""
dina_core.py
DINA 完整物理共享库的 Python ctypes 接口。

输出格式来源: imas/circ/a_dina_cir.f 中 put_dina_signals + shape_out
"""

import ctypes
import ctypes.util
import numpy as np
import os
import sys


def _redirect_fortran_stdout():
    """将 Fortran stdout (fd=1) 重定向到 /dev/null，避免与 Python 输出混合"""
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(1)
    os.dup2(devnull_fd, 1)
    os.close(devnull_fd)
    return saved_fd


def _restore_stdout(saved_fd):
    """恢复 stdout"""
    os.dup2(saved_fd, 1)
    os.close(saved_fd)


class DinaCore:
    """DINA Fortran 核心的 Python 封装"""

    # c_output1 索引映射 (来自 put_dina_signals)
    # Fortran 1-based → Python 0-based
    OUT1_Z_CUR = 0  # z_cur [m] 电流中心 Z
    OUT1_ZVEL = 1  # zvel [m/s] Z 方向速度 (注: 非 zmag!)
    OUT1_ELONG = 2  # elongation 延伸比
    OUT1_TPL = 3  # tpl [A] 等离子体电流
    OUT1_KLIM = 4  # klim 限制器/偏滤器标志
    OUT1_XLEFT = 5  # xleft [m] 最内侧等离子体边界 R
    OUT1_XRIGHT = 6  # xright [m] 最外侧等离子体边界 R
    OUT1_RSEP = 7  # rsep [m] 分离面 R
    OUT1_TT = 8  # tt [ms] 时间
    OUT1_ZSEP = 9  # zsep 分离面 Z
    OUT1_NPF = 10  # npf PF 线圈数
    OUT1_N_GAPS = 11  # n_gaps 间隙数
    OUT1_NTAY = 12  # ntay 时间步数
    OUT1_NCAM = 13  # ncam 被动结构数
    OUT1_I_WR = 14  # i_wr 写标志

    # c_output3 索引映射 (来自 shape_out)
    OUT3_TPL_MAT = 0  # tpl_mat [kA] 等离子体电流
    OUT3_RMAG = 1  # rmag [m] 磁轴 R
    OUT3_ZMAG = 2  # zmag [m] 磁轴 Z
    OUT3_EU = 3  # eu [m] 小半径
    OUT3_ELONG = 4  # elong 延伸比
    OUT3_BZ_PL = 5  # bz_pl 等离子体垂直场
    OUT3_BR_PL = 6  # br_pl 等离子体径向场
    OUT3_UDD = 8  # udd SOL 参数
    OUT3_F_INDEX = 9  # f_index
    OUT3_BETJ = 10  # beta_p 极向比压
    OUT3_ULI = 11  # li 内部电感
    OUT3_Q_AXIS = 12  # q(2) 轴心安全因子
    OUT3_Q_EDGE = 13  # q(n) 边界安全因子
    OUT3_TE0 = 14  # te0 [keV] 中心电子温度
    # 历史命名陷阱: tene 不是密度而是能量约束时间 τ_E.
    # Fortran 端 dop_pet.f:633 `tene = wen2/(welt+wiot+1.e-8)`,
    # imas/circ/a_dina_cir.f:211 `shape_out(16) = tene*1.d-3` (s → ms),
    # 故此槽位单位是 [ms] 的 τ_E, 不是密度.
    OUT3_TAU_E = 15  # tene [ms] 能量约束时间 τ_E (= wen2/(welt+wiot))
    OUT3_TENE = 15  # 旧名兼容 (= OUT3_TAU_E), 不要再用作密度!
    OUT3_UACT = 16  # uact 驱动电压
    OUT3_TQ0 = 17  # tq0 [keV] 中心离子温度
    # pcch 才是真正的体平均电子密度.
    # Fortran 端: PCch = ∫ PNE(i) dV / VV (体积平均, 内部 ×10^19 m^-3 数值),
    # imas/circ/a_dina_cir.f:226 `shape_out(19) = pcch*1.d19` 还原到绝对 m^-3.
    # Python 端读出后再 /1e19 得 ×10^19 m^-3 数值, 见 get_state().
    OUT3_PCCH = 18  # pcch * 1e19 → 绝对 m^-3, 取出后除 1e19 转 ×10^19 m^-3
    OUT3_Q_ECH = 19  # q_ech ECH 沉积
    OUT3_QLOS_IMP = 20  # qlos_imp 杂质辐射损失
    OUT3_ZEFF = 21  # zeff 有效电荷
    OUT3_TT = 22  # tt [ms] 时间
    OUT3_RATIO_IMP = 23  # ratio_imp 杂质比
    OUT3_RSEP = 24  # rsep [cm] 分离面R
    OUT3_ZSEP = 25  # zsep [cm] 分离面Z
    OUT3_VS_PF = 26  # vs_pf PF伏秒
    OUT3_VS_PL = 27  # vs_pl 等离子体伏秒
    OUT3_VS_RES = 28  # vs_res 电阻伏秒
    OUT3_VS_TOT = 29  # vs_tot 总伏秒
    OUT3_FDD = 30  # fdd*1e-5
    OUT3_VS_EXT = 31  # vs_ext 外部伏秒
    OUT3_TEOH_MS = 32  # shape_out(33), standalone 未填充
    OUT3_TEPR_MS = 33  # shape_out(34), standalone 未填充
    OUT3_TE_AV = 34  # shape_out(35): 体平均 Te [eV]
    OUT3_NE0 = 35  # shape_out(36): 芯部 ne×1e19 [m^-3], /1e19 → ×10^19 m^-3
    OUT3_TI_AV = 36  # shape_out(37): 体平均 Ti [eV]
    OUT3_VLOOP = 37  # shape_out(38): 环电压 [V] (loopflux /loop3/)

    KINT = 300  # 与 a_dina_cir.f 中 parameter(kint=300) 一致

    def __init__(self, lib_path: str, suppress_output: bool = True):
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"DINA 共享库未找到: {lib_path}")

        self.lib = ctypes.CDLL(lib_path)
        self._setup_interface()
        self.suppress_output = suppress_output
        self._initialized = False
        self._step_count = 0

        # 运行时从 Fortran 输出获取
        self.npf = 0
        self.n_gaps = 0
        self.ncam = 0

        print(f"DINA 核心库已加载: {lib_path}")

    def _setup_interface(self):
        """设置 ctypes 函数签名"""
        DBLP = ctypes.POINTER(ctypes.c_double)

        # dina_init() bind(C)
        self.lib.dina_init.argtypes = []
        self.lib.dina_init.restype = None

        # dina_step(c_input1, c_input2, c_output1, c_output2, c_output3, n_in, n_out)
        self.lib.dina_step.argtypes = [DBLP, DBLP, DBLP, DBLP, DBLP,
                                       ctypes.c_int, ctypes.c_int]
        self.lib.dina_step.restype = None

        # stop_guard: guarded versions (longjmp-safe, no process termination)
        self.lib.guarded_dina_init.argtypes = []
        self.lib.guarded_dina_init.restype = ctypes.c_int
        self.lib.guarded_dina_step.argtypes = [DBLP, DBLP, DBLP, DBLP, DBLP,
                                               ctypes.c_int, ctypes.c_int]
        self.lib.guarded_dina_step.restype = ctypes.c_int
        self.lib.stop_guard_was_stopped.argtypes = []
        self.lib.stop_guard_was_stopped.restype = ctypes.c_int
        self.lib.stop_guard_message.argtypes = []
        self.lib.stop_guard_message.restype = ctypes.c_char_p
        self.lib.stop_guard_reset.argtypes = []
        self.lib.stop_guard_reset.restype = None
        try:
            self.lib.dina_get_0d_energy_terms.argtypes = [
                DBLP, ctypes.c_int
            ]
            self.lib.dina_get_0d_energy_terms.restype = None
            self._has_0d_energy_terms = True
        except AttributeError:
            self._has_0d_energy_terms = False

        try:
            self.lib.dina_get_enit_power_terms.argtypes = [
                DBLP, ctypes.c_int
            ]
            self.lib.dina_get_enit_power_terms.restype = None
            self._has_enit_power_terms = True
        except AttributeError:
            self._has_enit_power_terms = False

    def _read_enit_power_terms(self):
        """Read volume-integrated ENIT heating/radiation powers [MW]."""
        if not getattr(self, "_has_enit_power_terms", False):
            return {}
        arr = np.zeros(13, dtype=np.float64)
        DBLP = ctypes.POINTER(ctypes.c_double)
        self.lib.dina_get_enit_power_terms(
            arr.ctypes.data_as(DBLP), ctypes.c_int(len(arr))
        )
        keys = [
            "p_oh_mw",
            "p_brem_mw",
            "p_sync_mw",
            "p_aux_e_mw",
            "p_aux_i_mw",
            "p_nbi_e_mw",
            "p_nbi_i_mw",
            "p_alpha_e_mw",
            "p_alpha_i_mw",
            "p_imp_mw",
            "p_ei_e_mw",
            "p_ei_i_mw",
            "p_loss_mw",
        ]
        return {key: float(value) for key, value in zip(keys, arr)}

    def _read_0d_energy_terms(self):
        """Read direct 0D energy-balance diagnostics from Fortran commons."""
        if not getattr(self, "_has_0d_energy_terms", False):
            return {}
        arr = np.zeros(15, dtype=np.float64)
        DBLP = ctypes.POINTER(ctypes.c_double)
        self.lib.dina_get_0d_energy_terms(
            arr.ctypes.data_as(DBLP), ctypes.c_int(len(arr))
        )
        keys = [
            "p_ioniz",
            "p_cx",
            "p_rad",
            "p_ech",
            "q_ech_direct",
            "tau_e_s",
            "volume_m3_direct",
            "p_oh",
            "qlos_imp_direct",
            "qlos_e",
            "qloss_ion",
            "ne_1e19_direct",
            "te_keV_direct",
            "ni_1e19_direct",
            "ti_keV_direct",
        ]
        return {key: float(value) for key, value in zip(keys, arr)}

    def init(self):
        """调用 Fortran 独立初始化 (读取所有输入文件)"""
        if self._initialized:
            print("[WARN] dina_init 已调用过，跳过重复初始化")
            return
        print(
            "调用 dina_init (读取 dina_data.dat, for002_kav, equil.txt, .flat 文件)..."
        )
        sys.stdout.flush()
        if self.suppress_output:
            saved = _redirect_fortran_stdout()
        rc = self.lib.guarded_dina_init()
        if self.suppress_output:
            _restore_stdout(saved)
        if rc != 0:
            msg = self.lib.stop_guard_message()
            raise RuntimeError(
                f"dina_init 中触发 Fortran STOP: {msg.decode() if msg else '(无消息)'}"
            )
        self._initialized = True
        print("dina_init 完成")

    # ---- 线圈电流驱动 (current-drive) c_input1 槽位 (0-based, 与
    #      a_dina_standalone.f::dina2 的 Fortran 1-based element 对应) ----
    CD_FLAG_IDX = 2       # c_input1[2]  -> Fortran c_input1(3)
    FORCE_VCTRL_IDX = 3   # c_input1[3]  -> Fortran c_input1(4)
    VCTRL_ZREF_IDX = 4    # c_input1[4]  -> Fortran c_input1(5)  [m]
    CD_MASK_BASE = 20     # c_input1[20+i] -> Fortran c_input1(20+(i+1))
    CD_TARGET_BASE = 60   # c_input1[60+i] -> Fortran c_input1(60+(i+1))

    def step(self,
             tpl_target: float = 0.0,
             tt_dw: float = 0.0,
             pf_voltages: np.ndarray = None,
             curr_drive_mask: np.ndarray = None,
             curr_drive_targets_A: np.ndarray = None,
             force_vctrl: bool = False,
             vctrl_zref_m: float = 0.0):
        """
        执行一个 DINA 时间步。

        参数:
            tpl_target: 目标等离子体电流 [A] (仅 i_en>2 后生效)
            tt_dw: 时间参数 (仅 i_en>2 后生效)
            pf_voltages: PF 线圈电压数组 [V] (仅 i_en>2 后生效)
            curr_drive_mask: 线圈电流驱动掩码 (长度 npf, 1=电流驱动/反解电压,
                0=电压驱动). None 或全 0 时退化为纯电压驱动 (默认).
            curr_drive_targets_A: 受控线圈目标电流 [A] (长度 npf), 仅
                curr_drive_mask[i]=1 的线圈生效; gen() 内反解 vchopper 使
                输出 pf_currents_A[i] 命中该值.

        返回:
            dict: 等离子体状态参数
        """
        if not self._initialized:
            self.init()

        c_input1 = np.zeros(self.KINT, dtype=np.float64)
        c_input2 = np.zeros(self.KINT, dtype=np.float64)
        c_output1 = np.zeros(self.KINT, dtype=np.float64)
        c_output2 = np.zeros(self.KINT, dtype=np.float64)
        c_output3 = np.zeros(self.KINT, dtype=np.float64)

        c_input1[0] = tpl_target
        c_input1[1] = tt_dw
        if pf_voltages is not None:
            n = min(len(pf_voltages), self.KINT)
            c_input2[:n] = pf_voltages[:n]

        # ---- 电流驱动参数打包 ----
        if curr_drive_mask is not None:
            mask = np.asarray(curr_drive_mask, dtype=np.float64)
            enabled = 1 if np.any(mask != 0.0) else 0
            c_input1[self.CD_FLAG_IDX] = float(enabled)
            if enabled:
                tgt = (np.asarray(curr_drive_targets_A, dtype=np.float64)
                       if curr_drive_targets_A is not None
                       else np.zeros_like(mask))
                n_cd = min(len(mask), self.KINT - self.CD_TARGET_BASE)
                for i in range(n_cd):
                    c_input1[self.CD_MASK_BASE + i] = float(mask[i])
                    c_input1[self.CD_TARGET_BASE + i] = (
                        float(tgt[i]) if i < len(tgt) else 0.0)

        # ---- Phase D 强制垂直钉扎 (kzref=1/krref=0) ----
        if force_vctrl:
            c_input1[self.FORCE_VCTRL_IDX] = 1.0
            c_input1[self.VCTRL_ZREF_IDX] = float(vctrl_zref_m)

        DBLP = ctypes.POINTER(ctypes.c_double)
        sys.stdout.flush()
        if self.suppress_output:
            _saved = _redirect_fortran_stdout()
        rc = self.lib.guarded_dina_step(
            c_input1.ctypes.data_as(DBLP),
            c_input2.ctypes.data_as(DBLP),
            c_output1.ctypes.data_as(DBLP),
            c_output2.ctypes.data_as(DBLP),
            c_output3.ctypes.data_as(DBLP),
            self.KINT, self.KINT,
        )
        if self.suppress_output:
            _restore_stdout(_saved)
        if rc != 0:
            msg = self.lib.stop_guard_message()
            raise RuntimeError(
                f"Fortran STOP at step {self._step_count}: "
                f"{msg.decode() if msg else '(无消息)'}"
            )

        self._step_count += 1

        # 解析 c_output1 (来自 put_dina_signals)
        npf_raw = int(c_output1[self.OUT1_NPF])
        n_gaps_raw = int(c_output1[self.OUT1_N_GAPS])
        ncam_raw = int(c_output1[self.OUT1_NCAM])

        if npf_raw > 0:
            self.npf = npf_raw
        if n_gaps_raw > 0:
            self.n_gaps = n_gaps_raw
        if ncam_raw > 0:
            self.ncam = ncam_raw

        # 解析 c_output2: [gaps(1:n_gaps), pf(1:npf), tcam(1:ncam)]
        offset = 0
        gaps = c_output2[offset:offset +
                         self.n_gaps].copy() if self.n_gaps > 0 else np.array(
                             [])
        offset += self.n_gaps
        pf_currents = c_output2[offset:offset +
                                self.npf].copy() if self.npf > 0 else np.array(
                                    [])
        offset += self.npf
        tcam = c_output2[offset:offset +
                         self.ncam].copy() if self.ncam > 0 else np.array([])

        energy_terms = self._read_0d_energy_terms()
        q_ech_direct = energy_terms.get("q_ech_direct", 0.0)
        qlos_imp_direct = energy_terms.get("qlos_imp_direct", 0.0)

        state = {
            # 基本参数 (c_output1)
            "time_ms": c_output1[self.OUT1_TT],
            "ip_A": c_output1[self.OUT1_TPL],
            "z_cur_m": c_output1[self.OUT1_Z_CUR],
            "zvel_ms": c_output1[self.OUT1_ZVEL],  # Z 方向速度 [m/s]
            "elong": c_output1[self.OUT1_ELONG],
            "xleft_m": c_output1[self.OUT1_XLEFT],
            "xright_m": c_output1[self.OUT1_XRIGHT],
            "rsep_m": c_output1[self.OUT1_RSEP],
            "zsep": c_output1[self.OUT1_ZSEP],
            "klim": int(c_output1[self.OUT1_KLIM]),
            "ntay": int(c_output1[self.OUT1_NTAY]),
            "ncam": int(c_output1[self.OUT1_NCAM]),
            "i_wr": int(c_output1[self.OUT1_I_WR]),

            # 间隙、PF 电流、被动结构电流 (c_output2)
            "gaps_m": gaps,  # [m]
            "pf_currents_A": pf_currents,  # [A]
            "passive_currents_A": tcam,  # [A]

            # 形状和物理参数 (c_output3 = shape_out)
            "zmag_m": c_output3[self.OUT3_ZMAG],  # 磁轴 Z [m] (from shape_out)
            "rmag_m": c_output3[self.OUT3_RMAG],
            "eu_m": c_output3[self.OUT3_EU],
            "beta_p": c_output3[self.OUT3_BETJ],
            "li": c_output3[self.OUT3_ULI],
            "q_axis": c_output3[self.OUT3_Q_AXIS],
            "q_edge": c_output3[self.OUT3_Q_EDGE],
            "te0_eV": c_output3[self.OUT3_TE0],
            "te_av_eV": c_output3[self.OUT3_TE_AV],
            "ti0_eV": c_output3[self.OUT3_TQ0],
            "ti_av_eV": c_output3[self.OUT3_TI_AV],
            "ne_1e19": c_output3[self.OUT3_PCCH] / 1.0e19,
            "ne0_1e19": c_output3[self.OUT3_NE0] / 1.0e19,
            "tau_e_ms": c_output3[self.OUT3_TAU_E],
            "teoh_ms": c_output3[self.OUT3_TEOH_MS],
            "tau_tepr_ms": c_output3[self.OUT3_TEPR_MS],
            "tau_teit_l_ms": 0.0,
            "zeff": c_output3[self.OUT3_ZEFF],
            "bz_pl": c_output3[self.OUT3_BZ_PL],
            "br_pl": c_output3[self.OUT3_BR_PL],
            "udd": c_output3[self.OUT3_UDD],
            "vs_pf": c_output3[self.OUT3_VS_PF],
            "vs_pl": c_output3[self.OUT3_VS_PL],
            "vs_tot": c_output3[self.OUT3_VS_TOT],
            "vs_ext": c_output3[self.OUT3_VS_EXT],
            # 2026-05 te 尖峰诊断: 把 ECH 沉积 / 杂质辐射 / 杂质比例
            # / 燃烧反应率等 0D 能量平衡相关字段也 expose 出来,
            # 用于在 evolution_summary.csv 中跟踪 P_loss 突变来源.
            "q_ech": q_ech_direct if q_ech_direct != 0.0 else c_output3[self.OUT3_Q_ECH],
            "qlos_imp": qlos_imp_direct if qlos_imp_direct != 0.0 else c_output3[self.OUT3_QLOS_IMP],
            "ratio_imp": c_output3[self.OUT3_RATIO_IMP],
            "fdd": c_output3[self.OUT3_FDD],
            "uact": c_output3[self.OUT3_UACT],
            "vs_res": c_output3[self.OUT3_VS_RES],
            "vloop_V": c_output3[self.OUT3_VLOOP],

            # 原始输出 (供调试)
            "_output1": c_output1[:15].copy(),
            "_output3": c_output3[:38].copy(),
        }
        state.update(energy_terms)
        state.update(self._read_enit_power_terms())
        return state

    def get_step_count(self):
        return self._step_count

    # ================================================================
    #  后处理数据接口 (调用 dina_postproc.f90 中的 bind(C) 子程序)
    # ================================================================

    def _setup_postproc_interface(self):
        """延迟设置后处理 ctypes 接口 (仅在首次调用时)"""
        if hasattr(self, '_postproc_ready'):
            return

        INT = ctypes.c_int
        INTP = ctypes.POINTER(ctypes.c_int)
        DBL = ctypes.c_double
        DBLP = ctypes.POINTER(ctypes.c_double)

        # dina_get_grid_dims
        self.lib.dina_get_grid_dims.argtypes = [
            INTP, INTP, INTP, INTP, INTP, INTP, INTP, INTP
        ]
        self.lib.dina_get_grid_dims.restype = None

        # dina_get_psi2d
        self.lib.dina_get_psi2d.argtypes = [
            DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, INT, INT
        ]
        self.lib.dina_get_psi2d.restype = None

        # dina_get_boundary
        self.lib.dina_get_boundary.argtypes = [INTP, DBLP, DBLP, INT]
        self.lib.dina_get_boundary.restype = None

        # dina_get_wall
        self.lib.dina_get_wall.argtypes = [INTP, DBLP, DBLP, INT]
        self.lib.dina_get_wall.restype = None

        # dina_get_profiles
        self.lib.dina_get_profiles.argtypes = [
            INTP, DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, INT
        ]
        self.lib.dina_get_profiles.restype = None

        # dina_get_gs_profiles (2026-05: GS 物理剖面 ff/pp/pff + Bt0/rs0)
        try:
            self.lib.dina_get_gs_profiles.argtypes = [
                INTP, DBLP, DBLP, DBLP, DBLP, DBLP, INT
            ]
            self.lib.dina_get_gs_profiles.restype = None
            self._has_gs_profiles = True
        except AttributeError:
            self._has_gs_profiles = False

        # dina_get_flux_surfaces
        self.lib.dina_get_flux_surfaces.argtypes = [
            INTP, INTP, DBLP, DBLP, INT, INT
        ]
        self.lib.dina_get_flux_surfaces.restype = None

        # dina_get_vessel
        self.lib.dina_get_vessel.argtypes = [INTP, DBLP, DBLP, INT]
        self.lib.dina_get_vessel.restype = None

        # dina_get_separatrix
        self.lib.dina_get_separatrix.argtypes = [INTP, DBLP, DBLP, INT]
        self.lib.dina_get_separatrix.restype = None

        # dina_get_gaps
        self.lib.dina_get_gaps.argtypes = [INTP, DBLP, DBLP, DBLP, INT]
        self.lib.dina_get_gaps.restype = None

        # dina_write_eqdsk
        self.lib.dina_write_eqdsk.argtypes = [INT]
        self.lib.dina_write_eqdsk.restype = None

        # dina_write_plasma_line
        self.lib.dina_write_plasma_line.argtypes = [ctypes.c_char_p, INT]
        self.lib.dina_write_plasma_line.restype = None

        # dina_get_pf_currents
        self.lib.dina_get_pf_currents.argtypes = [INTP, DBLP, DBLP, INT]
        self.lib.dina_get_pf_currents.restype = None

        # dump_transport_state (诊断 -- transport common dump)
        try:
            self.lib.dump_transport_state.argtypes = [
                ctypes.c_char_p, ctypes.c_int, ctypes.c_int
            ]
            self.lib.dump_transport_state.restype = None
        except AttributeError:
            pass

        # ramp-down 原生 Phase D 存点/重启:
        #   write_equil_  : 无参, 从当前 common 写 equil.txt 到 cwd (DINA 原生).
        #   dina_set_ramp_resume : 置重启标志 (init 前调 =1 -> read_equil 保留 tt
        #                          + 首个 Phase D 步走 equil3 过渡).
        try:
            self.lib.write_equil_.argtypes = []
            self.lib.write_equil_.restype = None
        except AttributeError:
            pass
        try:
            self.lib.dina_set_ramp_resume.argtypes = [ctypes.c_int]
            self.lib.dina_set_ramp_resume.restype = None
        except AttributeError:
            pass
        try:
            self.lib.dina_set_gs_timing.argtypes = [ctypes.c_int]
            self.lib.dina_set_gs_timing.restype = None
            self.lib.dina_get_gs_timing.argtypes = [INTP, DBLP]
            self.lib.dina_get_gs_timing.restype = None
            self._has_gs_timing = True
        except AttributeError:
            self._has_gs_timing = False

        # Phase 0 Python rewrite gold-data getter.
        try:
            self.lib.dina_get_phase0_gold_counts.argtypes = [
                INTP, INTP, INTP, INTP, INTP,
                INTP, INTP, INTP, INTP, INTP,
            ]
            self.lib.dina_get_phase0_gold_counts.restype = None
            self.lib.dina_get_phase0_gold.argtypes = [
                DBLP, DBLP, DBLP, DBLP, DBLP, DBLP, DBLP,
                INT, INT, INT, INT, INT, INT, INT, INT, INT, INT,
            ]
            self.lib.dina_get_phase0_gold.restype = None
            self._has_phase0_gold = True
        except AttributeError:
            self._has_phase0_gold = False

        self._postproc_ready = True

    def get_grid_dims(self):
        """获取网格维度参数"""
        self._setup_postproc_interface()
        nr = ctypes.c_int(0)
        nz = ctypes.c_int(0)
        npo = ctypes.c_int(0)
        ntet = ctypes.c_int(0)
        ke = ctypes.c_int(0)
        jbound = ctypes.c_int(0)
        n = ctypes.c_int(0)
        mu_l = ctypes.c_int(0)
        self.lib.dina_get_grid_dims(ctypes.byref(nr), ctypes.byref(nz),
                                    ctypes.byref(npo), ctypes.byref(ntet),
                                    ctypes.byref(ke), ctypes.byref(jbound),
                                    ctypes.byref(n), ctypes.byref(mu_l))
        return {
            "nr": nr.value,
            "nz": nz.value,
            "npo": npo.value,
            "ntet": ntet.value,
            "ke": ke.value,
            "jbound": jbound.value,
            "n": n.value,
            "mu_l": mu_l.value,
        }

    def get_equilibrium_2d(self):
        """
        获取当前时间步的 2D 平衡数据。

        返回:
            dict: 包含 psi2d, r_grid, z_grid, pmag, pbound, r_mag, z_mag,
                  r_bnd, z_bnd, r_wall, z_wall, flux_surfaces 等
        """
        self._setup_postproc_interface()

        dims = self.get_grid_dims()
        nr = dims["nr"]
        nz = dims["nz"]
        npo = dims["npo"]
        ntet = dims["ntet"]

        # --- 2D psi 网格 ---
        psi_out = np.zeros(nr * nz, dtype=np.float64)
        x_out = np.zeros(nr, dtype=np.float64)
        y_out = np.zeros(nz, dtype=np.float64)
        pmag = ctypes.c_double(0.0)
        pbound = ctypes.c_double(0.0)
        um = ctypes.c_double(0.0)
        vm = ctypes.c_double(0.0)

        self.lib.dina_get_psi2d(
            psi_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(pmag), ctypes.byref(pbound), ctypes.byref(um),
            ctypes.byref(vm), ctypes.c_int(nr), ctypes.c_int(nz))

        psi2d = psi_out.reshape((nr, nz), order='F')

        # --- 边界轮廓 ---
        max_bnd = ntet
        n_bnd = ctypes.c_int(0)
        xbnd = np.zeros(max_bnd, dtype=np.float64)
        ybnd = np.zeros(max_bnd, dtype=np.float64)
        self.lib.dina_get_boundary(
            ctypes.byref(n_bnd),
            xbnd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ybnd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_bnd))
        nb = n_bnd.value
        r_bnd = xbnd[:nb].copy()
        z_bnd = ybnd[:nb].copy()

        # --- 壁轮廓 ---
        max_wall = 300
        n_wall = ctypes.c_int(0)
        xwall = np.zeros(max_wall, dtype=np.float64)
        ywall = np.zeros(max_wall, dtype=np.float64)
        self.lib.dina_get_wall(
            ctypes.byref(n_wall),
            xwall.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ywall.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_wall))
        nw = n_wall.value
        r_wall = xwall[:nw].copy()
        z_wall = ywall[:nw].copy()

        # --- 磁面轮廓 ---
        max_surf = min(npo, 310)
        max_theta = min(ntet, 134)
        n_surf = ctypes.c_int(0)
        n_theta = ctypes.c_int(0)
        xpl = np.zeros(max_surf * max_theta, dtype=np.float64)
        ypl = np.zeros(max_surf * max_theta, dtype=np.float64)
        self.lib.dina_get_flux_surfaces(
            ctypes.byref(n_surf), ctypes.byref(n_theta),
            xpl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ypl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_surf), ctypes.c_int(max_theta))
        ns = n_surf.value
        nt = n_theta.value
        xpl2d = xpl.reshape((max_surf, max_theta), order='F')
        ypl2d = ypl.reshape((max_surf, max_theta), order='F')
        flux_surfaces = []
        for i in range(ns):
            flux_surfaces.append((xpl2d[i, :nt].copy(), ypl2d[i, :nt].copy()))

        return {
            "psi2d": psi2d,
            "r_grid": x_out.copy(),
            "z_grid": y_out.copy(),
            "pmag": pmag.value,
            "pbound": pbound.value,
            "r_mag": um.value,
            "z_mag": vm.value,
            "r_bnd": r_bnd,
            "z_bnd": z_bnd,
            "r_wall": r_wall,
            "z_wall": z_wall,
            "flux_surfaces": flux_surfaces,
        }

    def get_profiles_1d(self):
        """
        获取当前时间步的 1D 径向剖面。

        返回:
            dict: 包含 rho, q, pressure, te, ti, ne, jtor, psi_1d
        """
        self._setup_postproc_interface()

        max_pts = 310
        n_prof = ctypes.c_int(0)
        rho = np.zeros(max_pts, dtype=np.float64)
        q_prof = np.zeros(max_pts, dtype=np.float64)
        p_prof = np.zeros(max_pts, dtype=np.float64)
        te_prof = np.zeros(max_pts, dtype=np.float64)
        ti_prof = np.zeros(max_pts, dtype=np.float64)
        ne_prof = np.zeros(max_pts, dtype=np.float64)
        jtor_prof = np.zeros(max_pts, dtype=np.float64)
        psi_prof = np.zeros(max_pts, dtype=np.float64)

        self.lib.dina_get_profiles(
            ctypes.byref(n_prof),
            rho.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            te_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ti_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ne_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            jtor_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            psi_prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_pts))

        n = n_prof.value
        result = {
            "rho": rho[:n].copy(),
            "q": q_prof[:n].copy(),
            "pressure": p_prof[:n].copy(),
            "te": te_prof[:n].copy(),
            "ti": ti_prof[:n].copy(),
            "ne": ne_prof[:n].copy(),
            "jtor": jtor_prof[:n].copy(),
            "psi_1d": psi_prof[:n].copy(),
        }

        # 2026-05 GS 诊断: ff(ψ) = F = R·B_φ, pp(ψ) = dP/dψ, pff(ψ) = F·dF/dψ
        # + 装置参考量 bt0_kGs (vacuum Bt @ R0), rs0_cm (R0)
        if getattr(self, "_has_gs_profiles", False):
            n2 = ctypes.c_int(0)
            ff_p = np.zeros(max_pts, dtype=np.float64)
            pp_p = np.zeros(max_pts, dtype=np.float64)
            pff_p = np.zeros(max_pts, dtype=np.float64)
            bt0 = ctypes.c_double(0.0)
            rs0 = ctypes.c_double(0.0)
            self.lib.dina_get_gs_profiles(
                ctypes.byref(n2),
                ff_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pp_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pff_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(bt0),
                ctypes.byref(rs0),
                ctypes.c_int(max_pts))
            n2v = n2.value
            result["ff"] = ff_p[:n2v].copy()
            result["pp"] = pp_p[:n2v].copy()
            result["pff"] = pff_p[:n2v].copy()
            result["bt0_kGs"] = float(bt0.value)
            result["rs0_cm"] = float(rs0.value)

        return result

    # ================================================================
    #  阶段 2/3 新增接口
    # ================================================================

    def get_separatrix(self):
        """
        获取分界面 (separatrix) 坐标。

        返回:
            dict: {"n_sep": int, "r_sep": array [cm], "z_sep": array [cm]}
        """
        self._setup_postproc_interface()
        max_pts = 1500
        n_sep = ctypes.c_int(0)
        r_sep = np.zeros(max_pts, dtype=np.float64)
        z_sep = np.zeros(max_pts, dtype=np.float64)

        self.lib.dina_get_separatrix(
            ctypes.byref(n_sep),
            r_sep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            z_sep.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_pts))

        ns = n_sep.value
        return {
            "n_sep": ns,
            "r_sep": r_sep[:ns].copy(),
            "z_sep": z_sep[:ns].copy(),
        }

    def get_gaps(self):
        """
        获取等离子体-壁间隙 (gaps) 数据。

        返回:
            dict: {"n_gaps": int, "gaps": array [cm], "x_gaps": array [cm], "y_gaps": array [cm]}
        """
        self._setup_postproc_interface()
        max_gaps = 200
        n_gaps = ctypes.c_int(0)
        gaps = np.zeros(max_gaps, dtype=np.float64)
        xg = np.zeros(max_gaps, dtype=np.float64)
        yg = np.zeros(max_gaps, dtype=np.float64)

        self.lib.dina_get_gaps(
            ctypes.byref(n_gaps),
            gaps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            yg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_gaps))

        ng = n_gaps.value
        return {
            "n_gaps": ng,
            "gaps": gaps[:ng].copy(),
            "x_gaps": xg[:ng].copy(),
            "y_gaps": yg[:ng].copy(),
        }

    def get_pf_detail(self):
        """
        获取 PF 线圈电流详细数据。

        返回:
            dict: {"npf": int, "pf_currents": array, "pf0_initial": array}
        """
        self._setup_postproc_interface()
        max_pf = 30
        npf = ctypes.c_int(0)
        pf = np.zeros(max_pf, dtype=np.float64)
        pf0 = np.zeros(max_pf, dtype=np.float64)

        self.lib.dina_get_pf_currents(
            ctypes.byref(npf),
            pf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pf0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(max_pf))

        n = npf.value
        return {
            "npf": n,
            "pf_currents": pf[:n].copy(),
            "pf0_initial": pf0[:n].copy(),
        }

    def write_eqdsk(self, file_index: int = 1):
        """
        写入 G-EQDSK 文件 (标准平衡数据格式)。
        文件名为 file{index}.eqdsk，写在当前工作目录。

        参数:
            file_index: 文件编号 (1-6)
        """
        self._setup_postproc_interface()
        if self.suppress_output:
            saved = _redirect_fortran_stdout()
        self.lib.dina_write_eqdsk(ctypes.c_int(file_index))
        if self.suppress_output:
            _restore_stdout(saved)

    def write_plasma_line(self, filename: str = "plasma.dat"):
        """
        向 plasma.dat 追加一行诊断数据。
        格式: tt tpl rmag zmag eu elong beta_p li q0 qa

        参数:
            filename: 输出文件名
        """
        self._setup_postproc_interface()
        fname_bytes = filename.encode('utf-8')
        sys.stdout.flush()
        if self.suppress_output:
            saved = _redirect_fortran_stdout()
        self.lib.dina_write_plasma_line(fname_bytes,
                                        ctypes.c_int(len(fname_bytes)))
        if self.suppress_output:
            _restore_stdout(saved)

    def dump_transport_state(self, tag: str, step_idx: int):
        """
        诊断: dump 输运态 common (c_break1..7 + en1/en2/dfm4/dfm8/DFM2 + ppx)
        到 /tmp/transport_<tag>_step<step_idx>.txt.

        参数:
            tag: 'save' or 'restore' (区分对比来源)
            step_idx: 0=保存/恢复时刻; 1..N=保存/恢复后第 N 步.
        """
        self._setup_postproc_interface()
        if not hasattr(self.lib, 'dump_transport_state'):
            return
        tag_bytes = tag.encode('utf-8')
        sys.stdout.flush()
        if self.suppress_output:
            saved = _redirect_fortran_stdout()
        self.lib.dump_transport_state(tag_bytes,
                                      ctypes.c_int(len(tag_bytes)),
                                      ctypes.c_int(step_idx))
        if self.suppress_output:
            _restore_stdout(saved)

    def write_equil(self):
        """DINA 原生 Phase D 存点: 从当前 common 写 equil.txt 到当前工作目录
        (= run 目录). 应在某个 Phase D 步 (dina.step 之后) 调用。"""
        self._setup_postproc_interface()
        if not hasattr(self.lib, 'write_equil_'):
            return
        sys.stdout.flush()
        if self.suppress_output:
            saved = _redirect_fortran_stdout()
        self.lib.write_equil_()
        if self.suppress_output:
            _restore_stdout(saved)

    def set_ramp_resume(self, flag: int):
        """置 ramp-down 原生 Phase D 重启标志 (dina.init() 之前调用 set_ramp_resume(1)):
        init 读 equil.txt 后保留其 tt/tpl, 且首个 Phase D 步走 equil3 过渡。"""
        self._setup_postproc_interface()
        if not hasattr(self.lib, 'dina_set_ramp_resume'):
            return
        self.lib.dina_set_ramp_resume(ctypes.c_int(int(flag)))

    def set_gs_timing(self, flag: int):
        """开启/关闭每步 ptoke1 墙钟累计 (dina.init() 之后调用)."""
        self._setup_postproc_interface()
        if not getattr(self, "_has_gs_timing", False):
            raise RuntimeError("libdina.so lacks dina_set_gs_timing; rebuild libdina")
        self.lib.dina_set_gs_timing(ctypes.c_int(int(flag)))

    def get_gs_timing(self):
        """本步 ptoke1 调用次数与墙钟合计 (秒). dina2 每步开头清零."""
        self._setup_postproc_interface()
        if not getattr(self, "_has_gs_timing", False):
            raise RuntimeError("libdina.so lacks dina_get_gs_timing; rebuild libdina")
        n_call = ctypes.c_int(0)
        t_sum = ctypes.c_double(0.0)
        self.lib.dina_get_gs_timing(ctypes.byref(n_call), ctypes.byref(t_sum))
        return int(n_call.value), float(t_sum.value)

    def get_phase0_gold_counts(self):
        """Return dimensions for the Phase 0 Fortran gold-data getter."""
        self._setup_postproc_interface()
        if not getattr(self, "_has_phase0_gold", False):
            raise RuntimeError("libdina.so lacks dina_get_phase0_gold")

        values = [ctypes.c_int(0) for _ in range(10)]
        self.lib.dina_get_phase0_gold_counts(
            *[ctypes.byref(v) for v in values]
        )
        keys = [
            "n_scalar",
            "n_profile",
            "n_grid",
            "n_circuit",
            "n_energy",
            "n_difmf",
            "n_tp",
            "npo",
            "nwnh",
            "max_circuit",
        ]
        return {key: val.value for key, val in zip(keys, values)}

    def get_phase0_gold_state(self):
        """
        Read a structured Phase 0 gold-data snapshot from Fortran COMMONs.

        The returned arrays are numeric blocks. Column names are defined by
        the cedes Phase 0 validation package so the Fortran ABI stays simple.
        """
        self._setup_postproc_interface()
        counts = self.get_phase0_gold_counts()
        n_scalar = counts["n_scalar"]
        n_profile = counts["n_profile"]
        n_grid = counts["n_grid"]
        n_circuit = counts["n_circuit"]
        n_energy = counts["n_energy"]
        n_difmf = counts["n_difmf"]
        n_tp = counts["n_tp"]
        npo = counts["npo"]
        nwnh = counts["nwnh"]
        max_circuit = counts["max_circuit"]

        scalars = np.zeros(n_scalar, dtype=np.float64)
        profiles = np.zeros((npo, n_profile), dtype=np.float64, order="F")
        grids = np.zeros((nwnh, n_grid), dtype=np.float64, order="F")
        circuits = np.zeros((max_circuit, n_circuit),
                            dtype=np.float64, order="F")
        energy = np.zeros((npo, n_energy), dtype=np.float64, order="F")
        difmf = np.zeros((npo, n_difmf), dtype=np.float64, order="F")
        tp = np.zeros((npo, n_tp), dtype=np.float64, order="F")

        DBLP = ctypes.POINTER(ctypes.c_double)
        self.lib.dina_get_phase0_gold(
            scalars.ctypes.data_as(DBLP),
            profiles.ctypes.data_as(DBLP),
            grids.ctypes.data_as(DBLP),
            circuits.ctypes.data_as(DBLP),
            energy.ctypes.data_as(DBLP),
            difmf.ctypes.data_as(DBLP),
            tp.ctypes.data_as(DBLP),
            ctypes.c_int(n_scalar),
            ctypes.c_int(npo),
            ctypes.c_int(n_profile),
            ctypes.c_int(nwnh),
            ctypes.c_int(n_grid),
            ctypes.c_int(max_circuit),
            ctypes.c_int(n_circuit),
            ctypes.c_int(n_energy),
            ctypes.c_int(n_difmf),
            ctypes.c_int(n_tp),
        )
        return {
            "counts": counts,
            "scalars": scalars,
            "profiles": profiles,
            "grids": grids,
            "circuits": circuits,
            "energy": energy,
            "difmf": difmf,
            "tp": tp,
        }
