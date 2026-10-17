"""DINA RL reference trajectories.

500 kA shots (14488 / 14793 / 14794 / 14795) use the control table with
linear interpolation. 14079 uses its own 400 kA control table; the
experimental Ip and EFIT shape stay available as ``own_experiment``.

All shots ramp up before T_FLAT_MS and hold a flat top from T_FLAT_MS to
CUTOFF_MS. Episodes stop at CUTOFF_MS; nothing after it is controlled.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Lowest kappa the sampler may ask for. Precheck may raise this to 1.45.
KAPPA_FLOOR_DEFAULT = 1.30

TARGET_KEYS = ("Ip", "Rmin", "Rmax", "kappa")
TRAIN_SHOTS = (14488, 14793, 14794)
EVAL_SHOT = 14795
TEST_SHOT = 14079
KA500_SHOTS = TRAIN_SHOTS + (EVAL_SHOT,)
ALL_500KA_SHOTS = KA500_SHOTS

SHAPE_RANGES = {
    "Rmin": (0.27, 0.32),
    "Rmax": (1.20, 1.33),
    "kappa": (1.30, 1.90),
}

# t_dina [ms] -> Ip [kA], Rmin [m], Rmax [m], kappa
KA500_ANCHORS_MS = np.array(
    [500.0, 600.0, 700.0, 750.0, 800.0, 1100.0, 1180.0, 1200.0], dtype=float)
KA500_VALUES = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [260.0, 0.27, 1.03, 1.5],
    [400.0, 0.27, 1.16, 1.5],
    [450.0, 0.31, 1.205, 1.9],
    [500.0, 0.31, 1.25, 1.9],
    [500.0, 0.31, 1.25, 1.9],
    [400.0, 0.31, 1.25, 1.9],
    [375.0, 0.27, 1.25, 1.5],
], dtype=float)

# 14079 test table. Given in discharge time, stored in DINA time (+500 ms).
# Rmax at 750 ms is the linear interpolation of 700/800 ms; kappa is 1.5
# before 750 ms and 1.7 from 750 ms on.
KA400_14079_ANCHORS_MS = KA500_ANCHORS_MS.copy()
KA400_14079_VALUES = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [160.0, 0.27, 1.03, 1.5],
    [300.0, 0.27, 1.16, 1.5],
    [350.0, 0.31, 1.205, 1.7],
    [400.0, 0.31, 1.25, 1.7],
    [400.0, 0.31, 1.25, 1.7],
    [400.0, 0.31, 1.25, 1.7],
    [400.0, 0.27, 1.25, 1.7],
], dtype=float)

T_FLAT_MS = 800.0
CUTOFF_MS = 1200.0
IP_RATE_MAX_KA_PER_MS = 1.5

T_EXP_OFFSET_S = 0.500

EFIT_14079 = {
    "t_start_ms": 630.0,
    "t_end_ms": 1890.0,
    "dt_ms": 10.0,
    "skip_ms": (1230, 1290, 1300, 1430, 1470, 1580, 1610, 1630, 1650),
}


def _dina_root() -> Path:
    env = os.environ.get("DINA_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    return here.parents[4] / "DINA"


def experiment_csv_path(shot: int, dina_root: Path | None = None) -> Path:
    root = dina_root or _dina_root()
    machine = root / "machines" / "exl-50U"
    for name in (f"{shot}.csv", f"data_{shot}.csv"):
        path = machine / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"未找到炮 {shot} 实验 csv: {machine}")


def ka500_target(time_ms: float) -> np.ndarray:
    """Interpolate the 500 kA control table at t_dina [ms]."""
    t = float(time_ms)
    return np.array([
        np.interp(t, KA500_ANCHORS_MS, KA500_VALUES[:, i])
        for i in range(4)
    ], dtype=np.float64)


def ka400_14079_target(time_ms: float) -> np.ndarray:
    """Interpolate the 14079 400 kA test table at t_dina [ms]."""
    t = float(time_ms)
    return np.array([
        np.interp(t, KA400_14079_ANCHORS_MS, KA400_14079_VALUES[:, i])
        for i in range(4)
    ], dtype=np.float64)


def phase_of(time_ms: float) -> str:
    """'ramp' before T_FLAT_MS, 'flat' from T_FLAT_MS to CUTOFF_MS."""
    return "ramp" if float(time_ms) < T_FLAT_MS else "flat"


def efit_times_ms(cfg: dict, n_points: int | None = None) -> list[float]:
    start = int(round(float(cfg["t_start_ms"])))
    dt = int(round(float(cfg["dt_ms"])))
    skip = {int(round(float(t))) for t in cfg.get("skip_ms", ())}
    if n_points is not None:
        times: list[float] = []
        t = start
        t_lim = start + dt * (int(n_points) + len(skip) + 1000)
        while len(times) < int(n_points) and t <= t_lim:
            if t not in skip:
                times.append(float(t))
            t += dt
        if len(times) != int(n_points):
            raise ValueError(f"无法填满 {n_points} 个 EFIT 时刻")
        return times
    end = int(round(float(cfg["t_end_ms"])))
    return [float(t) for t in range(start, end + 1, dt) if t not in skip]


def efit_config_for_shot(shot: int, dina_root: Path | None = None) -> dict:
    """EFIT time grid from the plant yaml. 14079 falls back to the built-in grid."""
    root = dina_root or _dina_root()
    path = root / "python" / "exl-50U" / "config" / f"{int(shot)}.yaml"
    if path.is_file():
        try:
            import yaml
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            efit = ((data.get("experiment") or {}).get("efit")) or {}
            if "t_start_ms" in efit and "t_end_ms" in efit:
                return dict(efit)
        except Exception:
            pass
    if int(shot) == TEST_SHOT:
        return dict(EFIT_14079)
    raise FileNotFoundError(f"炮 {shot} 没有 EFIT 时间网格: {path}")


def _load_exp_tables(shot: int, csv_path: Path | None = None) -> dict[str, np.ndarray]:
    path = csv_path or experiment_csv_path(int(shot))
    data = np.genfromtxt(str(path), delimiter=",", names=True)
    names = set(data.dtype.names or ())
    if "time" not in names or "IP_EXP" not in names:
        raise ValueError(f"{path.name} 缺少 time/IP_EXP")
    t_exp = np.atleast_1d(data["time"]).astype(float)
    ip = np.abs(np.atleast_1d(data["IP_EXP"]).astype(float))
    t_dina = (t_exp + T_EXP_OFFSET_S) * 1000.0
    order = np.argsort(t_dina)
    tables = {
        "ip_t_ms": t_dina[order],
        "ip_kA": ip[order],
    }
    if {"EFIT_RMIN", "EFIT_RMAX", "EFIT_KAPPA"}.issubset(names):
        rmin = np.atleast_1d(data["EFIT_RMIN"]).astype(float)
        rmax = np.atleast_1d(data["EFIT_RMAX"]).astype(float)
        kappa = np.atleast_1d(data["EFIT_KAPPA"]).astype(float)
        nz = np.isfinite(rmin) & np.isfinite(rmax) & np.isfinite(kappa)
        nz &= (rmin > 0) & (rmax > 0) & (kappa > 0)
        rmin, rmax, kappa = rmin[nz], rmax[nz], kappa[nz]
        n = len(rmin)
        grid = efit_config_for_shot(int(shot))
        configured = efit_times_ms(grid)
        if n == len(configured):
            t_ms = np.asarray(configured, dtype=float)
        else:
            t_ms = np.asarray(efit_times_ms(grid, n_points=n), dtype=float)
        tables.update({
            "shape_t_ms": t_ms,
            "rmin": rmin,
            "rmax": rmax,
            "kappa": kappa,
        })
    return tables


def _load_14079_tables(csv_path: Path | None = None) -> dict[str, np.ndarray]:
    return _load_exp_tables(TEST_SHOT, csv_path)


@dataclass
class ShotReferences:
    shot: int
    tables: dict[str, np.ndarray] | None = None

    def target(self, time_ms: float) -> np.ndarray:
        if self.shot in KA500_SHOTS:
            return ka500_target(time_ms)
        if self.shot == TEST_SHOT:
            return ka400_14079_target(time_ms)
        return self.target_exp(time_ms)

    def target_exp(self, time_ms: float) -> np.ndarray:
        if self.tables is None:
            self.tables = _load_exp_tables(self.shot)
        t = float(time_ms)
        ip = float(np.interp(t, self.tables["ip_t_ms"], self.tables["ip_kA"]))
        if "shape_t_ms" not in self.tables:
            raise RuntimeError(f"炮 {self.shot} csv 缺少 EFIT_RMIN/RMAX/KAPPA")
        rmin = float(np.interp(t, self.tables["shape_t_ms"], self.tables["rmin"]))
        rmax = float(np.interp(t, self.tables["shape_t_ms"], self.tables["rmax"]))
        kappa = float(np.interp(t, self.tables["shape_t_ms"], self.tables["kappa"]))
        return np.array([ip, rmin, rmax, kappa], dtype=np.float64)


class ReferenceBook:
    def __init__(self, csv_14079: Path | None = None):
        self._cache: dict[int, ShotReferences] = {}
        self._exp_cache: dict[int, ShotReferences] = {}
        self._csv_14079 = csv_14079

    def _experiment(self, shot: int) -> ShotReferences:
        shot = int(shot)
        if shot not in self._exp_cache:
            refs = ShotReferences(shot)
            csv_path = self._csv_14079 if shot == TEST_SHOT else None
            refs.tables = _load_exp_tables(shot, csv_path)
            self._exp_cache[shot] = refs
        return self._exp_cache[shot]

    def target(self, shot: int, time_ms: float, params=None) -> np.ndarray:
        if params is not None and params.mode == TWO_PHASE_MODE:
            return two_phase_target(params, time_ms)
        if params is not None and params.mode == TABLE_VARIANT_MODE:
            return table_variant_target(params, time_ms)
        if params is not None and getattr(params, "mode", "") == TABLE_14079_SHAPE_MODE:
            return ka500_with_14079_shape(time_ms)
        if params is not None and params.mode == "anchored_random":
            return anchored_target(params, time_ms)
        if params is not None and params.mode == "own_experiment":
            return self._experiment(int(shot)).target_exp(time_ms)
        if shot not in self._cache:
            self._cache[shot] = ShotReferences(int(shot))
        return self._cache[shot].target(time_ms)


def _smoothstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class TargetParams:
    mode: str = "table"
    t0_ms: float = 700.0
    anchor: tuple = (400.0, 0.27, 1.16, 1.5)
    ip_flat_kA: float = 500.0
    shape_flat: tuple = (0.31, 1.25, 1.9)
    ip_ramp_ms: float = 100.0
    shape_ramp_ms: float = 50.0
    rampdown_start_ms: float | None = None
    rampdown_rate_kA_per_ms: float = 1.25


def apply_ramp_limits(params: TargetParams, cfg: dict | None = None) -> TargetParams:
    """Keep the smoothstep peak slope at or below ip_rate_max_kA_per_ms."""
    if str(params.mode) != "anchored_random":
        return params
    cfg = dict(cfg or {})
    rate = float(cfg.get("ip_rate_max_kA_per_ms", 1.2))
    anchor_ip = float(params.anchor[0]) if params.anchor else 0.0
    t_min = 1.5 * abs(float(params.ip_flat_kA) - anchor_ip) / max(rate, 1e-3)
    params.ip_ramp_ms = max(float(params.ip_ramp_ms), t_min)
    frac = float(cfg.get("shape_ramp_frac", 0.6))
    params.shape_ramp_ms = max(float(params.shape_ramp_ms), frac * float(params.ip_ramp_ms))
    return params


def anchored_target(params: TargetParams, t_ms: float) -> np.ndarray:
    anchor = np.asarray(params.anchor, dtype=float)
    flat = np.array([params.ip_flat_kA, *params.shape_flat], dtype=float)
    wi = _smoothstep((float(t_ms) - params.t0_ms) / max(params.ip_ramp_ms, 1.0))
    ws = _smoothstep((float(t_ms) - params.t0_ms) / max(params.shape_ramp_ms, 1.0))
    out = anchor + np.array([wi, ws, ws, ws]) * (flat - anchor)
    if params.rampdown_start_ms is not None and float(t_ms) > params.rampdown_start_ms:
        out[0] = max(
            out[0] - params.rampdown_rate_kA_per_ms * (float(t_ms) - params.rampdown_start_ms),
            0.6 * params.ip_flat_kA,
        )
    return out


class TargetSampler:
    """Sample target parameters at a curriculum level. Uses only the given rng."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = dict(cfg or {})
        self.rng = rng

    def _span(self, lo0, hi0, lo1, hi1, level):
        level = float(level)
        return lo0 + (lo1 - lo0) * level, hi0 + (hi1 - hi0) * level

    def sample(self, shot: int, t0_ms: float, anchor, level: float,
               horizon_ms: float) -> TargetParams:
        cfg = self.cfg
        probs = cfg.get("mode_probs", {
            "anchored_random": 0.7, "table": 0.15, "own_experiment": 0.15,
        })
        modes, weights = zip(*probs.items())
        weight = np.asarray(weights, dtype=float)
        weight = weight / np.sum(weight)
        mode = str(self.rng.choice(np.asarray(modes), p=weight))
        if mode != "anchored_random":
            return TargetParams(mode=mode, t0_ms=float(t0_ms), anchor=tuple(anchor))
        s_lo, s_hi = self._span(
            *cfg.get("ip_scale_l0", (0.95, 1.05)),
            *cfg.get("ip_scale_l1", (0.70, 1.10)),
            level,
        )
        frac = cfg.get("shape_frac_l0", 0.2) + (1.0 - cfg.get("shape_frac_l0", 0.2)) * float(level)
        shape = []
        for key, nominal in zip(("Rmin", "Rmax", "kappa"), (0.31, 1.25, 1.9)):
            lo, hi = SHAPE_RANGES[key]
            lo_l = nominal + (lo - nominal) * frac
            hi_l = nominal + (hi - nominal) * frac
            shape.append(float(self.rng.uniform(min(lo_l, hi_l), max(lo_l, hi_l))))
        rampdown = None
        if horizon_ms > 300 and self.rng.random() < cfg.get("p_rampdown", 0.5):
            rampdown = float(t0_ms) + float(self.rng.uniform(280.0, max(horizon_ms - 60.0, 281.0)))
        ip_ramp = cfg.get("ip_ramp_ms", (60.0, 140.0))
        shape_ramp = cfg.get("shape_ramp_ms", (30.0, 120.0))
        ip_flat = 500.0 * float(self.rng.uniform(s_lo, s_hi))
        params = TargetParams(
            mode=mode,
            t0_ms=float(t0_ms),
            anchor=tuple(anchor),
            ip_flat_kA=ip_flat,
            shape_flat=tuple(shape),
            ip_ramp_ms=float(self.rng.uniform(*ip_ramp)),
            shape_ramp_ms=float(self.rng.uniform(*shape_ramp)),
            rampdown_start_ms=rampdown,
        )
        return apply_ramp_limits(params, cfg)


# ---------------------------------------------------------------------------
# Two-phase random targets: ramp from the measured start to T_FLAT_MS, then a
# flat top up to CUTOFF_MS with optional set-point changes.
# ---------------------------------------------------------------------------

TWO_PHASE_MODE = "two_phase"
TABLE_VARIANT_MODE = "table_variant"
TABLE_14079_SHAPE_MODE = "table_14079_shape"
SHAPE_NOMINAL = (0.31, 1.25, 1.9)
# Sampling center of kappa is the midpoint of 1.3–1.9. Level windows are decided.
KAPPA_LEVEL_BOUNDS = ((1.50, 1.70), (1.40, 1.80), (1.30, 1.90))
START_OFFSET_HALF = (30.0, 0.010, 0.080, 0.15)
RAMP_PROFILES = {"linear": 0.4, "ease_out": 0.2, "smoothstep": 0.2, "knee": 0.2}
_PEAK_SLOPE = {"linear": 1.0, "ease_out": 2.0, "smoothstep": 1.5}


@dataclass
class TwoPhaseParams:
    mode: str = TWO_PHASE_MODE
    t0_ms: float = 700.0
    anchor: tuple = (350.0, 0.27, 1.29, 1.5)
    start: tuple = (350.0, 0.27, 1.29, 1.5)
    ip_800_kA: float = 500.0
    shape_800: tuple = SHAPE_NOMINAL
    ip_profile: str = "linear"
    knee: tuple = (0.5, 0.5)
    shape_end_ms: float = T_FLAT_MS
    shape_profile: str = "linear"
    ip_flat_kA: float = 500.0
    ip_change: tuple | None = None
    shape_change: tuple | None = None
    catch_up: bool = False
    t_flat_ms: float = T_FLAT_MS

    @property
    def ip_ramp_ms(self) -> float:
        return max(float(self.t_flat_ms) - float(self.t0_ms), 0.0)


def ramp_profile(name: str, x: float, knee=(0.5, 0.5)) -> float:
    x = min(max(float(x), 0.0), 1.0)
    if name == "ease_out":
        return 1.0 - (1.0 - x) ** 2
    if name == "smoothstep":
        return _smoothstep(x)
    if name == "knee":
        xk, yk = float(knee[0]), float(knee[1])
        if x <= xk:
            return yk * x / max(xk, 1e-9)
        return yk + (1.0 - yk) * (x - xk) / max(1.0 - xk, 1e-9)
    return x


def profile_peak_slope(name: str, knee=(0.5, 0.5)) -> float:
    """Peak of dg/dx; the Ip slope peak is this times |dIp| / ramp duration."""
    if name == "knee":
        xk, yk = float(knee[0]), float(knee[1])
        return max(yk / max(xk, 1e-9), (1.0 - yk) / max(1.0 - xk, 1e-9))
    return _PEAK_SLOPE.get(name, 1.0)


def _flat_ip(params: TwoPhaseParams, t: float) -> float:
    ip = float(params.ip_800_kA)
    if params.ip_change is not None:
        t_c, ip_new, rate = (float(v) for v in params.ip_change)
        if t > t_c:
            delta = ip_new - ip
            ip += np.sign(delta) * min(rate * (t - t_c), abs(delta))
    return ip


def two_phase_target(params: TwoPhaseParams, t_ms: float) -> np.ndarray:
    t = float(t_ms)
    t0 = float(params.t0_ms)
    start = np.asarray(params.start, dtype=float)
    shape_800 = np.asarray(params.shape_800, dtype=float)
    t_flat = float(params.t_flat_ms)
    if t <= t0:
        return start.copy()
    if t < t_flat:
        g = ramp_profile(params.ip_profile, (t - t0) / max(t_flat - t0, 1e-9), params.knee)
        ip = start[0] + g * (float(params.ip_800_kA) - start[0])
    else:
        ip = _flat_ip(params, t)
    t_s = float(params.shape_end_ms)
    if t < t_s:
        g = ramp_profile(params.shape_profile, (t - t0) / max(t_s - t0, 1e-9))
        shape = start[1:4] + g * (shape_800 - start[1:4])
    else:
        shape = shape_800.copy()
    if params.shape_change is not None:
        t_c, duration = float(params.shape_change[0]), float(params.shape_change[1])
        new = np.asarray(params.shape_change[2], dtype=float)
        if t > t_c:
            w = min((t - t_c) / max(duration, 1e-9), 1.0)
            shape = shape + w * (new - shape_800)
    return np.array([ip, *shape], dtype=np.float64)


def kappa_floor() -> float:
    """Training lower bound. DINA_KAPPA_FLOOR overrides the default 1.3."""
    raw = os.environ.get("DINA_KAPPA_FLOOR", "").strip()
    if not raw:
        return float(KAPPA_FLOOR_DEFAULT)
    return float(raw)


def apply_kappa_floor(bounds) -> tuple[float, float]:
    lo, hi = float(bounds[0]), float(bounds[1])
    return max(lo, kappa_floor()), hi


def kappa_bounds_for_frac(frac: float) -> tuple[float, float]:
    """Decided kappa window for a curriculum shape_frac (0.3 / 0.6 / 1.0)."""
    frac = float(frac)
    if frac < 0.45:
        return KAPPA_LEVEL_BOUNDS[0]
    if frac < 0.8:
        return KAPPA_LEVEL_BOUNDS[1]
    return KAPPA_LEVEL_BOUNDS[2]


def sample_shape(rng: np.random.Generator, frac: float, kappa_range=None) -> tuple:
    """Rmin/Rmax still open around the table nominal. Kappa uses the level window."""
    shape = []
    for key, nominal in zip(("Rmin", "Rmax"), SHAPE_NOMINAL[:2]):
        lo, hi = SHAPE_RANGES[key]
        lo_l = nominal + (lo - nominal) * float(frac)
        hi_l = nominal + (hi - nominal) * float(frac)
        shape.append(float(rng.uniform(min(lo_l, hi_l), max(lo_l, hi_l))))
    bounds = apply_kappa_floor(
        tuple(kappa_range) if kappa_range is not None else kappa_bounds_for_frac(frac))
    shape.append(float(rng.uniform(float(bounds[0]), float(bounds[1]))))
    return tuple(shape)


def table_variant_values(ip_flat_kA: float, kappa_flat: float) -> np.ndarray:
    """500 kA table. Ip scales. Kappa changes only on the 750–1180 ms anchors.

    700 ms and earlier, and the 1200 ms corner, keep the table's own kappa
    (1.5, or 0 at 500 ms). The flat anchors are replaced, not scaled.
    """
    values = np.array(KA500_VALUES, dtype=float, copy=True)
    values[:, 0] *= float(ip_flat_kA) / 500.0
    for index, time_ms in enumerate(KA500_ANCHORS_MS):
        if 750.0 - 1e-6 <= float(time_ms) <= 1180.0 + 1e-6:
            values[index, 3] = float(kappa_flat)
    return values


def table_variant_slope(ip_flat_kA: float) -> float:
    """Peak |dIp/dt| of a scaled table, kA/ms. Kappa does not enter."""
    ip = KA500_VALUES[:, 0] * (float(ip_flat_kA) / 500.0)
    dt = np.diff(KA500_ANCHORS_MS)
    return float(np.max(np.abs(np.diff(ip) / dt)))


def ka500_with_14079_shape(time_ms: float) -> np.ndarray:
    """14795 device uses the 500 kA Ip table and the 14079 table's shape."""
    ip = ka500_target(time_ms)
    shape = ka400_14079_target(time_ms)
    return np.array([ip[0], shape[1], shape[2], shape[3]], dtype=np.float64)


def table_variant_target(params, time_ms: float) -> np.ndarray:
    values = table_variant_values(float(params.ip_flat_kA), float(params.kappa_flat))
    t = float(time_ms)
    return np.array([
        np.interp(t, KA500_ANCHORS_MS, values[:, i]) for i in range(4)
    ], dtype=np.float64)


@dataclass
class TableVariantParams:
    mode: str = TABLE_VARIANT_MODE
    t0_ms: float = 700.0
    anchor: tuple = (400.0, 0.27, 1.16, 1.5)
    ip_flat_kA: float = 500.0
    kappa_flat: float = 1.9


def reachable_ip(start_ip: float, t0_ms: float, rate: float = IP_RATE_MAX_KA_PER_MS,
                 t_flat_ms: float = T_FLAT_MS) -> tuple[float, float]:
    """Ip range reachable at t_flat_ms with a linear ramp at the rate limit."""
    span = float(rate) * max(float(t_flat_ms) - float(t0_ms), 0.0)
    return float(start_ip) - span, float(start_ip) + span


def build_two_phase(t0_ms: float, anchor, ip_flat_kA: float, shape_flat, *,
                    start=None, ip_profile: str = "linear", knee=(0.5, 0.5),
                    shape_end_ms: float | None = None, shape_profile: str = "linear",
                    ip_change=None, shape_change=None,
                    rate: float = IP_RATE_MAX_KA_PER_MS) -> TwoPhaseParams:
    """Deterministic two-phase target. Unreachable flats catch up after T_FLAT_MS."""
    anchor = tuple(float(v) for v in anchor)
    start = anchor if start is None else tuple(float(v) for v in start)
    lo, hi = reachable_ip(start[0], t0_ms, rate)
    ip_800 = float(min(max(float(ip_flat_kA), lo), hi))
    catch_up = abs(ip_800 - float(ip_flat_kA)) > 1e-6
    if catch_up:
        ip_change = (T_FLAT_MS, float(ip_flat_kA), float(rate))
    if profile_peak_slope(ip_profile, knee) * abs(ip_800 - start[0]) \
            > float(rate) * max(T_FLAT_MS - float(t0_ms), 1e-9) + 1e-9:
        ip_profile = "linear"
    if shape_end_ms is None:
        shape_end_ms = T_FLAT_MS
    return TwoPhaseParams(
        t0_ms=float(t0_ms), anchor=anchor, start=start, ip_800_kA=ip_800,
        shape_800=tuple(float(v) for v in shape_flat), ip_profile=ip_profile,
        knee=tuple(knee), shape_end_ms=float(shape_end_ms), shape_profile=shape_profile,
        ip_flat_kA=float(ip_flat_kA), ip_change=ip_change, shape_change=shape_change,
        catch_up=bool(catch_up),
    )


class TwoPhaseSampler:
    """Random two-phase targets for one curriculum level. Uses only the given rng.

    level_spec keys: ip_scale (lo, hi) x 500 kA, shape_frac, p_ip_change,
    p_shape_change. cfg keys: mode_probs, p_start_offset, ip_rate_max_kA_per_ms.
    """

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = dict(cfg or {})
        self.rng = rng

    def _choice(self, probs: dict) -> str:
        names, weights = zip(*probs.items())
        weight = np.asarray(weights, dtype=float)
        return str(self.rng.choice(np.asarray(names), p=weight / weight.sum()))

    def sample(self, shot: int, t0_ms: float, anchor, level_spec: dict):
        cfg = self.cfg
        rng = self.rng
        mode = self._choice(cfg.get("mode_probs") or {
            TWO_PHASE_MODE: 0.80, "table": 0.05, TABLE_VARIANT_MODE: 0.15})
        anchor = tuple(float(v) for v in anchor)
        lo_s, hi_s = (500.0 * float(v) for v in level_spec["ip_scale"])
        frac = float(level_spec["shape_frac"])
        kappa_range = apply_kappa_floor(
            tuple(level_spec.get("kappa_range") or kappa_bounds_for_frac(frac)))
        if mode == TABLE_VARIANT_MODE:
            return TableVariantParams(
                t0_ms=float(t0_ms), anchor=anchor,
                ip_flat_kA=float(rng.uniform(lo_s, hi_s)),
                kappa_flat=float(rng.uniform(*kappa_range)),
            )
        if mode != TWO_PHASE_MODE:
            return TargetParams(mode=mode, t0_ms=float(t0_ms), anchor=anchor)
        rate = float(cfg.get("ip_rate_max_kA_per_ms", IP_RATE_MAX_KA_PER_MS))
        start = np.asarray(anchor, dtype=float)
        if rng.random() < float(cfg.get("p_start_offset", 0.3)):
            half = np.asarray(cfg.get("start_offset_half", START_OFFSET_HALF), dtype=float)
            start = start + rng.uniform(-1.0, 1.0, size=4) * half
        flat = float(rng.uniform(lo_s, hi_s))
        profile = self._choice(cfg.get("ramp_profiles") or RAMP_PROFILES)
        knee = (float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.2, 0.8)))
        span = T_FLAT_MS - float(t0_ms)
        shape_end = T_FLAT_MS if span < 30.0 else float(rng.uniform(float(t0_ms) + 30.0, T_FLAT_MS))
        shape_profile = "smoothstep" if rng.random() < 0.5 else "linear"
        shape_800 = sample_shape(rng, frac, kappa_range)
        params = build_two_phase(
            t0_ms, anchor, flat, shape_800, start=tuple(start), ip_profile=profile,
            knee=knee, shape_end_ms=shape_end, shape_profile=shape_profile, rate=rate)
        if not params.catch_up and rng.random() < float(level_spec.get("p_ip_change", 0.0)):
            params.ip_change = (float(rng.uniform(820.0, 1150.0)),
                                float(rng.uniform(lo_s, hi_s)),
                                float(rng.uniform(0.5, rate)))
        if rng.random() < float(level_spec.get("p_shape_change", 0.0)):
            params.shape_change = (float(rng.uniform(850.0, 1180.0)),
                                   float(rng.uniform(20.0, 60.0)),
                                   sample_shape(rng, frac, kappa_range))
        return params
