"""DINA RL reference trajectories.

500 kA shots (14488 / 14793 / 14794 / 14795) use the control table with
linear interpolation. 14079 uses experimental Ip and EFIT shape.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

TARGET_KEYS = ("Ip", "Rmin", "Rmax", "kappa")
TRAIN_SHOTS = (14488, 14793, 14794)
EVAL_SHOT = 14795
TEST_SHOT = 14079
KA500_SHOTS = TRAIN_SHOTS + (EVAL_SHOT,)
ALL_500KA_SHOTS = KA500_SHOTS

SHAPE_RANGES = {
    "Rmin": (0.27, 0.32),
    "Rmax": (1.20, 1.33),
    "kappa": (1.45, 1.92),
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

    def target(self, shot: int, time_ms: float, params: "TargetParams | None" = None) -> np.ndarray:
        if params is not None and params.mode == "anchored_random":
            return anchored_target(params, time_ms)
        if params is not None and params.mode == "own_experiment" and int(shot) != TEST_SHOT:
            return self._experiment(int(shot)).target_exp(time_ms)
        if shot not in self._cache:
            refs = ShotReferences(int(shot))
            if shot == TEST_SHOT:
                refs.tables = _load_14079_tables(self._csv_14079)
            self._cache[shot] = refs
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
