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


def _load_14079_tables(csv_path: Path | None = None) -> dict[str, np.ndarray]:
    path = csv_path or experiment_csv_path(TEST_SHOT)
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
        configured = efit_times_ms(EFIT_14079)
        if n == len(configured):
            t_ms = np.asarray(configured, dtype=float)
        else:
            t_ms = np.asarray(efit_times_ms(EFIT_14079, n_points=n), dtype=float)
        tables.update({
            "shape_t_ms": t_ms,
            "rmin": rmin,
            "rmax": rmax,
            "kappa": kappa,
        })
    return tables


@dataclass
class ShotReferences:
    shot: int
    tables: dict[str, np.ndarray] | None = None

    def target(self, time_ms: float) -> np.ndarray:
        if self.shot in KA500_SHOTS:
            return ka500_target(time_ms)
        if self.tables is None:
            self.tables = _load_14079_tables()
        t = float(time_ms)
        ip = float(np.interp(t, self.tables["ip_t_ms"], self.tables["ip_kA"]))
        if "shape_t_ms" not in self.tables:
            raise RuntimeError("14079 csv 缺少 EFIT_RMIN/RMAX/KAPPA")
        rmin = float(np.interp(t, self.tables["shape_t_ms"], self.tables["rmin"]))
        rmax = float(np.interp(t, self.tables["shape_t_ms"], self.tables["rmax"]))
        kappa = float(np.interp(t, self.tables["shape_t_ms"], self.tables["kappa"]))
        return np.array([ip, rmin, rmax, kappa], dtype=np.float64)


class ReferenceBook:
    def __init__(self, csv_14079: Path | None = None):
        self._cache: dict[int, ShotReferences] = {}
        self._csv_14079 = csv_14079

    def target(self, shot: int, time_ms: float) -> np.ndarray:
        if shot not in self._cache:
            refs = ShotReferences(int(shot))
            if shot == TEST_SHOT:
                refs.tables = _load_14079_tables(self._csv_14079)
            self._cache[shot] = refs
        return self._cache[shot].target(time_ms)
