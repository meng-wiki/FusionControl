#!/usr/bin/env python3
"""EXL-50U 炮号与配置文件路径解析 (供 run.sh / gen / plot 共用)."""
from __future__ import annotations

from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SHOT_ID = 13844
LEGACY_SHOT_ID = 13844


def config_path_for_shot(shot_id: int | None = None) -> Path:
    """``config/{shot_id}.yaml`` 场景配置文件路径."""
    return THIS_DIR / "config" / f"{shot_id or DEFAULT_SHOT_ID}.yaml"


def resolve_config_path(shot_or_config: str | int | None = None) -> Path:
    """将炮号或配置文件路径解析为绝对 YAML 路径.

    - ``None`` -> ``config/13844.yaml``
    - ``13910`` / ``"13910"`` -> ``config/13910.yaml``
    - ``"config/13910.yaml"`` -> 绝对路径
    """
    if shot_or_config is None:
        return config_path_for_shot(DEFAULT_SHOT_ID)
    text = str(shot_or_config).strip()
    if not text:
        return config_path_for_shot(DEFAULT_SHOT_ID)
    path = Path(text)
    if path.suffix in {".yaml", ".yml"}:
        if path.is_absolute():
            return path
        candidate = THIS_DIR / path
        if candidate.is_file():
            return candidate
        candidate = Path.cwd() / path
        if candidate.is_file():
            return candidate.resolve()
        return (THIS_DIR / path).resolve()
    return config_path_for_shot(int(text))


def run_dir_for_config(config_path: Path | str) -> Path:
    """从 YAML 解析运行目录 ``python/runs/exl-50U/run_{shot_id}_full``."""
    import sys

    python_dir = THIS_DIR.parent
    sys.path.insert(0, str(python_dir / "core"))
    from run_config import load_config

    cfg = load_config(config_path)
    return python_dir / "runs" / "exl-50U" / cfg.output.run_subdir


def experiment_csv_path(shot_id: int, dina_root: Path) -> Path:
    """解析实验 csv: 13844 优先 ``data_13844.csv``, 其余为 ``{shot_id}.csv``."""
    machine_dir = dina_root / "machines" / "exl-50U"
    candidates: list[Path] = []
    if shot_id == LEGACY_SHOT_ID:
        candidates.append(machine_dir / "data_13844.csv")
    candidates.append(machine_dir / f"{shot_id}.csv")
    candidates.append(machine_dir / f"data_{shot_id}.csv")
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(p.name for p in candidates)
    raise FileNotFoundError(
        f"shot_id={shot_id} 未找到实验 csv (已尝试 {tried})")
