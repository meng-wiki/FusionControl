#!/usr/bin/env python3
"""Stage self-contained dina-plant Docker context from the DINA repo."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
DOCKER_DIR = PKG / "docker"
CONTEXT = DOCKER_DIR / "context"
SHOTS = (14488, 14793, 14794, 14795, 14079)
CHECKPOINT_MS = 700
TEMPLATE_FILES = (
    "dina_data.dat",
    "scr_data.dat",
    "volt.dat",
    "pf_turns.dat",
    "control_init_1.dat",
)


def _dina_root() -> Path:
    env = os.environ.get("DINA_ROOT", "").strip()
    if env:
        return Path(env).resolve()
    return (PKG.parents[4] / "DINA").resolve()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copytree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)


def _run_dir_for_shot(dina: Path, shot: int) -> Path:
    runs = dina / "python" / "runs" / "exl-50U"
    yaml_path = dina / "python" / "exl-50U" / "config" / f"{shot}.yaml"
    if yaml_path.is_file():
        try:
            import yaml
            data = yaml.safe_load(yaml_path.read_text()) or {}
            sub = (data.get("output") or {}).get("run_subdir")
            if sub:
                return runs / str(sub)
        except Exception:
            pass
    for name in (f"run_{shot}_full", f"run_{shot}"):
        cand = runs / name
        if cand.is_dir():
            return cand
    return runs / f"run_{shot}_full"


def _maybe_gen_inputs(dina: Path, shot: int, allow_missing: bool = False) -> Path:
    run_dir = _run_dir_for_shot(dina, shot)
    needed = [run_dir / name for name in TEMPLATE_FILES]
    if all(p.is_file() for p in needed):
        return run_dir
    gen = dina / "python" / "exl-50U" / "gen_full_inputs.py"
    cfg = dina / "python" / "exl-50U" / "config" / f"{shot}.yaml"
    print(f"[stage] generating inputs for {shot}")
    try:
        subprocess.check_call([sys.executable, str(gen), "--config", str(cfg)],
                              cwd=str(dina / "python" / "exl-50U"))
    except (OSError, subprocess.CalledProcessError) as exc:
        if allow_missing:
            print(f"[stage][WARN] 无法生成 {shot} 输入: {exc}")
            return run_dir
        raise
    return run_dir


def stage(force: bool = True, allow_partial: bool = False) -> Path:
    dina = _dina_root()
    if force and CONTEXT.exists():
        shutil.rmtree(CONTEXT)
    CONTEXT.mkdir(parents=True, exist_ok=True)

    lib = Path(os.environ.get("DINA_LIB", dina / "python" / "core" / "libdina.so"))
    if not lib.is_file():
        raise FileNotFoundError(f"libdina.so 不存在: {lib}")

    core_src = dina / "python" / "core"
    core_dst = CONTEXT / "python" / "core"
    core_dst.mkdir(parents=True, exist_ok=True)
    for name in ("dina_core.py", "controller.py", "run_config.py"):
        _copy_file(core_src / name, core_dst / name)
    _copy_file(lib, core_dst / "libdina.so")

    exl_dst = CONTEXT / "python" / "exl-50U"
    exl_dst.mkdir(parents=True, exist_ok=True)
    _copy_file(dina / "python" / "exl-50U" / "plant_server.py",
               exl_dst / "plant_server.py")
    _copy_file(dina / "python" / "exl-50U" / "shot_config.py",
               exl_dst / "shot_config.py")
    cfg_src = dina / "python" / "exl-50U" / "config"
    for shot in SHOTS:
        _copy_file(cfg_src / f"{shot}.yaml",
                   exl_dst / "config" / f"{shot}.yaml")

    _copytree(dina / "python" / "data" / "exl-50U" / "green",
              CONTEXT / "python" / "data" / "exl-50U" / "green")
    _copytree(dina / "machines" / "imp", CONTEXT / "machines" / "imp")
    machine_src = dina / "machines" / "exl-50U"
    machine_dst = CONTEXT / "machines" / "exl-50U"
    machine_dst.mkdir(parents=True, exist_ok=True)
    for shot in SHOTS:
        csv = machine_src / f"{shot}.csv"
        if csv.is_file():
            _copy_file(csv, machine_dst / csv.name)
    tok = machine_src / "tokamak_config.dat"
    if tok.is_file():
        _copy_file(tok, machine_dst / tok.name)

    missing = []
    ckpt_root = Path(os.environ.get("CHECKPOINT_DIR", "")) if os.environ.get(
        "CHECKPOINT_DIR") else None
    for shot in SHOTS:
        run_dir = _maybe_gen_inputs(dina, shot, allow_missing=allow_partial)
        tmpl_dst = CONTEXT / "shots" / str(shot) / "template"
        tmpl_dst.mkdir(parents=True, exist_ok=True)
        for name in TEMPLATE_FILES:
            src = run_dir / name
            if src.is_file():
                _copy_file(src, tmpl_dst / name)
        if ckpt_root is not None:
            ckpt = ckpt_root / str(shot) / f"checkpoint_{CHECKPOINT_MS}ms"
        else:
            ckpt = run_dir / f"checkpoint_{CHECKPOINT_MS}ms"
        equil = ckpt / "equil.txt"
        if not equil.is_file():
            missing.append(shot)
            continue
        ckpt_dst = CONTEXT / "shots" / str(shot) / f"checkpoint_{CHECKPOINT_MS}ms"
        ckpt_dst.mkdir(parents=True, exist_ok=True)
        _copy_file(equil, ckpt_dst / "equil.txt")
        pid = ckpt / "vs_pid_state.json"
        if pid.is_file():
            _copy_file(pid, ckpt_dst / "vs_pid_state.json")
        else:
            print(f"[stage][WARN] {shot} 缺 vs_pid_state.json")

    entry = DOCKER_DIR / "entrypoint.sh"
    if entry.is_file():
        _copy_file(entry, CONTEXT / "entrypoint.sh")
        os.chmod(CONTEXT / "entrypoint.sh", 0o755)

    (CONTEXT / ".dockerignore").write_text("**/*.pyc\n**/__pycache__\n")

    if missing and not allow_partial:
        shots = ", ".join(str(s) for s in missing)
        raise FileNotFoundError(
            f"缺少 {CHECKPOINT_MS} ms 存点: {shots}\n"
            f"先在 DINA 仓库跑: ./run_checkpoint.sh <shot> {CHECKPOINT_MS}\n"
            f"DINA_ROOT={dina}"
        )
    if missing:
        print(f"[stage][WARN] 部分炮缺少存点: {missing}")
    print(f"[stage] context ready → {CONTEXT}")
    return CONTEXT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--no-force", action="store_true")
    args = ap.parse_args()
    try:
        stage(force=not args.no_force, allow_partial=args.allow_partial)
    except FileNotFoundError as exc:
        print(f"[stage] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
