# -*- coding: utf-8 -*-
"""Short native-plant throughput check, then an -O3 voltage replay.

Docker is not a speed path on this machine. The production libdina.so is
replaced only when the -O3 replay matches Ip and the step is actually faster.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .eval_episode import run_validation_episode

_ROOT = Path(__file__).resolve().parents[4]
_LIB = _ROOT / "DINA" / "python" / "core" / "libdina.so"
_BUILD = _ROOT / "DINA" / "python" / "core" / "build_libdina.sh"
_PLANT = _ROOT / "DINA" / "python" / "exl-50U" / "plant_server.py"
_REPORT = (
    Path(__file__).resolve().parent / "results" / "DINA_RAY" / "speed_bench.txt"
)
_OPT_PORT = 5700
_REPLAY_STEPS = 8


def _zero(_obs):
    return np.zeros(6, dtype=np.float32)


def _wait_port(port: int, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def plant_count_bench(counts=(32, 48, 64), steps: int = 8) -> list[str]:
    """Restart native plants and time a short parallel sample. Restores 32."""
    from .default_ray import native_start

    lines = ["# native plant count"]
    base = 5560
    for count in counts:
        print(f"starting {count} plants", flush=True)
        native_start(base, count)
        ports = [base + i for i in range(count)]
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(
                lambda port: run_validation_episode(
                    port, _zero, max_steps=steps, trace_out=[]),
                ports))
        wall = time.perf_counter() - started
        taken = sum(item["steps"] for item in results)
        rate = taken / wall if wall > 0 else float("nan")
        failed = sum(1 for item in results if item["failed"])
        step_dt = [row["dt"] for item in results for row in item["trace"]]
        line = (f"n={count} steps={taken} wall_s={wall:.2f} "
                f"steps_per_s={rate:.2f} mean_step_s={_mean(step_dt):.3f} "
                f"failed_episodes={failed}")
        print(line, flush=True)
        lines.append(line)
    print("restoring 32 plants", flush=True)
    native_start(base, 32)
    lines.append("restored n=32")
    return lines


def _replay(port: int) -> dict:
    trace: list = []
    outcome = run_validation_episode(
        port, _zero, max_steps=_REPLAY_STEPS, trace_out=trace)
    return outcome


def _start_one(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    python = os.environ.get("DINA_PLANT_PYTHON", sys.executable)
    log_dir = Path("/tmp/dina_plants")
    log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / f"plant_{port}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [python, str(_PLANT), "--host", "127.0.0.1", "--port", str(port),
         "--checkpoint-ms", "700"],
        env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
    )
    if not _wait_port(port):
        raise RuntimeError(f"plant {port} did not listen")
    return proc


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _o3_build_script() -> Path:
    """Copy the build script without editing the repo copy.

    The script locates sources from its own directory, so a copy in /tmp
    would look for dina_99.a under /. Pin that directory, send -O3 output
    to /tmp, and leave python/core/libdina.so untouched during the compile.
    """
    text = _BUILD.read_text(encoding="utf-8")
    if "-ffast-math" in text:
        raise RuntimeError("build script already contains -ffast-math")
    marker = 'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"'
    if marker not in text:
        raise RuntimeError("build script no longer derives SCRIPT_DIR from its path")
    text = text.replace(marker, f'SCRIPT_DIR="{_BUILD.parent}"', 1)
    text = text.replace(" -O2", " -O3 -march=native")
    text = text.replace(
        'cp libdina.so "$CORE_DIR/libdina.so"',
        "cp libdina.so /tmp/libdina_o3.so",
        1,
    )
    if "-ffast-math" in text:
        raise RuntimeError("refusing to build with -ffast-math")
    script = Path("/tmp/build_libdina_o3.sh")
    script.write_text(text, encoding="utf-8")
    return script


def _activate_library(source: Path) -> Path:
    """Point the plant path at source on a new inode.

    /tmp is a different filesystem from the library, so the previous file
    is copied aside and the directory entry is replaced in place.
    """
    held = Path("/tmp/libdina_held.so")
    if held.exists():
        held.unlink()
    shutil.copy2(_LIB, held)
    staged = _LIB.with_name(_LIB.name + ".staged")
    shutil.copy2(source, staged)
    os.replace(staged, _LIB)
    return held


def _restore_library(held: Path | None) -> None:
    if held is None or not held.is_file():
        return
    staged = _LIB.with_name(_LIB.name + ".staged")
    shutil.copy2(held, staged)
    os.replace(staged, _LIB)


def opt_replay(reference_port: int = 5591) -> list[str]:
    """Replay one voltage on the current library and on -O3 -march=native.

    The production .so stays in place unless Ip matches and the step is faster.
    -ffast-math is not used. Objects that the build script does not recompile
    stay as they are in dina_99.a.
    """
    lines = ["# -O3 voltage replay"]
    before = _replay(reference_port)
    before_ip = [row["ip"] for row in before["trace"]]
    before_dt = [row["dt"] for row in before["trace"]]
    lines.append(
        f"o2 port={reference_port} steps={before['steps']} "
        f"mean_dt={_mean(before_dt):.3f} ip={before_ip}"
    )
    print(lines[-1], flush=True)
    saved = Path("/tmp/libdina_o2.so")
    built = Path("/tmp/libdina_o3.so")
    shutil.copy2(_LIB, saved)
    if built.exists():
        built.unlink()
    script = _o3_build_script()
    print("building -O3 -march=native", flush=True)
    build = subprocess.run(["bash", str(script)])
    if build.returncode != 0 or not built.is_file():
        lines.append("o3 build failed; production libdina.so left unchanged")
        print(lines[-1], flush=True)
        return lines
    proc = None
    held = None
    try:
        try:
            held = _activate_library(built)
            proc = _start_one(_OPT_PORT)
        finally:
            _restore_library(held)
    except Exception as exc:
        lines.append(f"o3 plant did not start: {exc}; production libdina.so restored")
        print(lines[-1], flush=True)
        return lines
    if proc is None:
        lines.append("o3 plant did not start; production libdina.so restored")
        print(lines[-1], flush=True)
        return lines
    after = None
    try:
        after = _replay(_OPT_PORT)
    except Exception as exc:
        lines.append(f"o3 replay failed: {exc}; production libdina.so restored")
        print(lines[-1], flush=True)
    finally:
        _stop(proc)
    if after is None:
        return lines
    after_ip = [row["ip"] for row in after["trace"]]
    after_dt = [row["dt"] for row in after["trace"]]
    lines.append(
        f"o3 port={_OPT_PORT} steps={after['steps']} "
        f"mean_dt={_mean(after_dt):.3f} ip={after_ip}"
    )
    print(lines[-1], flush=True)
    matched = _ip_matches(before_ip, after_ip)
    faster = _mean(after_dt) < 0.95 * _mean(before_dt)
    if matched and faster and built.is_file():
        # Replace the directory entry. Plants started before this still
        # have the -O2 inode mapped until they are restarted.
        if _LIB.exists():
            _LIB.unlink()
        shutil.copy2(built, _LIB)
        from .default_ray import native_start
        native_start(5560, 32)
        decision = "keep -O3: Ip matched and step time dropped more than 5%"
    else:
        decision = (
            "keep -O2: "
            + ("Ip matched" if matched else "Ip drifted")
            + (", faster" if faster else ", not faster enough")
        )
    lines.append(decision)
    print(decision, flush=True)
    return lines


def _ip_matches(before, after, abs_tol: float = 100.0) -> bool:
    if len(before) != len(after) or not before:
        return False
    for left, right in zip(before, after):
        if not (np.isfinite(left) and np.isfinite(right)):
            return False
        if abs(left - right) > abs_tol:
            return False
    return True


def _mean(values) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def _append_report(lines: list[str]) -> None:
    if not lines:
        return
    _REPORT.parent.mkdir(parents=True, exist_ok=True)
    with _REPORT.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"wrote {_REPORT}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plants-only", action="store_true")
    parser.add_argument("--opt-only", action="store_true")
    args = parser.parse_args()
    if not args.opt_only:
        _append_report(plant_count_bench())
    if not args.plants_only:
        _append_report(opt_replay())


if __name__ == "__main__":
    main()
