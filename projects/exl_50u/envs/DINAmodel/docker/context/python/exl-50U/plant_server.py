#!/usr/bin/env python3
"""TCP plant server for DINA warm-start RL (INIT / RESET / STEP / EXIT).

Each accepted connection is handled in a forked child because libdina.so keeps
Fortran globals. The client must reconnect for a second RESET.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import sys
import traceback
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = THIS_DIR.parent
DINA_ROOT = PYTHON_DIR.parent
CORE_DIR = PYTHON_DIR / "core"

SUPPORTED_SHOTS = (14488, 14793, 14794, 14795, 14079)
DEFAULT_SHOT = 14795
DEFAULT_CHECKPOINT_MS = 700
N_DRIVE = 11
N_PF = 13
# PF3/PF4 (circuits 4/5): EXL-50U experiment and calibration keep them open
# (gen_full_inputs.DISCONNECT_WINDOWS). RL training may reconnect them with the
# real resistance below via RESET {"pf34_connect": true}.
PF34_RES_OHM_DEFAULT = 0.00277   # gen_full_inputs.PF_RES_OHM[3:5]
PF34_TURNS = 23                  # gen_full_inputs.N_TURNS_FULL[3:5]
TEMPLATE_FILES = (
    "dina_data.dat",
    "scr_data.dat",
    "volt.dat",
    "pf_turns.dat",
    "control_init_1.dat",
)


def _plant_root() -> Path | None:
    raw = os.environ.get("DINA_PLANT_ROOT", "").strip()
    return Path(raw) if raw else None


def shot_paths(shot: int, checkpoint_ms: int = DEFAULT_CHECKPOINT_MS,
               variant: str | None = None) -> dict[str, Path]:
    """Resolve template / checkpoint / library paths for one shot."""
    root = _plant_root()
    if root is not None:
        base = root / "shots" / str(shot)
        if variant:
            base = base / "variants" / str(variant)
        return {
            "template": base / "template",
            "ckpt": base / f"checkpoint_{checkpoint_ms}ms",
            "lib": root / "python" / "core" / "libdina.so",
            "green": root / "python" / "data" / "exl-50U" / "green",
            "imp": root / "machines" / "imp",
            "config": (base / "config.yaml") if variant else
                      root / "python" / "exl-50U" / "config" / f"{shot}.yaml",
        }
    if variant:
        base = DINA_ROOT / "shots" / str(shot) / "variants" / str(variant)
        return {
            "template": base / "template",
            "ckpt": base / f"checkpoint_{checkpoint_ms}ms",
            "lib": CORE_DIR / "libdina.so",
            "green": PYTHON_DIR / "data" / "exl-50U" / "green",
            "imp": DINA_ROOT / "machines" / "imp",
            "config": base / "config.yaml",
        }
    runs = PYTHON_DIR / "runs" / "exl-50U"
    run_dir = runs / f"run_{shot}_full"
    cfg_path = THIS_DIR / "config" / f"{shot}.yaml"
    if cfg_path.is_file():
        try:
            import yaml
            data = yaml.safe_load(cfg_path.read_text()) or {}
            sub = (data.get("output") or {}).get("run_subdir")
            if sub:
                run_dir = runs / str(sub)
        except Exception:
            pass
    if not run_dir.is_dir():
        alt = runs / f"run_{shot}"
        if alt.is_dir():
            run_dir = alt
    return {
        "template": run_dir,
        "ckpt": run_dir / f"checkpoint_{checkpoint_ms}ms",
        "lib": CORE_DIR / "libdina.so",
        "green": PYTHON_DIR / "data" / "exl-50U" / "green",
        "imp": DINA_ROOT / "machines" / "imp",
        "config": THIS_DIR / "config" / f"{shot}.yaml",
    }


def link_green_files(run_dir: Path, green_dir: Path) -> None:
    if not green_dir.is_dir():
        raise FileNotFoundError(f"Green 目录不存在: {green_dir}")
    flats = sorted(green_dir.glob("*.flat")) + sorted(green_dir.glob("*.fl"))
    if not flats:
        raise FileNotFoundError(f"{green_dir} 下没有 *.flat")
    for src in flats:
        dst = run_dir / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    idx_file = run_dir / "flux_flat.fl"
    if not idx_file.exists():
        names = [
            "glcoeff_mat.flat", "pmj_mat.flat", "pfc_mat.flat", "pfres_mat.flat",
            "rcam_mat.flat", "pfind_mat.flat", "vesarr_mat.flat", "fluxarr_mat.flat",
            "pslgreen_mat.flat", "pfgreen_mat.flat", "vesgreen_mat.flat",
            "bprgreen_mat.flat", "pfprobe_mat.flat", "vesprobe_mat.flat",
            "gridrange.flat", "xu_mat.flat", "yu_mat.flat",
        ]
        lines = []
        for i, name in enumerate(names):
            lines.append(f"# file {i}")
            lines.append(name)
        idx_file.write_text("\n".join(lines) + "\n")


def link_imp_data(run_dir: Path, imp_src: Path) -> None:
    if not imp_src.is_dir():
        raise FileNotFoundError(f"原子数据目录不存在: {imp_src}")
    imp_dst = run_dir / "imp"
    if os.path.lexists(imp_dst):
        if imp_dst.is_symlink() or not imp_dst.is_dir():
            imp_dst.unlink()
        else:
            shutil.rmtree(imp_dst)
    imp_dst.symlink_to(imp_src.resolve())


def plant_work_dir() -> Path:
    """Per-session scratch directory. It is wiped on every RESET.

    DINA_PLANT_WORK_DIR is a parent directory; each forked session gets its own
    run_<pid> below it. DINA_RUN_DIR is deliberately ignored: FusionControl uses
    that name for the training results directory.
    """
    base = os.environ.get("DINA_PLANT_WORK_DIR", "").strip() or "/tmp/dina_plant_work"
    return Path(base) / f"run_{os.getpid()}"


def _section_index(lines: list[str], key: str) -> int:
    for i, line in enumerate(lines):
        parts = line.split()
        if parts and parts[0] == key:
            return i
    raise KeyError(f"dina_data.dat 缺少 {key} 段")


def _scale_table(lines: list[str], key: str, header_lines: int, factor: float) -> None:
    """Scale the value column of a (t, v) table section in place.

    fixed_te: flag, n, rows        -> header_lines = 1 (after the flag)
    fixed_ne: flag, zeff, imp_z, n -> header_lines = 3
    eccd:     n, rows              -> header_lines = 0 (no flag line)
    """
    i = _section_index(lines, key)
    if header_lines > 0:
        flag = int(float(lines[i + 1].split()[0]))
        if flag != 1:
            return
        n_idx = i + 1 + header_lines
    else:
        n_idx = i + 1
    n = int(float(lines[n_idx].split()[0]))
    for k in range(n_idx + 1, n_idx + 1 + n):
        t, v = (float(x) for x in lines[k].split()[:2])
        lines[k] = f"{t:.6e}   {v * factor:.6e}"


def _connect_pf34(lines: list[str], res_ohm: float) -> None:
    """Replace the PF3/PF4 entries of every pfres row with the real resistance."""
    i = _section_index(lines, "n_t")
    n = int(float(lines[i + 1].split()[0]))
    r_turn = float(res_ohm) / float(PF34_TURNS) ** 2
    for k in range(i + 3, i + 3 + n):
        cols = lines[k].split()
        cols[4] = f"{r_turn:.6e}"
        cols[5] = f"{r_turn:.6e}"
        lines[k] = "  ".join(cols)


def apply_dina_overrides(path: Path, overrides: dict | None = None,
                         pf34_connect: bool = False,
                         pf34_res_ohm: float = PF34_RES_OHM_DEFAULT) -> None:
    """Rewrite the session copy of dina_data.dat before dina.init().

    Every section touched here is parsed by dina_standalone_init.f on each init,
    after which read_equil restores only the equilibrium. Supported keys:
    te_scale, ne_scale, eccd_scale (multiply table values), q_threshold (value).
    """
    ov = dict(overrides or {})
    if not ov and not pf34_connect:
        return
    lines = path.read_text().splitlines()
    if "te_scale" in ov:
        _scale_table(lines, "fixed_te", 1, float(ov["te_scale"]))
    if "ne_scale" in ov:
        _scale_table(lines, "fixed_ne", 3, float(ov["ne_scale"]))
    if "eccd_scale" in ov:
        _scale_table(lines, "eccd", 0, float(ov["eccd_scale"]))
    if "q_threshold" in ov:
        i = _section_index(lines, "q_threshold")
        lines[i + 1] = f"{float(ov['q_threshold']):.6e}"
    if pf34_connect:
        _connect_pf34(lines, pf34_res_ohm)
    path.write_text("\n".join(lines) + "\n")


def prepare_run_dir(shot: int, checkpoint_ms: int, variant: str | None = None,
                    dina_overrides: dict | None = None, pf34_connect: bool = False,
                    pf34_res_ohm: float = PF34_RES_OHM_DEFAULT) -> Path:
    paths = shot_paths(shot, checkpoint_ms, variant)
    template = paths["template"]
    ckpt = paths["ckpt"]
    if not template.is_dir():
        raise FileNotFoundError(f"炮 {shot} 模板目录不存在: {template}")
    equil = ckpt / "equil.txt"
    if not equil.is_file():
        raise FileNotFoundError(
            f"炮 {shot} 缺少 {checkpoint_ms} ms 存点: {equil}\n"
            f"先跑: ./run_checkpoint.sh {shot} {checkpoint_ms}"
        )
    work = plant_work_dir()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for name in TEMPLATE_FILES:
        src = template / name
        if src.is_file():
            shutil.copy2(src, work / name)
    apply_dina_overrides(work / "dina_data.dat", dina_overrides,
                         pf34_connect=pf34_connect, pf34_res_ohm=pf34_res_ohm)
    shutil.copy2(equil, work / "equil.txt")
    pid_src = ckpt / "vs_pid_state.json"
    if pid_src.is_file():
        shutil.copy2(pid_src, work / "vs_pid_state.json")
    link_green_files(work, paths["green"])
    link_imp_data(work, paths["imp"])
    return work


def _new_dina(lib_path, suppress_output: bool = True):
    from dina_core import DinaCore
    return DinaCore(str(lib_path), suppress_output=suppress_output)


def load_vs_pid_controller(shot: int, checkpoint_ms: int, variant: str | None = None):
    sys.path.insert(0, str(CORE_DIR if _plant_root() is None
                           else _plant_root() / "python" / "core"))
    from controller import ZeroController, VSPIDController, load_vs_pid_state

    base = ZeroController(num_pf_coils=N_PF)
    cfg_path = shot_paths(shot, checkpoint_ms, variant)["config"]
    controller = None
    if cfg_path.is_file():
        try:
            from run_config import load_config
            cfg = load_config(cfg_path)
            controller = VSPIDController.from_config(
                base, cfg.vertical_control.vs_pid)
        except Exception as exc:
            print(f"[plant] vs_pid yaml 回落到默认: {exc}", flush=True)
    if controller is None:
        controller = VSPIDController(base_controller=base, num_pf_coils=N_PF)
    pid_path = Path.cwd() / "vs_pid_state.json"
    if pid_path.is_file():
        load_vs_pid_state(controller, pid_path)
        print(f"[plant] VS PID 状态 ← {pid_path}", flush=True)
    else:
        print("[plant][WARN] 无 vs_pid_state.json，VS PID 从零状态开始", flush=True)
    return controller


def state_to_obs(state: dict, vs_v: float = 0.0, failure: bool = False,
                 error: str | None = None) -> dict:
    pf = np.asarray(state.get("pf_currents_A", np.zeros(12)), dtype=float).ravel()
    if pf.size < 12:
        pf = np.pad(pf, (0, 12 - pf.size))
    obs = {
        "Ip": float(state.get("ip_A", 0.0)),
        "Rmin": float(state.get("xleft_m", 0.0)),
        "Rmax": float(state.get("xright_m", 0.0)),
        "kappa": float(state.get("elong", 0.0)),
        "R": float(state.get("rmag_m", 0.0)),
        "Z": float(state.get("zmag_m", 0.0)),
        "time_ms": float(state.get("time_ms", 0.0)),
        "I_PF": [float(x) for x in pf[:12]],
        "VS_V": float(vs_v),
        "failure": bool(failure),
    }
    if error:
        obs["error"] = error
    return obs


class PlantSession:
    def __init__(self, checkpoint_ms: int, suppress_output: bool = True):
        self.checkpoint_ms = checkpoint_ms
        self.suppress_output = suppress_output
        self.dina = None
        self.controller = None
        self.state: dict | None = None
        self.shot: int | None = None
        self.reset_done = False
        self.last_vs = 0.0
        self.checkpoint_ms_active = int(checkpoint_ms)

    def reset(self, shot: int, checkpoint_ms: int | None = None,
              variant: str | None = None, vs_pid_scale: dict | None = None,
              dina_overrides: dict | None = None, pf34_connect: bool = False,
              pf34_res_ohm: float | None = None) -> dict:
        if self.reset_done:
            raise RuntimeError(
                "同一连接不能二次 RESET；客户端需重连后再 RESET")
        if shot not in SUPPORTED_SHOTS:
            raise ValueError(f"不支持的炮号 {shot}，可选 {SUPPORTED_SHOTS}")
        ckpt_ms = int(checkpoint_ms or self.checkpoint_ms)
        self.checkpoint_ms_active = ckpt_ms
        work = prepare_run_dir(
            shot, ckpt_ms, variant, dina_overrides=dina_overrides,
            pf34_connect=bool(pf34_connect),
            pf34_res_ohm=PF34_RES_OHM_DEFAULT if pf34_res_ohm is None else float(pf34_res_ohm))
        os.chdir(work)
        sys.path.insert(0, str(CORE_DIR if _plant_root() is None
                               else _plant_root() / "python" / "core"))
        paths = shot_paths(shot, ckpt_ms, variant)
        self.dina = _new_dina(paths["lib"], suppress_output=self.suppress_output)
        self.dina.set_ramp_resume(1)
        self.dina.init()
        self.controller = load_vs_pid_controller(shot, ckpt_ms, variant)
        for key, mult in (vs_pid_scale or {}).items():
            if key in ("kp", "ki", "kd"):
                setattr(self.controller, key, getattr(self.controller, key) * float(mult))
        self.shot = shot
        self.reset_done = True
        return self._advance(np.zeros(N_DRIVE, dtype=float))

    def step(self, voltages11: np.ndarray) -> dict:
        if not self.reset_done or self.dina is None:
            raise RuntimeError("STEP 之前必须先 RESET")
        return self._advance(np.asarray(voltages11, dtype=float).ravel())

    def _advance(self, voltages11: np.ndarray) -> dict:
        if voltages11.size != N_DRIVE:
            raise ValueError(f"动作必须是 {N_DRIVE} 路电压，得到 {voltages11.size}")
        pf_v = np.zeros(N_PF, dtype=np.float64)
        target = {"z_ref_m": 0.0}
        pid_state = self.state if self.state is not None else {
            "time_ms": float(self.checkpoint_ms_active),
            "zmag_m": 0.0,
        }
        pf_v = self.controller.get_voltages(pid_state, target)
        pf_v[:N_DRIVE] = voltages11[:N_DRIVE]
        self.last_vs = float(pf_v[11]) if len(pf_v) > 11 else 0.0
        try:
            self.state = self.dina.step(
                tpl_target=0.0,
                tt_dw=0.0,
                pf_voltages=pf_v,
                curr_drive_mask=np.zeros(N_PF, dtype=np.float64),
            )
        except Exception as exc:
            last = self.state or {}
            return state_to_obs(last, self.last_vs, failure=True, error=str(exc))
        return state_to_obs(self.state, self.last_vs, failure=False)


def _read_line(conn: socket.socket) -> str:
    buf = b""
    while True:
        chunk = conn.recv(1)
        if chunk == b"":
            raise ConnectionError("client closed")
        if chunk == b"\n":
            break
        buf += chunk
    return buf.decode("utf-8", errors="replace").rstrip("\r")


def _send_line(conn: socket.socket, text: str) -> None:
    conn.sendall((text + "\n").encode("utf-8"))


def handle_session(conn: socket.socket, checkpoint_ms: int, suppress_output: bool) -> None:
    session = PlantSession(checkpoint_ms, suppress_output=suppress_output)
    while True:
        cmd = _read_line(conn).strip().upper()
        if cmd == "INIT":
            _read_line(conn)  # JSON payload, ignored except for handshake
            _send_line(conn, "INIT_OK")
        elif cmd == "RESET":
            raw = _read_line(conn)
            try:
                params = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                params = {}
            shot = int(params.get("shot", DEFAULT_SHOT))
            try:
                obs = session.reset(
                    shot,
                    checkpoint_ms=params.get("checkpoint_ms"),
                    variant=params.get("variant"),
                    vs_pid_scale=params.get("vs_pid_scale"),
                    dina_overrides=params.get("dina_overrides"),
                    pf34_connect=bool(params.get("pf34_connect", False)),
                    pf34_res_ohm=params.get("pf34_res_ohm"),
                )
                _send_line(conn, json.dumps(obs))
            except Exception as exc:
                traceback.print_exc()
                _send_line(conn, json.dumps({
                    "Ip": 0.0, "Rmin": 0.0, "Rmax": 0.0, "kappa": 0.0,
                    "R": 0.0, "Z": 0.0, "time_ms": 0.0, "I_PF": [0.0] * 12,
                    "VS_V": 0.0, "failure": True, "error": str(exc),
                }))
        elif cmd == "STEP":
            raw = _read_line(conn)
            action = np.fromstring(raw, sep=" ", dtype=float)
            try:
                obs = session.step(action)
                _send_line(conn, json.dumps(obs))
            except Exception as exc:
                traceback.print_exc()
                _send_line(conn, json.dumps({
                    "Ip": 0.0, "Rmin": 0.0, "Rmax": 0.0, "kappa": 0.0,
                    "R": 0.0, "Z": 0.0, "time_ms": 0.0, "I_PF": [0.0] * 12,
                    "VS_V": 0.0, "failure": True, "error": str(exc),
                }))
        elif cmd == "EXIT":
            _send_line(conn, "EXIT_OK")
            return
        else:
            _send_line(conn, json.dumps({"failure": True, "error": f"unknown {cmd}"}))


def _reap_children(*_args) -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def serve(host: str, port: int, checkpoint_ms: int, suppress_output: bool) -> None:
    signal.signal(signal.SIGCHLD, _reap_children)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(16)
    print(f"[plant] listening {host}:{port} checkpoint={checkpoint_ms} ms", flush=True)
    while True:
        conn, addr = sock.accept()
        print(f"[plant] accept {addr}", flush=True)
        pid = os.fork()
        if pid == 0:
            sock.close()
            try:
                handle_session(conn, checkpoint_ms, suppress_output)
            except ConnectionError:
                pass
            except Exception:
                traceback.print_exc()
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                os._exit(0)
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("DINA_PORT", "5558")))
    ap.add_argument("--checkpoint-ms", type=int,
                    default=int(os.environ.get("DINA_CHECKPOINT_MS",
                                               str(DEFAULT_CHECKPOINT_MS))))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    serve(args.host, args.port, args.checkpoint_ms, suppress_output=not args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
