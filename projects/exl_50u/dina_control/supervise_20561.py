"""Read-only supervisor for the 20561 round-19 run.

Every 30 minutes it checks that training is alive and that progress is moving,
then appends one line to ``<root>/monitor.log``. It never restarts training,
never edits a checkpoint, and never writes STOP. Mail goes out through the
FusionControl ``notify`` branch in ``/home/nkuai/data/workarea/fc-notify-20561``.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DEFAULT = Path("/home/nkuai/data/workarea/dina-20561-r20-results")
NOTIFY_REPO = Path("/home/nkuai/data/workarea/fc-notify-20561")
NOTIFY_REMOTE = "git@github.com:meng-wiki/FusionControl.git"
TRAIN_SESSION = "dina-20561-r20-train"
EVAL_SESSION = "dina-20561-r20-eval"
RUN_TAG = "p20561r20"
# Section 9 of the round-11 plan. These are read-only notes, not stop rules.
FAIL_JUMP = 0.20
COIL_LIMIT = 0.10
START_GAP = 0.25
FIRST_FULL_BY = 260_000
BEST_E4_AT = 300_000
BEST_E4_LIMIT = 0.035
RMAX_BIAS_AFTER = 300
RMAX_BIAS_LIMIT = -15.0
KAPPA_BIAS_LIMIT = 0.03
SCHEDULE_END = 280_000
LR_HOLD = 3.0e-4
FAST_STARTS = (660, 680, 700, 720, 740)
FAST_WIDTH = 5
ZH_FIGURES = (
    "01_reward.png", "02_entropy.png", "03_kl.png", "04_value_loss.png",
    "05_disruption.png", "06_rel_error_train.png", "07_rel_error_val.png",
    "08_schedule.png", "09_survival.png", "10_flat_bias.png", "11_ext1200.png",
    "12_pf3.png", "13_start_mismatch.png", "14_caps_gain.png",
)
# Round-13 watch notes. They do not stop training.
Z_IP_RAIL = 4.99
# Round-14 watch lines from section 9. Kept for the unit test; the live
# supervisor uses the round-15 lines below. Neither writes STOP.
# Round-15 watch lines from section 8. Kept for the unit test. The live
# supervisor uses the round-16 lines below. Neither writes STOP.
# Round-16 watch lines from section 9. Kept for the unit test. The live
# supervisor uses the round-17 lines below. Neither writes STOP.
# Round-17 watch lines. Alerts only. A 1200 ms death is recorded and does
# not stop training. E1 is not relaxed. From step 460,800 the learning rate
# is 3e-5.
R0_BIAS_FROM = 120_000
R0_BIAS_LIMIT_MM = 15.0
R16_BEST_E4 = 0.0347
R17_BEST_E4 = 0.025598194714072157
R17_BEST_E4_FINAL = 0.025442
LR_DROP_VALUE = 3.0e-5
BEST_E4_R15 = 0.036
CS_RAMP_LO = -430.0
CS_RAMP_HI = -380.0
FAST_FULL_FROM = 100_000
IP_BIAS_FROM = 120_000
FAIL_JUMP_UNTIL = 200_000
RMIN_REL_LIMIT = 0.045
RMAX_REL_LIMIT = 0.045
IP_REL_LIMIT = 0.035
KAPPA_REL_LIMIT = 0.030
RMIN_FLAT_BIAS_MM = 12.0
RMAX_RAMP_MAE_MM = 70.0
IP_BIAS_LIMIT = 15.0
START_GAP_R13 = 0.15
POLL_S = 1800
STALE_PROGRESS_S = 30 * 60
STOP_MAIL_WAIT_S = 90 * 60
FIGURES = ("val_score.png", "kl.png", "entropy.png", "coil_near_limit.png", "voltage_step_val.png")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _num(row: dict, key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return float("nan")


def _mean(rows: list[dict], key: str) -> float:
    values = [value for value in (_num(row, key) for row in rows) if value == value]
    return sum(values) / len(values) if values else float("nan")


def _fmt(value: float, digits: int = 4) -> str:
    if value != value:
        return "nan"
    return f"{value:.{digits}g}"


def _session_alive(name: str) -> bool:
    return subprocess.call(
        ["tmux", "has-session", "-t", name],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) == 0


def _train_pids() -> list[int]:
    try:
        out = subprocess.check_output(["pgrep", "-f", f"run-tag {RUN_TAG}"], text=True)
    except subprocess.CalledProcessError:
        return []
    pids = []
    for line in out.split():
        try:
            pids.append(int(line))
        except ValueError:
            continue
    return pids


def _run_dir(root: Path) -> Path | None:
    pointer = root / "run_dir.txt"
    if not pointer.is_file():
        return None
    text = pointer.read_text(encoding="utf-8").strip()
    return Path(text) if text else None


def _progress(run_dir: Path) -> Path | None:
    direct = run_dir / "checkpoints" / "tune" / "trial-0" / "progress.csv"
    if direct.is_file():
        return direct
    found = sorted(run_dir.rglob("progress.csv"))
    return found[-1] if found else None


def _tail_text(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(data[-lines:])


def _load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"sent": []}


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _ensure_notify() -> None:
    if (NOTIFY_REPO / ".git").is_dir():
        return
    NOTIFY_REPO.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["git", "clone", "--branch", "notify", "--single-branch", NOTIFY_REMOTE, str(NOTIFY_REPO)],
    )


def send_mail(kind: str, body: str, state: dict, state_path: Path) -> None:
    sent = set(state.get("sent") or [])
    if kind in sent:
        return
    _ensure_notify()
    subprocess.check_call(["git", "pull", "--ff-only", "origin", "notify"], cwd=NOTIFY_REPO)
    note = NOTIFY_REPO / "notify" / "latest.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(body.rstrip() + "\n", encoding="utf-8")
    subprocess.check_call(["git", "add", "notify/latest.md"], cwd=NOTIFY_REPO)
    title = f"20561 方案第 20 轮：{kind}"
    first = next((line.strip() for line in body.splitlines() if line.strip()), kind)
    subprocess.check_call(
        ["git", "-c", "user.name=Cursor Agent", "-c", "user.email=cursoragent@cursor.com",
         "commit", "-m", title, "-m", first],
        cwd=NOTIFY_REPO,
    )
    subprocess.check_call(["git", "push", "origin", "notify"], cwd=NOTIFY_REPO)
    sent.add(kind)
    state["sent"] = sorted(sent)
    _save_state(state_path, state)


def _kappa_gap(run_dir: Path | None) -> float:
    """14795 flat κ bias minus the training-shot control, same sign as the plan."""
    if run_dir is None:
        return float("nan")
    val = _read_csv(run_dir / "eval_node" / "val_history.csv")
    train = _read_csv(run_dir / "eval_node" / "val_history_train_shot.csv")
    if not val or not train:
        return float("nan")
    return _num(val[-1], "bias_kappa_flat") - _num(train[-1], "bias_kappa_flat")


def _decay_start(run_dir: Path | None) -> float:
    if run_dir is None:
        return float("nan")
    path = run_dir / "schedule.json"
    if not path.is_file():
        path = run_dir / "curriculum.json"
    if not path.is_file():
        return float("nan")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return float("nan")
    raw = payload.get("lr_decay_start")
    if raw not in (None, ""):
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    return float("nan")


def _l2_start_steps(run_dir: Path | None) -> float:
    if run_dir is None:
        return float("nan")
    path = run_dir / "curriculum.json"
    if not path.is_file():
        return float("nan")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return float("nan")
    raw = payload.get("s2_steps")
    if raw not in (None, ""):
        try:
            return float(raw)
        except (TypeError, ValueError):
            pass
    history = ((payload.get("gated") or {}).get("history") or [])
    total = 0
    for item in history:
        try:
            total += int(item.get("steps_at_previous_level") or 0)
            level = float(item.get("level") or 0.0)
        except (TypeError, ValueError):
            continue
        if level >= 1.0 - 1e-9:
            return float(total)
    return float("nan")


def _worker_restarts(run_dir: Path | None) -> float:
    if run_dir is None:
        return float("nan")
    progress = _progress(run_dir)
    rows = _read_csv(progress) if progress else []
    if not rows:
        return float("nan")
    return _num(rows[-1], "num_remote_worker_restarts")


def _snapshot(root: Path, run_dir: Path | None) -> dict:
    diag_rows = _read_csv(run_dir / "diag.csv") if run_dir else []
    recent = diag_rows[-20:]
    last = diag_rows[-1] if diag_rows else {}
    history = _read_csv(run_dir / "eval_node" / "val_history.csv") if run_dir else []
    latest = history[-1] if history else {}
    best_e, best_iter = float("nan"), ""
    for row in history:
        value = _num(row, "best_e4")
        if value == value:
            best_e, best_iter = value, row.get("best_iteration", "")
    peaks = [_num(last, f"ipf_peak_{index}") for index in range(11)] if last else []
    finite_peaks = [value for value in peaks if value == value]
    return {
        "iteration": last.get("iteration", ""),
        "env_steps": last.get("env_steps", ""),
        "level": last.get("curriculum_level", ""),
        "return": _mean(recent, "return_mean"),
        "kl": _mean(recent, "kl"),
        "kl_coeff": _mean(recent, "cur_kl_coeff"),
        "entropy": _mean(recent, "entropy"),
        "action_std": [_mean(recent, f"action_std_{index}") for index in range(6)],
        "disrupt": _mean(recent, "disrupt_rate"),
        "plant_error": _mean(recent, "plant_error_rate"),
        "int_abs_ip": _mean(recent, "int_abs_mean_ip"),
        "int_active_ip": _mean(recent, "int_active_frac_ip"),
        "int_cap_ip": _mean(recent, "int_cap_frac_ip"),
        "int_abs_rmin": _mean(recent, "int_abs_mean_rmin"),
        "bias_gate_frac": _mean(recent, "bias_gate_frac"),
        "bias_first_open_ms": _mean(recent, "bias_first_open_ms"),
        "early": _mean(recent, "early_disrupt_rate"),
        "lr": _mean(recent, "lr"),
        "coil": _mean(recent, "coil_limit_rate"),
        "err_ip": _mean(recent, "err_ip"),
        "err_rmin": _mean(recent, "err_rmin"),
        "err_rmax": _mean(recent, "err_rmax"),
        "err_kappa": _mean(recent, "err_kappa"),
        "p_dv": _mean(recent, "p_dv"),
        "nonfinite": _mean(recent, "nonfinite_rate"),
        "fail": _mean(recent, "fail_rate"),
        "fail_ramp": _mean(recent, "fail_rate_ramp"),
        "fail_flat": _mean(recent, "fail_rate_flat"),
        "fail_down": _mean(recent, "fail_rate_down"),
        "p_coil": _mean(recent, "p_coil"),
        "max_peak": max(finite_peaks) if finite_peaks else float("nan"),
        "fast_iter": latest.get("iteration", ""),
        "e4": latest.get("e4", ""),
        "e3": latest.get("e3_700_720_740", ""),
        "e2": latest.get("e2_700_740", ""),
        "fail_660": _mean(recent, "fail_rate_start_660"),
        "fail_ms_660": _num(last, "fail_ms_p50_start_660") if last else float("nan"),
        "kappa_gap": _kappa_gap(run_dir),
        "fast_rel": [latest.get(key, "") for key in ("rel_ip", "rel_rmin", "rel_rmax", "rel_kappa")],
        "fast_alive": latest.get("n_alive", ""),
        "fast_plant_error": latest.get("n_plant_error", ""),
        "fast_bias_ip": latest.get("bias_ip_flat_kA", ""),
        "fast_z_ip": latest.get("z_ip", ""),
        "start_gap": _start_gap_value(diag_rows),
        "fast_pdv": latest.get("p_dv", ""),
        "best_e4": best_e,
        "best_iteration": best_iter,
        "e1": latest.get("e1_streak", ""),
        "recent": recent,
        "entropy0": _num(diag_rows[0], "entropy") if diag_rows else float("nan"),
        "steps_f": _num(last, "env_steps") if last else float("nan"),
        "level_f": _num(last, "curriculum_level") if last else float("nan"),
        "temporal": _num(last, "smooth_temporal_penalty") if last else float("nan"),
        "temporal_raw": _num(last, "smooth_temporal_raw") if last else float("nan"),
        "temporal_active": _num(last, "smooth_temporal_active_frac") if last else float("nan"),
        "cs_x": [latest.get(f"cs_x_{start}", "") for start in FAST_STARTS],
        "diag_rows": diag_rows,
        "fast_steps": _num(latest, "env_steps") if latest else float("nan"),
        "fast_rel_ip": _num(latest, "rel_ip") if latest else float("nan"),
        "fast_rel_kappa": _num(latest, "rel_kappa") if latest else float("nan"),
        "fast_pdv_f": _num(latest, "p_dv") if latest else float("nan"),
        "fast_kappa_flat": [
            latest.get(f"kappa_flat_{start}", "") for start in FAST_STARTS
        ],
        "rel_flat_kappa": [
            _num(last, f"rel_flat_{start}_kappa") if last else float("nan")
            for start in FAST_STARTS
        ],
        "decay_start": _decay_start(run_dir),
        "l2_steps": _l2_start_steps(run_dir),
        "restarts": _worker_restarts(run_dir),
        "off_cs": _mean(recent, "start_offset_abs_cs"),
        "off_pf": _mean(recent, "start_offset_abs_pf12"),
        "off_lo": _mean(recent, "fail_rate_off_lo"),
        "off_hi": _mean(recent, "fail_rate_off_hi"),
        "train_alive": _train_shot_alive(run_dir),
        "origin_note": _origin_note(run_dir),
        "gate_fail": _num(last, "lr_decay_gate_fail") if last else float("nan"),
        "fail_ms_p50": _num(last, "fail_ms_p50") if last else float("nan"),
        "val_fail_span": _latest_fail_span(run_dir, "val.csv"),
        "train_fail_span": _latest_fail_span(run_dir, "val_train_shot.csv"),
    }


def _anomaly(snap: dict) -> str:
    recent = snap["recent"]
    notes = []
    if len(recent) >= 20 and all(_num(row, "kl") > 0.03 for row in recent[-20:]):
        notes.append("KL 连续 20 轮 > 0.03")
    entropy = _num(recent[-1], "entropy") if recent else float("nan")
    if entropy == entropy and snap["entropy0"] == snap["entropy0"] and entropy < snap["entropy0"] - 4:
        notes.append("熵比开训时低了 4 以上")
    if len(recent) >= 20 and all(_num(row, "coil_limit_rate") > 0.05 for row in recent[-20:]):
        notes.append("线圈超限终止率连续 20 轮 > 5%")
    if len(recent) >= 20 and all(_num(row, "p_dv") > 20 for row in recent[-20:]):
        notes.append("P_ΔV 连续 20 轮 > 20")
    if len(recent) >= 20 and all(_num(row, "nonfinite_rate") > 0.01 for row in recent[-20:]):
        notes.append("nonfinite_rate 连续 20 轮 > 0.01")
    alive = snap["fast_alive"]
    try:
        if alive != "" and int(float(alive)) <= 2:
            notes.append("最新快验至少 2 条没跑到终点")
    except (TypeError, ValueError):
        pass
    return "；".join(notes)


def _iter_of(row: dict) -> int | None:
    try:
        return int(float(row.get("iteration")))
    except (TypeError, ValueError):
        return None


def _promotion_fail(run_dir: Path | None) -> list[dict]:
    if run_dir is None:
        return []
    path = run_dir / "curriculum.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    history = (payload.get("gated") or {}).get("history") or []
    return [item for item in history if isinstance(item, dict)]


def _level_entry_steps(run_dir: Path | None, level: float) -> float:
    """Environment steps spent before the curriculum first reached ``level``."""
    total = 0.0
    for item in _promotion_fail(run_dir):
        try:
            total += float(item.get("steps_at_previous_level") or 0.0)
            got = float(item.get("level") or 0.0)
        except (TypeError, ValueError):
            continue
        if got + 1e-9 >= float(level):
            return total
    return float("nan")


def _rows_between(rows: list[dict], lo: int, hi: int) -> list[dict]:
    return [row for row in rows if lo <= (_iter_of(row) or -1) <= hi]


def _window_change(diag_rows: list[dict], last_iter: int | None) -> tuple[float, float]:
    """Change of the 20-iter means across the 120-iter window ending at last_iter."""
    if last_iter is None:
        return float("nan"), float("nan")
    first = _rows_between(diag_rows, last_iter - 119, last_iter - 100)
    last = _rows_between(diag_rows, last_iter - 19, last_iter)
    if len(first) < 10 or len(last) < 10:
        return float("nan"), float("nan")
    fail0, fail1 = _mean(first, "fail_rate"), _mean(last, "fail_rate")
    ret0, ret1 = _mean(first, "return_mean"), _mean(last, "return_mean")
    fail_delta = fail1 - fail0 if fail0 == fail0 and fail1 == fail1 else float("nan")
    if ret0 == ret0 and ret1 == ret1 and ret0 != 0.0:
        ret_delta = (ret1 - ret0) / abs(ret0)
    else:
        ret_delta = float("nan")
    return fail_delta, ret_delta


def _fast_rows(run_dir: Path | None) -> list[dict]:
    if run_dir is None:
        return []
    return _read_csv(run_dir / "eval_node" / "val_history.csv")


def _train_shot_rows(run_dir: Path | None) -> list[dict]:
    if run_dir is None:
        return []
    return _read_csv(run_dir / "eval_node" / "val_history_train_shot.csv")


def _train_shot_alive(run_dir: Path | None, iteration: int | None = None) -> str:
    rows = _train_shot_rows(run_dir)
    if not rows:
        return ""
    chosen = rows[-1]
    if iteration is not None:
        for row in rows:
            if _iter_of(row) == int(iteration):
                chosen = row
                break
    alive = chosen.get("n_alive", "")
    total = chosen.get("n_total", "") or str(FAST_WIDTH)
    which = chosen.get("iteration", "")
    return f"{which}:{alive}/{total}"


def _origin_note(run_dir: Path | None) -> str:
    if run_dir is None:
        return ""
    node = run_dir / "eval_node"
    if not node.is_dir():
        return ""
    latest = None
    latest_iter = -1
    for summary_path in node.glob("*/summary.json"):
        val = summary_path.parent / "val.csv"
        if not val.is_file():
            continue
        try:
            iteration = int(float(json.loads(summary_path.read_text(encoding="utf-8")).get("iteration")))
        except (OSError, ValueError, TypeError):
            continue
        if iteration >= latest_iter:
            latest_iter = iteration
            latest = val
    if latest is None:
        return ""
    rows = _read_csv(latest)
    if not rows:
        return ""
    bad = [row for row in rows if str(row.get("origin_shot", "")).split(".", 1)[0] != "14488"]
    if bad:
        return f"第 {latest_iter} 轮快验 origin_shot 不是 14488"
    return ""


def plateau_status(run_dir: Path | None, diag_rows: list[dict] | None = None) -> str:
    """Kept so older callers do not break. Round 8 does not score a plateau."""
    return ""


def _survived_row(row: dict) -> bool:
    try:
        return int(float(row.get("survive_full") or 0)) == 1
    except (TypeError, ValueError):
        return False


def _fail_span(rows: list[dict]) -> str:
    """Failure-time range for one fast-eval batch. Alive batches say so."""
    if not rows:
        return ""
    alive = 0
    times = []
    for row in rows:
        if _survived_row(row):
            alive += 1
            continue
        try:
            ms = float(row.get("disrupt_ms"))
        except (TypeError, ValueError):
            ms = float("nan")
        if ms == ms:
            times.append(ms)
    if alive == len(rows):
        return f"活满 {alive}/{len(rows)}"
    if not times:
        return f"失败时刻缺失，存活 {alive}/{len(rows)}"
    lo, hi = min(times), max(times)
    if abs(lo - hi) < 0.05:
        clock = f"{lo:.0f} ms"
    else:
        clock = f"{lo:.0f}–{hi:.0f} ms"
    return f"{clock}，存活 {alive}/{len(rows)}"


def _start_fail_line(run_dir: Path | None) -> str:
    """Per-start failure time from the latest 14795 fast eval."""
    rows = _fast_rows(run_dir)
    if not rows:
        return "还没有"
    latest = rows[-1]
    bits = []
    for start in FAST_STARTS:
        failed = _num(latest, f"n_fail_{start}")
        when = _num(latest, f"fail_ms_{start}")
        if failed == failed and failed <= 0:
            bits.append(f"{start} 活满")
        elif when == when:
            bits.append(f"{start} {when:.0f} ms")
        else:
            bits.append(f"{start} 未知")
    return "，".join(bits)


def _latest_eval_dir(run_dir: Path | None) -> Path | None:
    if run_dir is None:
        return None
    history = _read_csv(run_dir / "eval_node" / "val_history.csv")
    if not history:
        return None
    name = Path(str(history[-1].get("checkpoint") or "")).name
    if not name:
        return None
    path = run_dir / "eval_node" / name
    return path if path.is_dir() else None


def _latest_fail_span(run_dir: Path | None, filename: str) -> str:
    folder = _latest_eval_dir(run_dir)
    if folder is None:
        return ""
    return _fail_span(_read_csv(folder / filename))


def _row_segment(row: dict) -> str:
    segment = str(row.get("fail_segment") or "")
    if segment:
        return segment
    try:
        ms = float(row.get("disrupt_ms"))
    except (TypeError, ValueError):
        return ""
    if ms != ms:
        return ""
    if ms < 800.0:
        return "爬升"
    if ms < 1100.0:
        return "平顶"
    return "降段"


def _ext_rows(run_dir: Path | None) -> list[dict]:
    if run_dir is None:
        return []
    return _read_csv(run_dir / "eval_node" / "val_history_ext1200.csv")


def _fast_fail_events(run_dir: Path | None) -> list[dict]:
    """One record per fast eval, from the 1200 ms diagnostic curve only."""
    grouped: dict[int, dict] = {}
    for row in _ext_rows(run_dir):
        try:
            iteration = int(float(row.get("iteration")))
            env_steps = float(row.get("env_steps"))
        except (TypeError, ValueError):
            continue
        item = grouped.setdefault(iteration, {
            "iteration": iteration, "env_steps": env_steps, "down": False,
        })
        try:
            alive = int(float(row.get("alive_1200") or 0)) == 1
        except (TypeError, ValueError):
            alive = False
        if alive:
            continue
        if str(row.get("fail_segment") or "") == "降段":
            item["down"] = True
    events = list(grouped.values())
    events.sort(key=lambda item: item["iteration"])
    return events


def _down_burst(run_dir: Path | None) -> str:
    """Diagnostic note: two successive post-200k ext curves that die in the ramp-down.

    This reads only ``val_history_ext1200.csv``. It does not stop training.
    """
    late = [item for item in _fast_fail_events(run_dir) if item["env_steps"] >= 200_000]
    run = 0
    hit = None
    for item in late:
        run = run + 1 if item["down"] else 0
        if run >= 2:
            hit = item
    if hit is None:
        return ""
    return f"诊断：20 万步后 1200 ms 曲线连续出现降段失败（最近第 {hit['iteration']} 轮）"


def _e3_detail(run_dir: Path | None) -> str:
    """Failed fast-eval rows from the latest checkpoint: start, time, gate, means, integrals."""
    if run_dir is None:
        return ""
    node = run_dir / "eval_node"
    if not node.is_dir():
        return ""
    latest = None
    latest_iter = -1
    for summary_path in node.glob("*/summary.json"):
        val = summary_path.parent / "val.csv"
        if not val.is_file():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            iteration = int(float(summary.get("iteration")))
        except (OSError, ValueError, TypeError):
            continue
        if iteration >= latest_iter:
            latest_iter = iteration
            latest = val
    if latest is None:
        return ""
    val_rows = _read_csv(latest)
    train_rows = _read_csv(latest.parent / "val_train_shot.csv")

    def _lines(rows, shot: str) -> list[str]:
        found = []
        for row in rows:
            if _survived_row(row):
                continue
            kind = str(row.get("fail_kind") or "")
            if not kind:
                reason = str(row.get("failure_reason") or "")
                if reason.startswith("coil_limit"):
                    kind = "线圈超限:" + reason.split(":", 1)[-1]
                elif reason == "plant_error":
                    kind = "plant_error"
                else:
                    kind = "破裂"
            found.append(
                f"{shot} 失败种子 {row.get('eval_seed', '')}，起点 {row.get('start_ms', '')}，"
                f"{_row_segment(row) or '未知段'}，{kind} {row.get('disrupt_ms', '')} ms，"
                f"门 G={row.get('disrupt_bias_gate', '')}，m={row.get('disrupt_bias_m', '')}，"
                f"z=({row.get('z_ip', '')},{row.get('z_rmin', '')},{row.get('z_rmax', '')})"
            )
        return found

    lines = _lines(val_rows, "14795")
    train_lines = _lines(train_rows, "14488")
    control = _train_shot_alive(run_dir, latest_iter if latest_iter >= 0 else None)
    head = "\n".join([
        f"E3 时 14488 对照存活：{control or '还没有'}",
        f"E3 时 14795 失败时刻：{_fail_span(val_rows) or '还没有'}",
        f"E3 时 14488 对照失败时刻：{_fail_span(train_rows) or '还没有'}",
    ])
    parts = [head]
    if lines:
        parts.append("E3 失败回合：\n" + "\n".join(lines))
    if train_lines:
        parts.append("E3 14488 对照失败回合：\n" + "\n".join(train_lines))
    return "\n".join(parts)


def _late_entry(run_dir: Path | None, steps: float, level: float, limit: int, name: str) -> str:
    entered = _level_entry_steps(run_dir, level)
    if entered == entered and entered > limit:
        return f"进 {name} 用了 {entered:.0f} 步 > {limit}"
    if entered != entered and steps == steps and steps > limit:
        return f"已过 {limit} 步还没进 {name}"
    return ""


def _l15_rise(diag: list[dict], run_dir: Path | None) -> str:
    """Fail-rate rise inside L1.5 before D + 120,000 steps. A round-10 note."""
    origin = _decay_start(run_dir)
    rows = []
    for row in diag:
        if abs(_num(row, "curriculum_level") - 0.75) > 1e-6:
            continue
        if origin == origin and _num(row, "env_steps") > origin + 120_000:
            continue
        rows.append(row)
    if len(rows) < 20:
        return ""
    means = []
    for index in range(19, len(rows)):
        means.append(_mean(rows[index - 19:index + 1], "fail_rate"))
    finite = [value for value in means if value == value]
    if not finite:
        return ""
    latest, lowest = finite[-1], min(finite)
    if latest - lowest > L15_FAIL_RISE:
        return (f"L1.5 在 D+12 万步内未存活率 20 轮均值 {latest:.3f} 比本级最低 {lowest:.3f} "
                f"高出 {latest - lowest:.3f}")
    return ""


def _l1_entry_fail(run_dir: Path | None, diag: list[dict]) -> str:
    """Unfinished rate over the 20 iterations that first reach L1 + 60,000 steps."""
    entry = _level_entry_steps(run_dir, 0.5)
    if entry != entry or not diag:
        return ""
    mark = entry + L1_FAIL_AFTER
    if _num(diag[-1], "env_steps") < mark:
        return ""
    crossed = [row for row in diag if _num(row, "env_steps") >= mark]
    end = _iter_of(crossed[0]) if crossed else None
    if end is None:
        return ""
    window = _rows_between(diag, end - 19, end)
    fail = _mean(window, "fail_rate")
    if fail == fail and fail > L1_FAIL_LIMIT:
        return f"L1 进门 6 万步时未存活率 {fail:.3f} > {L1_FAIL_LIMIT}"
    return ""


def _lr_notes(diag: list[dict], run_dir: Path | None) -> list[str]:
    notes = []
    origin = _decay_start(run_dir)
    if origin != origin:
        if len(diag) >= 5:
            lr = _mean(diag[-20:], "lr")
            if lr == lr and abs(lr - LR_HOLD) > 1.5e-5:
                notes.append(f"D 未定，学习率 {lr:.3e} 不是 3e-4")
        return notes
    before = [row for row in diag if _num(row, "env_steps") < origin]
    if len(before) >= 5:
        lr = _mean(before[-20:], "lr")
        if lr == lr and abs(lr - LR_HOLD) > 1.5e-5:
            notes.append(f"D 之前学习率 {lr:.3e} 不是 3e-4")
    from .default_ray import LR_MID, budget_of_run, ramp1_steps_for

    after = [row for row in diag if _num(row, "env_steps") >= origin + ramp1_steps_for(budget_of_run(run_dir))]
    if after:
        lr = _num(after[0], "lr")
        if lr == lr and abs(lr - LR_MID) > 2.0e-5:
            notes.append(f"D+12 万步学习率 {lr:.3e} 不是 1e-4")
    return notes


def _first_full(rows: list[dict]) -> dict | None:
    for row in rows:
        if _num(row, "env_steps") < 200_000:
            continue
        try:
            alive = int(float(row.get("n_alive") or 0))
            total = int(float(row.get("n_total") or FAST_WIDTH))
        except (TypeError, ValueError):
            continue
        if alive == FAST_WIDTH and total == FAST_WIDTH:
            return row
    return None


def _fail_jump(diag: list[dict]) -> str:
    """A 20-iteration unfinished-rate rise larger than 0.20 before 100,000 steps."""
    early = [row for row in diag if _num(row, "env_steps") <= 100_000]
    if len(early) < 20:
        return ""
    for index in range(19, len(early)):
        window = early[index - 19:index + 1]
        first = _mean(window[:10], "fail_rate")
        second = _mean(window[10:], "fail_rate")
        if first == first and second == second and second - first > FAIL_JUMP:
            return (f"10 万步内未存活率 20 轮上升 {second - first:.3f} > {FAIL_JUMP}，"
                    f"第 {_iter_of(window[-1])} 轮")
    return ""


def _start_rates(diag: list[dict]) -> list[tuple[int, float]]:
    if len(diag) < 20:
        return []
    window = diag[-20:]
    rates = []
    for start in FAST_STARTS:
        value = _mean(window, f"fail_rate_start_{start}")
        if value == value:
            rates.append((int(start), value))
    return rates


def _start_gap_value(diag: list[dict]) -> float:
    rates = _start_rates(diag)
    if len(rates) < 2:
        return float("nan")
    values = [item[1] for item in rates]
    return max(values) - min(values)


def _start_gap(diag: list[dict]) -> str:
    rates = _start_rates(diag)
    if len(rates) < 2:
        return ""
    low = min(rates, key=lambda item: item[1])
    high = max(rates, key=lambda item: item[1])
    if high[1] - low[1] > START_GAP:
        return (f"起点未存活率 {high[0]} {high[1]:.3f} 比 {low[0]} {low[1]:.3f} "
                f"高 {high[1] - low[1]:.3f} > {START_GAP}")
    return ""


def _ramp_deaths(rows: list[dict]) -> list[str]:
    notes = []
    for row in rows:
        if _num(row, "env_steps") < 200_000:
            continue
        iteration = _iter_of(row)
        for start in (660, 720):
            failed = _num(row, f"n_fail_{start}")
            when = _num(row, f"fail_ms_{start}")
            if failed == failed and failed >= 1 and when == when and when < 800:
                notes.append(f"第 {iteration} 轮起点 {start} 死在爬升段 {when:.0f} ms")
    return notes


def _bias_after_300(rows: list[dict]) -> list[str]:
    late = [row for row in rows if (_iter_of(row) or 0) >= RMAX_BIAS_AFTER]
    if not late:
        return []
    rmax, kappa = [], []
    for row in late:
        for start in FAST_STARTS:
            value = _num(row, f"bias_rmax_flat_{start}")
            if value == value:
                rmax.append(value)
            value = _num(row, f"bias_kappa_flat_{start}")
            if value == value:
                kappa.append(value)
    notes = []
    if rmax and sum(rmax) / len(rmax) < RMAX_BIAS_LIMIT:
        notes.append(f"第 300 轮后平顶 Rmax 偏差均值 {sum(rmax) / len(rmax):.1f} mm < {RMAX_BIAS_LIMIT:.0f} mm")
    if kappa and sum(kappa) / len(kappa) > KAPPA_BIAS_LIMIT:
        notes.append(f"第 300 轮后平顶 κ 偏差均值 {sum(kappa) / len(kappa):.3f} > {KAPPA_BIAS_LIMIT}")
    return notes


def _section6(snap: dict, run_dir: Path | None) -> str:
    """Misses against the round-11 watch table. Empty when nothing applies yet."""
    notes = []
    diag = snap.get("diag_rows") or []
    rows = _fast_rows(run_dir)
    steps = snap["steps_f"]
    jump = _fail_jump(diag)
    if jump:
        notes.append(jump)
    if len(diag) >= 20:
        coil = _mean(diag[-20:], "coil_limit_rate")
        if coil == coil and coil > COIL_LIMIT:
            notes.append(f"最近 20 轮线圈超限率 {coil:.3f} > {COIL_LIMIT}")
    gap = _start_gap(diag)
    if gap:
        notes.append(gap)
    notes.extend(_ramp_deaths(rows))
    first = _first_full(rows)
    if steps == steps and steps >= FIRST_FULL_BY:
        if first is None:
            notes.append("26 万步后还没有第一次 5/5")
        elif _num(first, "env_steps") > FIRST_FULL_BY:
            notes.append(
                f"第一次 5/5 在第 {_iter_of(first)} 轮、{_num(first, 'env_steps'):.0f} 步，晚于 26 万步")
    if steps == steps and steps >= BEST_E4_AT:
        if snap["best_e4"] != snap["best_e4"]:
            notes.append("30 万步后还没有 5/5 的 ē4")
        elif snap["best_e4"] > BEST_E4_LIMIT:
            notes.append(f"30 万步后最好 ē4 {snap['best_e4']:.5f} > {BEST_E4_LIMIT}")
    notes.extend(_bias_after_300(rows))
    if run_dir is not None and (run_dir / "best.json").is_file():
        try:
            payload = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if payload.get("gate_met") is not True:
            notes.append(f"复核 gate_met={payload.get('gate_met')}")
        try:
            pdv = float(payload.get("p_dv"))
        except (TypeError, ValueError):
            pdv = float("nan")
        if pdv == pdv and pdv > 2.0:
            notes.append(f"复核 P_ΔV {pdv:.3f} > 2.0")
        try:
            table_alive = int(payload.get("table_alive"))
            table_total = int(payload.get("table_total"))
        except (TypeError, ValueError):
            table_alive, table_total = -1, -1
        if table_total >= 0 and (table_alive != 9 or table_total != 9):
            notes.append(f"复核表任务 {table_alive}/{table_total}，不是 9/9")
    return "；".join(notes)


def _line(snap: dict, alive: bool, progress_age_s: float | None) -> str:
    std = "/".join(_fmt(value, 3) for value in snap["action_std"])
    return " ".join([
        _now(),
        f"alive={int(alive)}",
        f"progress_age_s={_fmt(progress_age_s if progress_age_s is not None else float('nan'), 0)}",
        f"iter={snap['iteration']}",
        f"steps={snap['env_steps']}",
        f"level={snap['level']}",
        f"return20={_fmt(snap['return'], 3)}",
        f"kl20={_fmt(snap['kl'])}",
        f"kl_coeff20={_fmt(snap['kl_coeff'], 3)}",
        f"entropy20={_fmt(snap['entropy'], 3)}",
        f"std20={std}",
        f"disrupt20={_fmt(snap['disrupt'], 3)}",
        f"plant20={_fmt(snap['plant_error'], 3)}",
        f"int_ip={_fmt(snap['int_abs_ip'], 3)}/{_fmt(snap['int_active_ip'], 3)}/{_fmt(snap['int_cap_ip'], 3)}",
        f"int_rmin={_fmt(snap['int_abs_rmin'], 3)}",
        f"bias_gate={_fmt(snap['bias_gate_frac'], 3)}",
        f"bias_open_ms={_fmt(snap['bias_first_open_ms'], 0)}",
        f"lr20={_fmt(snap['lr'], 6)}",
        f"early20={_fmt(snap['early'], 3)}",
        f"coil20={_fmt(snap['coil'], 3)}",
        f"err20={_fmt(snap['err_ip'])}/{_fmt(snap['err_rmin'])}/{_fmt(snap['err_rmax'])}/{_fmt(snap['err_kappa'])}",
        f"p_dv20={_fmt(snap['p_dv'], 3)}",
        f"nonfinite20={_fmt(snap['nonfinite'], 3)}",
        f"fail20={_fmt(snap['fail'], 3)}",
        f"fail_seg20={_fmt(snap['fail_ramp'], 3)}/{_fmt(snap['fail_flat'], 3)}/{_fmt(snap['fail_down'], 3)}",
        f"lr_decay_start={_fmt(snap['decay_start'], 0)}",
        f"p_coil20={_fmt(snap['p_coil'], 3)}",
        f"max_peak={_fmt(snap['max_peak'], 3)}",
        f"fast_iter={snap['fast_iter']}",
        f"e4={snap['e4']}",
        f"e3={snap.get('e3', '')}",
        f"e2={snap.get('e2', '')}",
        f"fail660_20={_fmt(snap.get('fail_660', float('nan')), 3)}",
        f"fail_ms_660={_fmt(snap.get('fail_ms_660', float('nan')), 0)}",
        f"kappa_gap={_fmt(snap.get('kappa_gap', float('nan')), 4)}",
        f"fast_rel={','.join(str(value) for value in snap['fast_rel'])}",
        f"fast_alive={snap['fast_alive']}",
        f"fast_plant_error={snap['fast_plant_error']}",
        f"fast_bias_ip={snap['fast_bias_ip']}",
        f"fast_z_ip={snap.get('fast_z_ip', '')}",
        f"start_gap20={_fmt(snap.get('start_gap', float('nan')), 3)}",
        f"fast_pdv={snap['fast_pdv']}",
        f"best_e4={_fmt(snap['best_e4'])}@{snap['best_iteration']}",
        f"e1={snap['e1']}",
        f"temporal={_fmt(snap['temporal'], 4)}",
        f"temporal_raw={_fmt(snap['temporal_raw'], 4)}",
        f"temporal_active={_fmt(snap['temporal_active'], 3)}",
        "cs_x=" + ",".join(str(value) for value in snap["cs_x"]),
        f"l2_steps={_fmt(snap['l2_steps'], 0)}",
        f"restarts={_fmt(snap['restarts'], 0)}",
        f"fast_kappa_flat={','.join(str(value) for value in snap['fast_kappa_flat'])}",
        "rel_flat_kappa=" + "/".join(_fmt(value) for value in snap["rel_flat_kappa"]),
        f"off_cs20={_fmt(snap['off_cs'], 3)}",
        f"off_pf20={_fmt(snap['off_pf'], 3)}",
        f"off_fail20={_fmt(snap['off_lo'], 3)}/{_fmt(snap['off_hi'], 3)}",
        f"train_shot_alive={snap['train_alive']}",
        f"gate_fail20={_fmt(snap.get('gate_fail', float('nan')), 3)}",
        f"fail_ms_p50={_fmt(snap.get('fail_ms_p50', float('nan')), 0)}",
        f"fail_ms_14795={snap.get('val_fail_span') or '-'}",
        f"fail_ms_14488={snap.get('train_fail_span') or '-'}",
    ])


def _mail_body(kind: str, snap: dict, run_dir: Path | None, extra: str = "") -> str:
    run = str(run_dir) if run_dir else "(还没有 run_dir)"
    figures = ""
    if run_dir:
        figures = "\n".join(str(run_dir / "figures_zh" / name) for name in ZH_FIGURES)
    return "\n".join([
        f"情形：{kind}",
        f"时刻：{_now()}",
        f"最后轮次：{snap['iteration']}    步数：{snap['env_steps']}",
        f"历史最好快验：第 {snap['best_iteration']} 轮，ē4={_fmt(snap['best_e4'])}，"
        f"四路={','.join(str(value) for value in snap['fast_rel'])}，P_ΔV={snap['fast_pdv']}",
        f"快验存活（起点起 200 步）：{snap['fast_alive']}    最好 ē4：{_fmt(snap['best_e4'])}",
        f"快验 z_ip：{snap.get('fast_z_ip') or '空'}，平顶 Ip 偏差：{snap.get('fast_bias_ip') or '空'} kA，"
        f"四起点未存活率之差：{_fmt(snap.get('start_gap', float('nan')), 3)}",
        f"快验 ē3（700/720/740）={snap.get('e3') or '空'}，ē2（700/740）={snap.get('e2') or '空'}",
        f"训练 660 未存活率（20 轮）{_fmt(snap.get('fail_660', float('nan')), 3)}，"
        f"失败时刻中位数 {_fmt(snap.get('fail_ms_660', float('nan')), 0)} ms",
        f"κ 偏差差（14795 − 训练炮）{_fmt(snap.get('kappa_gap', float('nan')), 4)}",
        f"最近 20 轮：回报 {_fmt(snap['return'], 3)}，破裂率 {_fmt(snap['disrupt'], 3)}，"
        f"plant_error {_fmt(snap['plant_error'], 3)}，"
        f"线圈超限 {_fmt(snap['coil'], 3)}，四路相对误差 "
        f"{_fmt(snap['err_ip'])}/{_fmt(snap['err_rmin'])}/{_fmt(snap['err_rmax'])}/{_fmt(snap['err_kappa'])}，"
        f"P_ΔV {_fmt(snap['p_dv'], 3)}，nonfinite {_fmt(snap['nonfinite'], 3)}，"
        f"未存活 {_fmt(snap['fail'], 3)}",
        f"起点偏移 |δ| CS/PF1-2（20 轮）{_fmt(snap['off_cs'], 3)}/{_fmt(snap['off_pf'], 3)}，"
        f"分档未存活 {_fmt(snap['off_lo'], 3)}/{_fmt(snap['off_hi'], 3)}",
        f"训练炮对照存活：{snap.get('train_alive') or '还没有'}",
        f"各起点失败时刻：{_start_fail_line(run_dir)}",
        f"20 轮未存活门：{_fmt(snap.get('gate_fail', float('nan')), 3)}，"
        f"失败时刻中位数 {_fmt(snap.get('fail_ms_p50', float('nan')), 0)} ms",
        f"14795 失败时刻：{snap.get('val_fail_span') or '还没有'}",
        f"14488 对照失败时刻：{snap.get('train_fail_span') or '还没有'}",
        extra,
        f"运行目录：{run}",
        "图：",
        figures,
        "没有动 cursor-worker 和别的会话。",
    ])


def _classify_stop(root: Path, run_dir: Path | None, progress: Path | None) -> tuple[str, str]:
    stop = (run_dir / "STOP") if run_dir else None
    log = _tail_text(root / "train.log", 40)
    if "Traceback (most recent call last)" in log:
        return "报错", "train.log 末尾：\n```\n" + log + "\n```"
    if progress and _read_csv(progress):
        last = _read_csv(progress)[-1]
        iteration = str(last.get("training_iteration") or last.get("iterations_since_restore") or "")
        from .default_ray import budget_of_run, iters_for_budget
        planned = str(iters_for_budget(budget_of_run(run_dir)))
        if stop and stop.is_file() and iteration != planned:
            rule = stop.read_text(encoding="utf-8").splitlines()[0] if stop.read_text(encoding="utf-8") else "STOP"
            return "早停", f"规则 {rule}，轮次 {iteration}"
        if iteration == planned and not (stop and stop.is_file()):
            return "正常结束", f"第 {planned} 轮，没有 STOP"
    if stop and stop.is_file():
        rule = stop.read_text(encoding="utf-8").splitlines()[0]
        return "早停", f"规则 {rule}"
    return "进程退出", "训练会话或主进程已不在，没有 STOP，日志末尾没有 Traceback"


def _best_note(run_dir: Path | None) -> str:
    if run_dir is None:
        return ""
    path = run_dir / "best.json"
    if not path.is_file():
        return "best.json 还没有。复核若还在跑，这封信会等它结束再发。"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "best.json 读不出来。"
    return (
        f"best：第 {payload.get('iteration')} 轮，ē12={payload.get('e12')}，"
        f"P_ΔV={payload.get('p_dv')}，table {payload.get('table_alive')}/{payload.get('table_total')}，"
        f"gate_met={payload.get('gate_met')}，目录 {payload.get('copied_to')}"
    )


def _stop_ready(state: dict, run_dir: Path | None) -> bool:
    """Wait out the confirmation pass, then send the stop mail."""
    if run_dir is not None and (run_dir / "best.json").is_file():
        return True
    if not _session_alive(EVAL_SESSION):
        return True
    started = state.get("train_dead_since")
    if not isinstance(started, (int, float)):
        state["train_dead_since"] = time.time()
        return False
    return time.time() - float(started) >= STOP_MAIL_WAIT_S


def check_once(root: Path, state: dict, state_path: Path, log_path: Path, checks: int) -> bool:
    """Return True when training has stopped and the stop mail has been sent."""
    run_dir = _run_dir(root)
    progress = _progress(run_dir) if run_dir else None
    age = None
    if progress and progress.is_file():
        age = time.time() - progress.stat().st_mtime
    alive = _session_alive(TRAIN_SESSION) and bool(_train_pids())
    snap = _snapshot(root, run_dir)
    line = _line(snap, alive, age)
    note = _anomaly(snap)
    if note:
        line += " 异常=" + note
    expect = _section6(snap, run_dir)
    if expect:
        line += " 期望外=" + expect
    judged = _round12(snap, run_dir)
    if judged:
        line += " " + judged
    watched13 = _round13(snap, run_dir)
    if watched13:
        line += " " + watched13
    watched19 = _round19(snap, run_dir)
    if watched19:
        line += " " + watched19
    line += " " + plateau_status(run_dir, snap.get("diag_rows"))
    if checks and checks % 4 == 0 and run_dir:
        line += " 图：" + _figure_note(run_dir, snap)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)
    if alive:
        state.pop("train_dead_since", None)
    if alive and age is not None and age >= STALE_PROGRESS_S:
        send_mail(
            "疑似卡住",
            _mail_body("疑似卡住", snap, run_dir, f"进程还在，progress.csv 已经 {int(age)} 秒没有更新。没有动进程。"),
            state, state_path,
        )
    stopped = (not alive and snap["iteration"] != "") or (
        not alive and (root / "train.log").is_file() and (root / "TRAIN_LAUNCHED").is_file()
    )
    if not stopped:
        return False
    if not _stop_ready(state, run_dir):
        print("训练已停，等复核结束再发停止邮件", flush=True)
        return False
    kind, extra = _classify_stop(root, run_dir, progress)
    watched = _section6(snap, run_dir) or "第 9 节期望：这一拍没有超出。"
    plateau = plateau_status(run_dir, snap.get("diag_rows"))
    judged = _round12(snap, run_dir)
    watched13 = _round13(snap, run_dir)
    watched19 = _round19(snap, run_dir)
    e3 = _e3_detail(run_dir) if "E3" in extra else ""
    extra = "\n".join(
        part for part in (
            _best_note(run_dir), watched, watched13, watched19, judged, plateau, e3, extra,
        ) if part)
    send_mail(kind, _mail_body(kind, snap, run_dir, extra), state, state_path)
    return True


def _steps_in_level(run_dir: Path | None, steps: float, level: float) -> float:
    if steps != steps:
        return float("nan")
    if level < 0.5:
        return steps
    if level < 0.75:
        entry = _level_entry_steps(run_dir, 0.5)
        return steps - entry if entry == entry else float("nan")
    return float("nan")


def _round13(snap: dict, run_dir: Path | None) -> str:
    """Round-13 watch notes. They do not stop training and do not write STOP."""
    notes = []
    try:
        z_ip = float(snap.get("fast_z_ip"))
    except (TypeError, ValueError):
        z_ip = float("nan")
    if z_ip == z_ip and abs(z_ip) >= Z_IP_RAIL:
        notes.append(f"快验 z_ip {z_ip:.2f} 贴 ±5")
    try:
        bias = float(snap.get("fast_bias_ip"))
    except (TypeError, ValueError):
        bias = float("nan")
    if bias == bias and abs(bias) > IP_BIAS_LIMIT:
        notes.append(f"快验平顶 Ip 偏差 {bias:.1f} kA，绝对值 > {IP_BIAS_LIMIT:.0f}")
    gap = snap.get("start_gap", float("nan"))
    try:
        gap = float(gap)
    except (TypeError, ValueError):
        gap = float("nan")
    steps = snap.get("steps_f", float("nan"))
    if steps == steps and steps >= 200_000 and gap == gap and gap > START_GAP_R13:
        notes.append(f"四起点未存活率之差 {gap:.3f} > {START_GAP_R13}")
    down = _down_burst(run_dir)
    if down:
        notes.append(down)
    if not notes:
        return ""
    return "第 13 轮监督：" + "；".join(notes)


def _round14(snap: dict, run_dir: Path | None) -> str:
    """Round-14 watch notes. They do not stop training and do not write STOP."""
    del snap
    rows = _fast_rows(run_dir)
    if not rows:
        return ""
    last = rows[-1]
    breaches = []
    steps = _num(last, "env_steps")
    if steps == steps and steps >= 200_000:
        rel_rmin = _num(last, "rel_rmin")
        rel_rmax = _num(last, "rel_rmax")
        if rel_rmin == rel_rmin and rel_rmin > RMIN_REL_LIMIT:
            breaches.append(f"快验 Rmin 相对误差 {rel_rmin:.3f} > {RMIN_REL_LIMIT}")
        if rel_rmax == rel_rmax and rel_rmax > RMAX_REL_LIMIT:
            breaches.append(f"快验 Rmax 相对误差 {rel_rmax:.3f} > {RMAX_REL_LIMIT}")
        rel_ip = _num(last, "rel_ip")
        rel_kappa = _num(last, "rel_kappa")
        if rel_ip == rel_ip and rel_ip > IP_REL_LIMIT:
            breaches.append(f"快验 Ip 相对误差 {rel_ip:.3f} > {IP_REL_LIMIT}")
        if rel_kappa == rel_kappa and rel_kappa > KAPPA_REL_LIMIT:
            breaches.append(f"快验 κ 相对误差 {rel_kappa:.3f} > {KAPPA_REL_LIMIT}")
        bias = _num(last, "bias_rmin_flat_mm")
        if bias == bias and abs(bias) > RMIN_FLAT_BIAS_MM:
            breaches.append(f"快验平顶 Rmin 偏差 {bias:.1f} mm，绝对值 > {RMIN_FLAT_BIAS_MM:.0f}")
        folder = _latest_eval_dir(run_dir)
        ramp = _mean(_read_csv(folder / "val.csv"), "mae_rmax_mm_ramp") if folder else float("nan")
        if ramp == ramp and ramp > RMAX_RAMP_MAE_MM:
            breaches.append(f"爬升段 Rmax MAE {ramp:.0f} mm > {RMAX_RAMP_MAE_MM:.0f}")
    records = []
    ratio = _num(last, "pf3_ratio_end")
    slope = _num(last, "pf3_slope_A_per_ms")
    if ratio == ratio or slope == slope:
        records.append(
            f"窗口末 PF3 电流比 {_fmt(ratio, 3)}，斜率 {_fmt(slope, 2)} A/ms")
    latest = _latest_ext(run_dir)
    if latest:
        bits = []
        for row in latest:
            start = row.get("start_ms", "")
            try:
                alive = int(float(row.get("alive_1200") or 0)) == 1
            except (TypeError, ValueError):
                alive = False
            if alive:
                bits.append(f"{start} 活到 1200")
            else:
                bits.append(
                    f"{start} 死于 {row.get('death_ms') or '?'} ms {row.get('fail_kind') or ''}".rstrip())
        records.append("1200 ms " + "，".join(bits))
    parts = []
    if breaches:
        parts.append("超出：" + "；".join(breaches))
    if records:
        parts.append("记录：" + "；".join(records))
    if not parts:
        return ""
    return "第 14 轮监督：" + "；".join(parts)


def _fail_jump_until(diag: list[dict], limit_steps: float) -> str:
    """A 20-iteration unfinished-rate rise larger than 0.20 up to ``limit_steps``."""
    window_rows = [row for row in diag if _num(row, "env_steps") <= limit_steps]
    if len(window_rows) < 20:
        return ""
    for index in range(19, len(window_rows)):
        window = window_rows[index - 19:index + 1]
        first = _mean(window[:10], "fail_rate")
        second = _mean(window[10:], "fail_rate")
        if first == first and second == second and second - first > FAIL_JUMP:
            return (f"20 万步内未存活率 20 轮上升 {second - first:.3f} > {FAIL_JUMP}，"
                    f"第 {_iter_of(window[-1])} 轮")
    return ""


def _round15(snap: dict, run_dir: Path | None) -> str:
    """Round-15 watch lines from section 8. Alerts only; they do not write STOP."""
    breaches = []
    jump = _fail_jump_until(snap.get("diag_rows") or [], FAIL_JUMP_UNTIL)
    if jump:
        breaches.append(jump)
    rows = _fast_rows(run_dir)
    last = rows[-1] if rows else {}
    fast_steps = _num(last, "env_steps") if last else float("nan")
    if fast_steps == fast_steps and fast_steps >= FAST_FULL_FROM:
        try:
            alive = int(float(last.get("n_alive") or 0))
            total = int(float(last.get("n_total") or FAST_WIDTH))
        except (TypeError, ValueError):
            alive, total = 0, FAST_WIDTH
        if not (alive == FAST_WIDTH and total == FAST_WIDTH):
            breaches.append(f"快验 {alive}/{total}，不是 5/5")
        cs = _num(last, "cs_v_mean_ramp")
        if cs == cs and not (CS_RAMP_LO <= cs <= CS_RAMP_HI):
            breaches.append(
                f"爬升段 CS 平均电压 {cs:.0f} V，不在 {CS_RAMP_LO:.0f} ~ {CS_RAMP_HI:.0f}")
    if fast_steps == fast_steps and fast_steps >= IP_BIAS_FROM:
        bias = _num(last, "bias_ip_flat_kA")
        if bias == bias and abs(bias) > IP_BIAS_LIMIT:
            breaches.append(f"平顶 Ip 偏差 {bias:.1f} kA，绝对值 > {IP_BIAS_LIMIT:.0f}")
    try:
        best = float(snap.get("best_e4"))
    except (TypeError, ValueError):
        best = float("nan")
    if best == best and best > BEST_E4_R15:
        breaches.append(f"best ē4 {best:.4f} > {BEST_E4_R15}")
    if fast_steps == fast_steps and fast_steps >= 200_000:
        rel_ip = _num(last, "rel_ip")
        if rel_ip == rel_ip and rel_ip > IP_REL_LIMIT:
            breaches.append(f"快验 Ip 相对误差 {rel_ip:.3f} > {IP_REL_LIMIT}")
    try:
        gap = float(snap.get("start_gap"))
    except (TypeError, ValueError):
        gap = float("nan")
    if gap == gap and gap > START_GAP_R13:
        breaches.append(f"四起点未存活率之差 {gap:.3f} > {START_GAP_R13}")
    records = []
    if last:
        records.append(
            "起点失配 Rmax "
            f"{_fmt(_num(last, 'rmax_err0_mm'), 3)} mm，Ip {_fmt(_num(last, 'ip_err0_kA'), 3)} kA，"
            f"爬升段 Ip 偏差 {_fmt(_num(last, 'bias_ip_ramp_kA'), 3)} kA")
        records.append(
            f"窗口末 PF3 电流比 {_fmt(_num(last, 'pf3_ratio_end'), 3)}，"
            f"斜率 {_fmt(_num(last, 'pf3_slope_A_per_ms'), 2)} A/ms")
    latest = _latest_ext(run_dir)
    if latest:
        bits = []
        for row in latest:
            start = row.get("start_ms", "")
            try:
                alive_1200 = int(float(row.get("alive_1200") or 0)) == 1
            except (TypeError, ValueError):
                alive_1200 = False
            if alive_1200:
                bits.append(f"{start} 活到 1200")
            else:
                bits.append(
                    f"{start} 死于 {row.get('death_ms') or '?'} ms {row.get('fail_kind') or ''}".rstrip())
        records.append("1200 ms " + "，".join(bits))
    parts = []
    if breaches:
        parts.append("超出：" + "；".join(breaches))
    if records:
        parts.append("记录：" + "；".join(records))
    if not parts:
        return ""
    return "第 15 轮监督：" + "；".join(parts)


def _latest_ext(run_dir: Path | None) -> list[dict]:
    rows = _ext_rows(run_dir)
    if not rows:
        return []
    stamp = str(rows[-1].get("iteration"))
    return [row for row in rows if str(row.get("iteration")) == stamp]


def _round16(snap: dict, run_dir: Path | None) -> str:
    """Round-16 watch lines from section 9. Alerts only; they do not write STOP.

    A PF3 over-limit on the 1200 ms roll is recorded and does not stop training.
    """
    breaches = []
    records = []
    try:
        best = float(snap.get("best_e4"))
    except (TypeError, ValueError):
        best = float("nan")
    if best == best:
        if best < R16_BEST_E4:
            records.append(f"best ē4 {best:.4f} < {R16_BEST_E4}，相对 r13/r15 有改进")
        else:
            records.append(f"best ē4 {best:.4f}，尚未低于 {R16_BEST_E4}")
    rows = _fast_rows(run_dir)
    last = rows[-1] if rows else {}
    fast_steps = _num(last, "env_steps") if last else float("nan")
    if fast_steps == fast_steps and fast_steps >= R0_BIAS_FROM:
        center = _num(last, "bias_r0_flat_mm")
        if center == center and abs(center) > R0_BIAS_LIMIT_MM:
            breaches.append(
                f"平顶 R0 偏差 {center:.1f} mm，绝对值 > {R0_BIAS_LIMIT_MM:.0f}")
    if fast_steps == fast_steps and fast_steps >= IP_BIAS_FROM:
        bias = _num(last, "bias_ip_flat_kA")
        if bias == bias and abs(bias) > IP_BIAS_LIMIT:
            breaches.append(f"平顶 Ip 偏差 {bias:.1f} kA，绝对值 > {IP_BIAS_LIMIT:.0f}")
    if last:
        records.append(f"爬升段 Rmax 偏差 {_fmt(_num(last, 'bias_rmax_ramp_mm'), 3)} mm")
        records.append(
            f"平顶 R0 {_fmt(_num(last, 'bias_r0_flat_mm'), 3)} mm，"
            f"平顶 a {_fmt(_num(last, 'bias_a_flat_mm'), 3)} mm")
        records.append(
            "起点失配 Rmax "
            f"{_fmt(_num(last, 'rmax_err0_mm'), 3)} mm，Ip {_fmt(_num(last, 'ip_err0_kA'), 3)} kA")
        records.append(
            f"窗口末 PF3 电流比 {_fmt(_num(last, 'pf3_ratio_end'), 3)}，"
            f"斜率 {_fmt(_num(last, 'pf3_slope_A_per_ms'), 2)} A/ms，"
            f"外推 {_fmt(_num(last, 'pf3_ttl_ms'), 0)} ms")
    latest = _latest_ext(run_dir)
    if latest:
        bits = []
        for row in latest:
            start = row.get("start_ms", "")
            try:
                alive_1200 = int(float(row.get("alive_1200") or 0)) == 1
            except (TypeError, ValueError):
                alive_1200 = False
            if alive_1200:
                bits.append(f"{start} 活到 1200")
            else:
                bits.append(
                    f"{start} 死于 {row.get('death_ms') or '?'} ms {row.get('fail_kind') or ''}".rstrip())
        records.append("1200 ms " + "，".join(bits))
    parts = []
    if breaches:
        parts.append("超出：" + "；".join(breaches))
    if records:
        parts.append("记录：" + "；".join(records))
    if not parts:
        return ""
    return "第 16 轮监督：" + "；".join(parts)


def _round17(snap: dict, run_dir: Path | None) -> str:
    """Round-17 watch lines. Alerts only; they do not write STOP.

    From step 460,800 the learning rate is 3e-5. A 1200 ms death is recorded
    and does not stop training. E1 is not relaxed.
    """
    breaches = []
    records = []
    try:
        best = float(snap.get("best_e4"))
    except (TypeError, ValueError):
        best = float("nan")
    if best == best:
        shown = f"{best:.4f}"
        if best < R17_BEST_E4:
            records.append(f"best ē4 {shown} < 0.0256，相对 r16 有改进")
        else:
            records.append(f"best ē4 {shown}，尚未低于 0.0256")
    rows = snap.get("diag_rows") or []
    last = rows[-1] if rows else {}
    steps = _num(last, "env_steps") if last else float("nan")
    from .default_ray import budget_of_run, drop_step

    landed = drop_step(budget_of_run(run_dir))
    if steps == steps and steps >= landed:
        lr = _num(last, "lr")
        if lr == lr and abs(lr - LR_DROP_VALUE) > 1e-8:
            breaches.append(f"学习率 {lr:.3e}，{landed} 步后应为 3e-5")
        else:
            records.append("学习率 3e-5")
        records.append(
            f"价值损失 {_fmt(_num(last, 'vf_loss'), 3)}，"
            f"未存活率 20 轮 {_fmt(_mean(rows[-20:], 'fail_rate'), 3)}")
    fast = _fast_rows(run_dir)
    last_fast = fast[-1] if fast else {}
    fast_steps = _num(last_fast, "env_steps") if last_fast else float("nan")
    if fast_steps == fast_steps and fast_steps >= R0_BIAS_FROM:
        center = _num(last_fast, "bias_r0_flat_mm")
        if center == center and abs(center) > R0_BIAS_LIMIT_MM:
            breaches.append(
                f"平顶 R0 偏差 {center:.1f} mm，绝对值 > {R0_BIAS_LIMIT_MM:.0f}")
    if fast_steps == fast_steps and fast_steps >= IP_BIAS_FROM:
        bias = _num(last_fast, "bias_ip_flat_kA")
        if bias == bias and abs(bias) > IP_BIAS_LIMIT:
            breaches.append(f"平顶 Ip 偏差 {bias:.1f} kA，绝对值 > {IP_BIAS_LIMIT:.0f}")
    if last_fast:
        records.append(f"爬升段 Rmax 偏差 {_fmt(_num(last_fast, 'bias_rmax_ramp_mm'), 3)} mm")
        records.append(
            f"平顶 R0 {_fmt(_num(last_fast, 'bias_r0_flat_mm'), 3)} mm，"
            f"平顶 a {_fmt(_num(last_fast, 'bias_a_flat_mm'), 3)} mm")
        records.append(
            "起点失配 Rmax "
            f"{_fmt(_num(last_fast, 'rmax_err0_mm'), 3)} mm，Ip {_fmt(_num(last_fast, 'ip_err0_kA'), 3)} kA")
        records.append(
            f"窗口末 PF3 电流比 {_fmt(_num(last_fast, 'pf3_ratio_end'), 3)}，"
            f"斜率 {_fmt(_num(last_fast, 'pf3_slope_A_per_ms'), 2)} A/ms，"
            f"外推 {_fmt(_num(last_fast, 'pf3_ttl_ms'), 0)} ms")
    latest = _latest_ext(run_dir)
    if latest:
        bits = []
        for row in latest:
            start = row.get("start_ms", "")
            try:
                alive_1200 = int(float(row.get("alive_1200") or 0)) == 1
            except (TypeError, ValueError):
                alive_1200 = False
            if alive_1200:
                bits.append(f"{start} 活到 1200")
            else:
                bits.append(
                    f"{start} 死于 {row.get('death_ms') or '?'} ms {row.get('fail_kind') or ''}".rstrip())
        records.append("1200 ms " + "，".join(bits) + "（只记录，不写 STOP）")
    parts = []
    if breaches:
        parts.append("超出：" + "；".join(breaches))
    if records:
        parts.append("记录：" + "；".join(records))
    if not parts:
        return ""
    return "第 17 轮监督：" + "；".join(parts)


def _round19(snap: dict, run_dir: Path | None) -> str:
    """Round-20 watch lines. Alerts only; they do not write STOP.

    From step 460,800 the learning rate is 3e-5, the CAPS spatial term
    stops perturbing the integral columns, and the policy may use z_κ.
    A 1200 ms death is recorded and does not stop training. E1 is not relaxed.
    """
    breaches = []
    records = []
    try:
        best = float(snap.get("best_e4"))
    except (TypeError, ValueError):
        best = float("nan")
    if best == best:
        shown = f"{best:.4f}"
        if best < R17_BEST_E4_FINAL:
            records.append(f"best ē4 {shown} < {R17_BEST_E4_FINAL:.4f}，相对 r17 最终 best 有改进")
        elif best < R17_BEST_E4:
            records.append(
                f"best ē4 {shown} < {R17_BEST_E4:.4f}，尚未低于 r17 最终 {R17_BEST_E4_FINAL:.4f}")
        else:
            records.append(f"best ē4 {shown}，尚未低于第 480 轮 {R17_BEST_E4:.4f}")
    rows = snap.get("diag_rows") or []
    last = rows[-1] if rows else {}
    steps = _num(last, "env_steps") if last else float("nan")
    from .default_ray import budget_of_run, drop_step

    landed = drop_step(budget_of_run(run_dir))
    if steps == steps and steps >= landed:
        lr = _num(last, "lr")
        if lr == lr and abs(lr - LR_DROP_VALUE) > 1e-8:
            breaches.append(f"学习率 {lr:.3e}，{landed} 步后应为 3e-5")
        else:
            records.append("学习率 3e-5")
        records.append("积分列退出 CAPS")
        records.append("策略接上 z_κ")
        caps = _num(last, "caps_z_sq")
        if caps == caps:
            records.append(f"caps_z_sq {_fmt(caps, 3)}")
        records.append(
            f"价值损失 {_fmt(_num(last, 'vf_loss'), 3)}，"
            f"未存活率 20 轮 {_fmt(_mean(rows[-20:], 'fail_rate'), 3)}")
    fast = _fast_rows(run_dir)
    last_fast = fast[-1] if fast else {}
    fast_steps = _num(last_fast, "env_steps") if last_fast else float("nan")
    if fast_steps == fast_steps and fast_steps >= R0_BIAS_FROM:
        center = _num(last_fast, "bias_r0_flat_mm")
        if center == center and abs(center) > R0_BIAS_LIMIT_MM:
            breaches.append(
                f"平顶 R0 偏差 {center:.1f} mm，绝对值 > {R0_BIAS_LIMIT_MM:.0f}")
    if fast_steps == fast_steps and fast_steps >= IP_BIAS_FROM:
        bias = _num(last_fast, "bias_ip_flat_kA")
        if bias == bias and abs(bias) > IP_BIAS_LIMIT:
            breaches.append(f"平顶 Ip 偏差 {bias:.1f} kA，绝对值 > {IP_BIAS_LIMIT:.0f}")
    if last_fast:
        records.append(f"爬升段 Rmax 偏差 {_fmt(_num(last_fast, 'bias_rmax_ramp_mm'), 3)} mm")
        records.append(
            f"平顶 R0 {_fmt(_num(last_fast, 'bias_r0_flat_mm'), 3)} mm，"
            f"平顶 a {_fmt(_num(last_fast, 'bias_a_flat_mm'), 3)} mm")
    latest = _latest_ext(run_dir)
    if latest:
        bits = []
        for row in latest:
            start = row.get("start_ms", "")
            try:
                alive_1200 = int(float(row.get("alive_1200") or 0)) == 1
            except (TypeError, ValueError):
                alive_1200 = False
            if alive_1200:
                bits.append(f"{start} 活到 1200")
            else:
                bits.append(
                    f"{start} 死于 {row.get('death_ms') or '?'} ms {row.get('fail_kind') or ''}".rstrip())
        records.append("1200 ms " + "，".join(bits) + "（只记录，不写 STOP）")
    parts = []
    if breaches:
        parts.append("超出：" + "；".join(breaches))
    if records:
        parts.append("记录：" + "；".join(records))
    if not parts:
        return ""
    return "第 20 轮监督：" + "；".join(parts) + "。只记录，不写 STOP"


def _round12(snap: dict, run_dir: Path | None) -> str:
    """Notes for the next round. They do not stop this one and do not write STOP."""
    notes = []
    ramp = _ramp_deaths(_fast_rows(run_dir))
    if ramp:
        notes.append("起点 660 或 720 死在爬升段：" + "；".join(ramp))
    from .default_ray import budget_of_run, decay_start_step

    origin = _decay_start(run_dir)
    expected = decay_start_step(budget_of_run(run_dir))
    if origin == origin and abs(origin - expected) > 1.0:
        notes.append(f"学习率 D 不是 {expected:.0f}，而是 {origin:.0f}")
    if not notes:
        return ""
    return "判读：" + "；".join(notes)


def _figure_note(run_dir: Path, snap: dict) -> str:
    bits = []
    for name in FIGURES:
        path = run_dir / "figures" / name
        if path.is_file():
            stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%H:%M")
            bits.append(f"{name}@{stamp}")
    bits.append(
        f"趋势 ē4={snap['e4']} entropy20={_fmt(snap['entropy'], 3)} "
        f"p_dv20={_fmt(snap['p_dv'], 3)} coil20={_fmt(snap['coil'], 3)}"
    )
    return " ".join(bits)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="20561 训练的只读监督")
    parser.add_argument("--root", default=str(ROOT_DEFAULT))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "monitor_state.json"
    log_path = root / "monitor.log"
    state = _load_state(state_path)
    checks = int(state.get("checks") or 0)
    while True:
        stopped = check_once(root, state, state_path, log_path, checks)
        checks += 1
        state["checks"] = checks
        _save_state(state_path, state)
        if args.once or stopped:
            return 0
        time.sleep(POLL_S)


if __name__ == "__main__":
    raise SystemExit(main())
