"""Read-only supervisor for the 20561 run.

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

ROOT_DEFAULT = Path("/home/nkuai/data/workarea/dina-20561-r2-results")
NOTIFY_REPO = Path("/home/nkuai/data/workarea/fc-notify-20561")
NOTIFY_REMOTE = "git@github.com:meng-wiki/FusionControl.git"
TRAIN_SESSION = "dina-20561-r2-train"
EVAL_SESSION = "dina-20561-r2-eval"
RUN_TAG = "p20561r2"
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
    title = f"20561 方案第 2 轮：{kind}"
    first = next((line.strip() for line in body.splitlines() if line.strip()), kind)
    subprocess.check_call(
        ["git", "commit", "-m", title, "-m", first],
        cwd=NOTIFY_REPO,
    )
    subprocess.check_call(["git", "push", "origin", "notify"], cwd=NOTIFY_REPO)
    sent.add(kind)
    state["sent"] = sorted(sent)
    _save_state(state_path, state)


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
        "coil": _mean(recent, "coil_limit_rate"),
        "err_ip": _mean(recent, "err_ip"),
        "err_rmin": _mean(recent, "err_rmin"),
        "err_rmax": _mean(recent, "err_rmax"),
        "err_kappa": _mean(recent, "err_kappa"),
        "p_dv": _mean(recent, "p_dv"),
        "nonfinite": _mean(recent, "nonfinite_rate"),
        "fail": _mean(recent, "fail_rate"),
        "p_coil": _mean(recent, "p_coil"),
        "max_peak": max(finite_peaks) if finite_peaks else float("nan"),
        "fast_iter": latest.get("iteration", ""),
        "e4": latest.get("e4", ""),
        "fast_rel": [latest.get(key, "") for key in ("rel_ip", "rel_rmin", "rel_rmax", "rel_kappa")],
        "fast_alive": latest.get("n_alive", ""),
        "fast_pdv": latest.get("p_dv", ""),
        "best_e4": best_e,
        "best_iteration": best_iter,
        "e1": latest.get("e1_streak", ""),
        "recent": recent,
        "entropy0": _num(diag_rows[0], "entropy") if diag_rows else float("nan"),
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
        f"coil20={_fmt(snap['coil'], 3)}",
        f"err20={_fmt(snap['err_ip'])}/{_fmt(snap['err_rmin'])}/{_fmt(snap['err_rmax'])}/{_fmt(snap['err_kappa'])}",
        f"p_dv20={_fmt(snap['p_dv'], 3)}",
        f"nonfinite20={_fmt(snap['nonfinite'], 3)}",
        f"fail20={_fmt(snap['fail'], 3)}",
        f"p_coil20={_fmt(snap['p_coil'], 3)}",
        f"max_peak={_fmt(snap['max_peak'], 3)}",
        f"fast_iter={snap['fast_iter']}",
        f"e4={snap['e4']}",
        f"fast_rel={','.join(str(value) for value in snap['fast_rel'])}",
        f"fast_alive={snap['fast_alive']}",
        f"fast_pdv={snap['fast_pdv']}",
        f"best_e4={_fmt(snap['best_e4'])}@{snap['best_iteration']}",
        f"e1={snap['e1']}",
    ])


def _mail_body(kind: str, snap: dict, run_dir: Path | None, extra: str = "") -> str:
    run = str(run_dir) if run_dir else "(还没有 run_dir)"
    figures = ""
    if run_dir:
        figures = "\n".join(str(run_dir / "figures" / name) for name in ("val_score.png", "kl.png", "voltage_step_val.png"))
    return "\n".join([
        f"情形：{kind}",
        f"时刻：{_now()}",
        f"最后轮次：{snap['iteration']}    步数：{snap['env_steps']}",
        f"历史最好快验：第 {snap['best_iteration']} 轮，ē4={_fmt(snap['best_e4'])}，"
        f"四路={','.join(str(value) for value in snap['fast_rel'])}，P_ΔV={snap['fast_pdv']}",
        f"最近 20 轮：回报 {_fmt(snap['return'], 3)}，破裂率 {_fmt(snap['disrupt'], 3)}，"
        f"线圈超限 {_fmt(snap['coil'], 3)}，四路相对误差 "
        f"{_fmt(snap['err_ip'])}/{_fmt(snap['err_rmin'])}/{_fmt(snap['err_rmax'])}/{_fmt(snap['err_kappa'])}，"
        f"P_ΔV {_fmt(snap['p_dv'], 3)}，nonfinite {_fmt(snap['nonfinite'], 3)}，"
        f"未存活 {_fmt(snap['fail'], 3)}",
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
        if stop and stop.is_file() and iteration != "625":
            rule = stop.read_text(encoding="utf-8").splitlines()[0] if stop.read_text(encoding="utf-8") else "STOP"
            return "早停", f"规则 {rule}，轮次 {iteration}"
        if iteration == "625" and not (stop and stop.is_file()):
            return "正常结束", "第 625 轮，没有 STOP"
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
    extra = "\n".join(part for part in (_best_note(run_dir), extra) if part)
    send_mail(kind, _mail_body(kind, snap, run_dir, extra), state, state_path)
    return True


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
