"""Fast validation while training, then the confirmation that picks best.

Training saves a checkpoint every 5 iterations. This watcher evaluates the
latest multiple of 20, four noisy 14795 table episodes in parallel. From
iteration 500 the fast eval, the 1200 ms curve and the training-shot control
score the equal-weight average of the checkpoints at k-15, k-10, k-5 and k.
Iterations 20-480 still score the raw checkpoint. E1, E3, best and P_ΔV are
unchanged. ``done``, ``fast_ran`` and ``control_done`` stay keyed by the raw
checkpoint. E1 and E3 write ``run_dir/STOP``. The training callback already
stops when that file appears. After ``TRAIN_DONE``, ``--confirm`` runs the
12-episode check and copies the selected checkpoint to ``best/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .curriculum import STARTS
from .selection import (
    FAST_EVERY, PDV_GATE, choose_best, empty_fast_state, note_fast_eval,
    select_candidates,
)
from .swa import (
    SWA_FROM_ITER, build_swa_checkpoint, swa_confirm_catalog, swa_dir,
    swa_iteration_from_dir, swa_members,
)

EXT_FIELDS = (
    "checkpoint", "iteration", "env_steps", "start_ms", "eval_seed",
    "alive_1200", "death_ms", "fail_kind", "fail_segment",
    "e_200", "e_flat_out", "e_down", "pf3_ratio_end",
)


def _episode_fail_kind(row: dict) -> str:
    kind = str(row.get("fail_kind") or "")
    if kind:
        return kind
    reason = str(row.get("failure_reason") or "")
    if reason.startswith("coil_limit"):
        name = reason.split(":", 1)[-1] or "coil"
        return f"线圈超限:{name}"
    if reason == "plant_error":
        return "plant_error"
    if reason:
        return "破裂"
    return ""


def disruption_count(rows) -> int:
    """Fast-eval episodes whose recorded cause is disruption. Not an E3 input."""
    count = 0
    for row in rows or []:
        try:
            if int(float(row.get("survive_full") or 0)) == 1:
                continue
        except (TypeError, ValueError):
            pass
        if _episode_fail_kind(row) == "破裂":
            count += 1
    return count


def apply_fast_eval(state, *, env_steps, iteration, e4, n_alive, n_total=4,
                    n_disrupt: int = 0, ext=None, **diagnostics):
    """Update E1/E3 from the 200-step fast eval.

    ``ext`` and the ramp / PF3 / start-mismatch / flat-R0 / flat-a diagnostics
    are not read. They do not move E1, E3, best or STOP, and they are not
    passed to ``note_fast_eval``.
    """
    del ext, diagnostics
    return note_fast_eval(
        state, env_steps=env_steps, iteration=iteration, e4=e4,
        n_alive=n_alive, n_total=n_total, n_disrupt=n_disrupt)

HISTORY_FIELDS = (
    "checkpoint", "iteration", "env_steps", "e4",
    "e3_700_720_740", "e2_700_740",
    "e_bar_660", "e_bar_700", "e_bar_720", "e_bar_740",
    "rel_ip", "rel_rmin", "rel_rmax", "rel_kappa",
    "n_alive", "n_total", "p_dv", "e1_streak", "e3_streak",
    "best_e4", "best_iteration", "rule",
    "mae_ip_kA", "mae_rmin_mm", "mae_rmax_mm", "mae_kappa",
    "n_plant_error",
    "bias_ip_flat_kA", "bias_rmin_flat_mm", "bias_rmax_flat_mm", "bias_kappa_flat",
    "bias_r0_flat_mm", "bias_a_flat_mm",
    "bias_rmin_ramp_mm", "bias_rmax_ramp_mm", "mae_rmax_mm_first20",
    "rmax_err0_mm", "ip_err0_kA", "bias_ip_ramp_kA",
    "pf3_ratio_end", "pf3_slope_A_per_ms", "pf3_ttl_ms",
    "z_ip", "z_rmin", "z_rmax", "z_kappa", "n_z_cap", "bias_gate_open_ms",
    *(f"bias_ip_{start}" for start in STARTS),
    *(f"bias_rmax_{start}" for start in STARTS),
    *(f"kappa_flat_{start}" for start in STARTS),
    *(f"cs_x_{start}" for start in STARTS),
    *(f"ip_800_{start}" for start in STARTS),
    *(f"rel_ip_{start}" for start in STARTS),
    *(f"rmax_flat_{start}" for start in STARTS),
    *(f"max_ip_780_{start}" for start in STARTS),
    "raw_checkpoint", "swa_members",
    "n_fail_ramp", "n_fail_flat", "n_fail_down",
    "cs_v_mean_ramp",
    *(f"bias_rmax_flat_{start}" for start in STARTS),
    *(f"bias_r0_flat_{start}" for start in STARTS),
    *(f"bias_a_flat_{start}" for start in STARTS),
    *(f"pf3_ttl_{start}" for start in STARTS),
    *(f"bias_kappa_flat_{start}" for start in STARTS),
    *(f"bias_rmin_ramp_{start}" for start in STARTS),
    *(f"bias_rmax_ramp_{start}" for start in STARTS),
    *(f"bias_ip_ramp_{start}" for start in STARTS),
    *(f"rmax_err0_{start}" for start in STARTS),
    *(f"ip_err0_{start}" for start in STARTS),
    *(f"mae_rmax_mm_first20_{start}" for start in STARTS),
    *(f"n_fail_{start}" for start in STARTS),
    *(f"fail_ms_{start}" for start in STARTS),
    "wall_s",
)


def find_checkpoints(run_dir: Path) -> list[Path]:
    """Checkpoint directories under run_dir, oldest first."""
    found = []
    for path in Path(run_dir).rglob("checkpoint_*"):
        if not path.is_dir() or "eval_node" in path.parts:
            continue
        if (path / "policies" / "default_policy").is_dir() or (path / "algorithm_state.pkl").exists() \
                or (path / "rllib_checkpoint.json").exists():
            found.append(path)
    return sorted(found, key=lambda item: (item.name, item.stat().st_mtime))


def load_catalog(run_dir: Path) -> dict:
    path = Path(run_dir) / "checkpoint_catalog.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _mean(rows, key) -> float:
    values = []
    for row in rows:
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _z_at_cap(row: dict, clip: float = 5.0) -> bool:
    """True when any recorded integral sits on the v6 rail."""
    for key in ("z_ip", "z_rmin", "z_rmax", "z_kappa"):
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and abs(abs(value) - float(clip)) <= 1e-4:
            return True
    return False


def _count_segment(rows, name: str) -> int:
    """Failed fast-eval rows whose failure sits in 爬升, 平顶 or 降段."""
    from .references import fail_segment

    count = 0
    for row in rows:
        try:
            if int(float(row.get("survive_full") or 0)):
                continue
        except (TypeError, ValueError):
            continue
        segment = str(row.get("fail_segment") or "")
        if not segment:
            try:
                ms = float(row.get("disrupt_ms"))
            except (TypeError, ValueError):
                ms = float("nan")
            if ms == ms:
                segment = fail_segment(ms)
        if segment == name:
            count += 1
    return count


def _survived_ebar(row: dict):
    try:
        if int(float(row.get("survive_full") or 0)) != 1:
            return None
        value = float(row.get("e_bar"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def ebar_by_start(rows) -> dict:
    """Mean ē of each start that survived the whole episode."""
    found = {}
    for row in rows or []:
        try:
            start = int(float(row.get("start_ms")))
        except (TypeError, ValueError):
            continue
        value = _survived_ebar(row)
        if value is None:
            continue
        found.setdefault(start, []).append(value)
    return {start: float(np.mean(values)) for start, values in found.items()}


def subgroup_ebar(rows, starts):
    """Mean ē when every listed start survived. Empty otherwise.

    These columns are diagnostic. E1, E3 and best still read only ē4.
    """
    found = ebar_by_start(rows)
    if any(int(start) not in found for start in starts):
        return ""
    return float(np.mean([found[int(start)] for start in starts]))


def _fast_summary(rows: list[dict]) -> dict:
    finished = [
        row for row in rows
        if int(row.get("survive_full") or 0) == 1 and _finite(row.get("e_bar"))
    ]
    summary = {
        "e4": _mean(finished, "e_bar"),
        "n_alive": len(finished),
        "n_total": len(rows),
        "p_dv": _mean(rows, "p_dv_mean"),
        "rel_ip": _mean(finished, "rel_ip"),
        "rel_rmin": _mean(finished, "rel_rmin"),
        "rel_rmax": _mean(finished, "rel_rmax"),
        "rel_kappa": _mean(finished, "rel_kappa"),
        "mae_ip_kA": _mean(finished, "mae_ip_kA"),
        "mae_rmin_mm": _mean(finished, "mae_rmin_mm"),
        "mae_rmax_mm": _mean(finished, "mae_rmax_mm"),
        "mae_kappa": _mean(finished, "mae_kappa"),
        "n_plant_error": sum(int(row.get("plant_error") or 0) for row in rows),
        "bias_ip_flat_kA": _mean(finished, "bias_ip_flat_kA"),
        "bias_rmin_flat_mm": _mean(finished, "bias_rmin_flat_mm"),
        "bias_rmax_flat_mm": _mean(finished, "bias_rmax_flat_mm"),
        "bias_kappa_flat": _mean(finished, "bias_kappa_flat"),
        "bias_r0_flat_mm": _mean(finished, "bias_r0_flat_mm"),
        "bias_a_flat_mm": _mean(finished, "bias_a_flat_mm"),
        "bias_rmin_ramp_mm": _mean(rows, "bias_rmin_ramp_mm"),
        "bias_rmax_ramp_mm": _mean(rows, "bias_rmax_ramp_mm"),
        "bias_ip_ramp_kA": _mean(rows, "bias_ip_ramp_kA"),
        "rmax_err0_mm": _mean(rows, "rmax_err0_mm"),
        "ip_err0_kA": _mean(rows, "ip_err0_kA"),
        "mae_rmax_mm_first20": _mean(rows, "mae_rmax_mm_first20"),
        "pf3_ratio_end": _mean(rows, "pf3_ratio_end"),
        "pf3_slope_A_per_ms": _mean(rows, "pf3_slope_A_per_ms"),
        "pf3_ttl_ms": _mean(rows, "pf3_ttl_ms"),
        "z_ip": _mean(rows, "z_ip"),
        "z_rmin": _mean(rows, "z_rmin"),
        "z_rmax": _mean(rows, "z_rmax"),
        "z_kappa": _mean(rows, "z_kappa"),
        "bias_gate_open_ms": _mean(rows, "bias_gate_open_ms"),
        "n_z_cap": sum(1 for row in rows if _z_at_cap(row)),
        "n_fail_ramp": _count_segment(rows, "爬升"),
        "n_fail_flat": _count_segment(rows, "平顶"),
        "n_fail_down": _count_segment(rows, "降段"),
        "cs_v_mean_ramp": _mean(rows, "cs_v_mean_ramp"),
        "e3_700_720_740": subgroup_ebar(rows, (700, 720, 740)),
        "e2_700_740": subgroup_ebar(rows, (700, 740)),
    }
    by_start = ebar_by_start(rows)
    for start in STARTS:
        summary[f"e_bar_{start}"] = by_start.get(int(start), "")
    for start in STARTS:
        mine = []
        for row in finished:
            try:
                got = int(float(row.get("start_ms")))
            except (TypeError, ValueError):
                continue
            if got == int(start):
                mine.append(row)
        summary[f"kappa_flat_{start}"] = _mean(mine, "mae_kappa_flat")
        summary[f"ip_800_{start}"] = _mean(mine, "ip_800_900")
        summary[f"rel_ip_{start}"] = _mean(mine, "rel_ip")
        summary[f"rmax_flat_{start}"] = _mean(mine, "mae_rmax_mm_flat")
        summary[f"max_ip_780_{start}"] = _mean(mine, "max_ip_rel_780_840")
        summary[f"bias_ip_{start}"] = _mean(mine, "bias_ip_flat_kA")
        summary[f"bias_rmax_{start}"] = _mean(mine, "bias_rmax_flat_mm")
        started = []
        for row in rows:
            try:
                got = int(float(row.get("start_ms")))
            except (TypeError, ValueError):
                continue
            if got == int(start):
                started.append(row)
        summary[f"cs_x_{start}"] = _mean_cs(started)
        summary[f"bias_rmax_flat_{start}"] = _mean(mine, "bias_rmax_flat_mm")
        summary[f"bias_r0_flat_{start}"] = _mean(mine, "bias_r0_flat_mm")
        summary[f"bias_a_flat_{start}"] = _mean(mine, "bias_a_flat_mm")
        summary[f"pf3_ttl_{start}"] = _mean(started, "pf3_ttl_ms")
        summary[f"bias_kappa_flat_{start}"] = _mean(mine, "bias_kappa_flat")
        summary[f"bias_rmin_ramp_{start}"] = _mean(started, "bias_rmin_ramp_mm")
        summary[f"bias_rmax_ramp_{start}"] = _mean(started, "bias_rmax_ramp_mm")
        summary[f"bias_ip_ramp_{start}"] = _mean(started, "bias_ip_ramp_kA")
        summary[f"rmax_err0_{start}"] = _mean(started, "rmax_err0_mm")
        summary[f"ip_err0_{start}"] = _mean(started, "ip_err0_kA")
        summary[f"mae_rmax_mm_first20_{start}"] = _mean(started, "mae_rmax_mm_first20")
        failed = []
        for row in started:
            try:
                if int(float(row.get("survive_full") or 0)) == 1:
                    continue
            except (TypeError, ValueError):
                pass
            failed.append(row)
        summary[f"n_fail_{start}"] = len(failed)
        times = []
        for row in failed:
            try:
                ms = float(row.get("disrupt_ms"))
            except (TypeError, ValueError):
                continue
            if ms == ms:
                times.append(ms)
        summary[f"fail_ms_{start}"] = float(np.median(times)) if times else float("nan")
    return summary


def _csv_cell(value):
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    return value


def _mean_cs(rows) -> float:
    """Mean CS-channel step ratio x = |ΔV| / s. Dead episodes still count."""
    values = []
    for row in rows:
        text = str(row.get("dv_mean") or "").strip()
        if not text:
            continue
        try:
            value = float(text.split(",")[0])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


class Watcher:
    def __init__(self, cfg, run_dir: Path, endpoints, out_dir: Path | None = None,
                 run_suite=None, **_ignored):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.endpoints = list(endpoints or [])
        self.out_dir = Path(out_dir) if out_dir else self.run_dir / "eval_node"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.out_dir / "watcher_state.json"
        self.state = self._load_state()
        self.fast_state = dict(self.state.get("fast") or empty_fast_state())
        if run_suite is None:
            from .evaluate_suite import run_suite as _run_suite
            run_suite = _run_suite
        self._run_suite = run_suite

    def _load_state(self) -> dict:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"done": [], "fast": empty_fast_state()}

    def _save_state(self) -> None:
        self.state["fast"] = self.fast_state
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    def _meta(self, checkpoint: Path) -> dict | None:
        item = load_catalog(self.run_dir).get(checkpoint.name)
        if not isinstance(item, dict) or "iteration" not in item:
            return None
        return item

    def pending_fast(self) -> list[tuple[Path, dict]]:
        done = set(self.state.get("done") or [])
        found = []
        skipped = []
        for path in find_checkpoints(self.run_dir):
            if str(path) in done:
                continue
            meta = self._meta(path)
            if meta is None:
                continue
            iteration = int(meta["iteration"])
            if iteration > 0 and iteration % FAST_EVERY == 0:
                found.append((path, meta))
            else:
                skipped.append(str(path))
        if skipped:
            self.state["done"] = list(self.state.get("done") or []) + skipped
            self._save_state()
        return found

    def _iteration_catalog(self) -> dict:
        catalog = {}
        by_name = load_catalog(self.run_dir)
        for path in find_checkpoints(self.run_dir):
            item = by_name.get(path.name) or {}
            if "iteration" in item:
                catalog[int(item["iteration"])] = str(path)
        return catalog

    def _policy_checkpoint(self, checkpoint: Path, meta: dict) -> Path | None:
        """Raw checkpoint before iteration 500, otherwise the four-checkpoint SWA."""
        iteration = int(meta["iteration"])
        if iteration < SWA_FROM_ITER:
            return Path(checkpoint)
        members = swa_members(iteration, self._iteration_catalog())
        if members is None:
            print(f"第 {iteration} 轮 SWA 成员不齐，跳过且不标 done", flush=True)
            return None
        return Path(build_swa_checkpoint(members, swa_dir(self.run_dir, iteration)))

    def _candidate_meta(self, checkpoint, by_name: dict, raw_catalog: dict) -> dict:
        """env_steps and iteration of member k. A SWA directory resolves through that member."""
        path = Path(str(checkpoint or ""))
        iteration = swa_iteration_from_dir(path)
        if iteration is not None:
            raw = raw_catalog.get(int(iteration))
            if not raw:
                return {}
            return dict(by_name.get(Path(str(raw)).name) or {})
        return dict(by_name.get(path.name) or {})

    def evaluate(self, checkpoint: Path, meta: dict) -> dict | None:
        from .evaluate_suite import write_episodes

        started = time.time()
        iteration = int(meta["iteration"])
        policy_path = self._policy_checkpoint(checkpoint, meta)
        if policy_path is None:
            return None
        members = None
        if iteration >= SWA_FROM_ITER:
            members = swa_members(iteration, self._iteration_catalog())
        dest = self.out_dir / checkpoint.name
        rows = self._run_suite(self.cfg, str(policy_path), split="fast",
                               ports=self.endpoints or None)
        write_episodes(dest / "val.csv", rows)
        summary = _fast_summary(rows)
        iteration = int(meta["iteration"])
        env_steps = float(meta.get("env_steps") or float("nan"))
        n_disrupt = disruption_count(rows)
        summary["n_disrupt"] = n_disrupt
        # Ramp bias, start mismatch, first-20 Rmax and PF3 stay in the csv.
        # They are not arguments of the E1/E3 update and do not move best or STOP.
        self.fast_state = apply_fast_eval(
            self.fast_state, env_steps=int(env_steps) if _finite(env_steps) else 0,
            iteration=iteration, e4=summary["e4"], n_alive=summary["n_alive"],
            n_total=max(int(summary["n_total"]), 1), n_disrupt=n_disrupt)
        summary.update({
            "checkpoint": str(policy_path),
            "iteration": iteration,
            "env_steps": env_steps,
            "e1_streak": int(self.fast_state.get("e1_streak") or 0),
            "e3_streak": int(self.fast_state.get("e3_streak") or 0),
            "best_e4": self.fast_state.get("best_e4"),
            "best_iteration": self.fast_state.get("best_iteration"),
            "rule": self.fast_state.get("rule") or "",
            "wall_s": round(time.time() - started, 1),
        })
        if members is not None:
            summary["raw_checkpoint"] = str(checkpoint)
            summary["swa_members"] = [str(Path(member)) for member in members]
        (dest / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self._append_history(summary)
        self._maybe_stop(summary)
        # Persist the 14795 result before the 1200 ms curve and the control
        # group. Neither of those may rerun this eval or count E1/E3 twice.
        # The key stays the raw checkpoint even when the policy is the SWA.
        key = str(checkpoint)
        self.state["done"] = list(self.state.get("done") or []) + [key]
        self.state["fast_ran"] = list(self.state.get("fast_ran") or []) + [key]
        self._save_state()
        self._record_ext(policy_path, meta)
        self._refresh_figures(iteration)
        self._try_control(policy_path, meta, identity=checkpoint)
        return summary

    def _try_control(self, checkpoint: Path, meta: dict, identity: Path | None = None) -> None:
        key = str(identity if identity is not None else checkpoint)
        if key in set(self.state.get("control_done") or []):
            return
        try:
            self._record_train_shot(checkpoint, meta)
        except Exception as exc:
            print(f"训练炮对照快验失败，不计入早停：{exc}", flush=True)
            return
        self.state["control_done"] = list(self.state.get("control_done") or []) + [key]
        self._save_state()

    def _catch_up_control(self) -> None:
        finished = set(self.state.get("control_done") or [])
        ran = set(self.state.get("fast_ran") or [])
        for path in find_checkpoints(self.run_dir):
            if str(path) not in ran or str(path) in finished:
                continue
            meta = self._meta(path)
            if meta is None:
                continue
            policy_path = self._policy_checkpoint(path, meta)
            if policy_path is None:
                continue
            self._try_control(policy_path, meta, identity=path)

    def _maybe_stop(self, summary: dict) -> None:
        rule = str(summary.get("rule") or "")
        if rule not in ("E1", "E3"):
            return
        path = self.run_dir / "STOP"
        if path.is_file():
            return
        lines = [
            rule,
            f"iteration: {summary.get('iteration')}",
            f"env_steps: {summary.get('env_steps')}",
            f"e4: {summary.get('e4')}",
            f"best_e4: {summary.get('best_e4')}",
            f"best_iteration: {summary.get('best_iteration')}",
            f"e1_streak: {summary.get('e1_streak')}",
            f"e3_streak: {summary.get('e3_streak')}",
            f"n_alive: {summary.get('n_alive')}",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {path} rule={rule}", flush=True)

    def _append_history(self, summary: dict) -> None:
        self._append_csv(self.out_dir / "val_history.csv", summary)

    def _refresh_figures(self, iteration) -> None:
        try:
            from .scheme_plots_zh import plot_zh, snapshot_zh
            plot_zh(self.run_dir)
            snapshot_zh(self.run_dir, iteration)
        except Exception as exc:
            print(f"中文诊断图更新失败：{exc}", flush=True)

    def _record_ext(self, checkpoint: Path, meta: dict) -> None:
        """Roll the same four starts to 1200 ms. Log only. Does not stop training."""
        try:
            from .evaluate_suite import fast_eval_ext_specs, run_jobs

            jobs = []
            for spec in fast_eval_ext_specs():
                jobs.append({
                    "checkpoint": str(checkpoint),
                    "spec": spec,
                    "seed": int(spec["eval_seeds"][0]),
                })
            rows = run_jobs(self.cfg, jobs, self.endpoints or None)
            self._append_ext(checkpoint, meta, rows)
        except Exception as exc:
            print(f"1200 ms 诊断曲线失败，不计入早停：{exc}", flush=True)

    def _append_ext(self, checkpoint: Path, meta: dict, rows: list[dict]) -> None:
        path = self.out_dir / "val_history_ext1200.csv"
        new = not path.is_file()
        iteration = int(meta["iteration"])
        env_steps = meta.get("env_steps", "")
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EXT_FIELDS), extrasaction="ignore")
            if new:
                writer.writeheader()
            for row in rows:
                try:
                    alive = int(float(row.get("survive_full") or 0)) == 1
                except (TypeError, ValueError):
                    alive = False
                writer.writerow({
                    "checkpoint": str(checkpoint),
                    "iteration": iteration,
                    "env_steps": env_steps,
                    "start_ms": row.get("start_ms", ""),
                    "eval_seed": row.get("eval_seed", ""),
                    "alive_1200": int(alive),
                    "death_ms": "" if alive else row.get("disrupt_ms", ""),
                    "fail_kind": "" if alive else row.get("fail_kind", ""),
                    "fail_segment": "" if alive else row.get("fail_segment", ""),
                    "e_200": row.get("e_200", ""),
                    "e_flat_out": row.get("e_flat_out", ""),
                    "e_down": row.get("e_down", ""),
                    "pf3_ratio_end": row.get("pf3_ratio_end", ""),
                })

    def _append_csv(self, path: Path, summary: dict) -> None:
        new = not path.is_file()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(HISTORY_FIELDS), extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({
                key: _csv_cell(summary.get(key, "")) for key in HISTORY_FIELDS
            })

    def _record_train_shot(self, checkpoint: Path, meta: dict) -> None:
        """Training-shot table control. Recorded only. Not an early-stop input."""
        from .evaluate_suite import run_jobs, train_control_specs, write_episodes

        jobs = []
        for spec in train_control_specs():
            jobs.append({
                "checkpoint": str(checkpoint),
                "spec": spec,
                "seed": int(spec["eval_seeds"][0]),
            })
        shot = "mixed"
        rows = run_jobs(self.cfg, jobs, self.endpoints or None)
        dest = self.out_dir / checkpoint.name
        write_episodes(dest / "val_train_shot.csv", rows)
        summary = _fast_summary(rows)
        summary.update({
            "checkpoint": str(checkpoint),
            "iteration": int(meta["iteration"]),
            "env_steps": float(meta.get("env_steps") or float("nan")),
            "e1_streak": "",
            "e3_streak": "",
            "best_e4": "",
            "best_iteration": "",
            "rule": "",
            "wall_s": "",
        })
        self._append_csv(self.out_dir / "val_history_train_shot.csv", summary)
        print(json.dumps({
            "train_shot": shot,
            "iteration": summary["iteration"],
            "n_alive": summary["n_alive"],
            "n_fail_ramp": summary["n_fail_ramp"],
            "cs_v_mean_ramp": summary.get("cs_v_mean_ramp"),
        }, ensure_ascii=False, default=str), flush=True)

    def run(self, poll_s: float = 30.0, once: bool = False, latest_only: bool = True) -> None:
        while True:
            self._catch_up_control()
            pending = self.pending_fast()
            if latest_only and len(pending) > 1:
                skipped = [str(path) for path, _meta in pending[:-1]]
                self.state["done"] = list(self.state.get("done") or []) + skipped
                pending = pending[-1:]
            for checkpoint, meta in pending:
                summary = self.evaluate(checkpoint, meta)
                if not summary:
                    continue
                print(json.dumps({
                    "checkpoint": summary["checkpoint"],
                    "iteration": summary["iteration"],
                    "e4": summary["e4"],
                    "n_alive": summary["n_alive"],
                    "n_plant_error": summary.get("n_plant_error"),
                    "p_dv": summary["p_dv"],
                    "rule": summary["rule"],
                    "wall_s": summary["wall_s"],
                }, ensure_ascii=False, default=str), flush=True)
            self._catch_up_control()
            if once:
                return
            if self._training_finished() and not self.pending_fast():
                return
            time.sleep(float(poll_s))

    def _training_finished(self) -> bool:
        return (self.run_dir / "TRAIN_DONE").is_file()

    def confirm(self, endpoints) -> dict:
        """12-episode confirmation on up to 8 candidates, then write best.json.

        A candidate has to survive every table episode and keep mean P_ΔV at or
        below ``PDV_GATE`` (2.0 under the reduced voltage penalty).
        """
        from .evaluate_suite import confirm_specs, fast_eval_specs, run_jobs, write_episodes

        ports = list(endpoints or self.endpoints)
        history = self._read_history()
        by_name = load_catalog(self.run_dir)
        raw_catalog = self._iteration_catalog()
        catalog = swa_confirm_catalog(raw_catalog, self.run_dir)
        for iteration, path in list(catalog.items()):
            if int(iteration) < SWA_FROM_ITER:
                continue
            members = swa_members(int(iteration), raw_catalog)
            if members is None:
                continue
            build_swa_checkpoint(members, path)
        rows = []
        for item in history:
            checkpoint = str(item.get("checkpoint") or "")
            if not checkpoint:
                continue
            rows.append({
                "checkpoint": checkpoint,
                "iteration": int(float(item["iteration"])) if _finite(item.get("iteration")) else 0,
                "env_steps": float(item["env_steps"]) if _finite(item.get("env_steps")) else 0,
                "e4": float(item["e4"]) if _finite(item.get("e4")) else float("nan"),
                "n_alive": int(float(item["n_alive"])) if _finite(item.get("n_alive")) else 0,
                "n_total": int(float(item["n_total"])) if _finite(item.get("n_total")) else 4,
                "p_dv": float(item["p_dv"]) if _finite(item.get("p_dv")) else float("nan"),
            })
        candidates = select_candidates(rows, catalog)
        for candidate in candidates:
            meta = self._candidate_meta(candidate.get("checkpoint"), by_name, raw_catalog)
            if _finite(meta.get("env_steps")):
                candidate["env_steps"] = float(meta["env_steps"])
            if _finite(meta.get("iteration")):
                candidate["iteration"] = int(meta["iteration"])
        self._fill_fast(candidates, ports, fast_eval_specs, run_jobs, write_episodes)
        jobs = []
        for candidate in candidates:
            for spec in confirm_specs():
                jobs.append({
                    "checkpoint": candidate["checkpoint"],
                    "spec": spec,
                    "seed": int(spec["eval_seeds"][0]),
                })
        results = run_jobs(self.cfg, jobs, ports) if jobs else []
        by_ckpt: dict[str, list] = {}
        for row in results:
            by_ckpt.setdefault(str(row.get("checkpoint")), []).append(row)
        scored = []
        for candidate in candidates:
            mine = by_ckpt.get(str(candidate["checkpoint"]), [])
            if mine:
                write_episodes(self.out_dir / Path(candidate["checkpoint"]).name / "confirm.csv", mine)
            table = [row for row in mine if row.get("group") == "table" or row.get("target_mode") == "table"]
            alive = [row for row in mine if int(row.get("survive_full") or 0) == 1 and _finite(row.get("e_bar"))]
            two_dead = [
                row for row in mine
                if row.get("group") == "two_phase" and int(row.get("survive_full") or 0) != 1
            ]
            scored.append({
                "checkpoint": candidate["checkpoint"],
                "iteration": int(candidate.get("iteration") or 0),
                "env_steps": int(float(candidate.get("env_steps") or 0)),
                "e12": _mean(alive, "e_bar"),
                "table_alive": sum(int(row.get("survive_full") or 0) == 1 for row in table),
                "table_total": len(table),
                "p_dv": float(candidate.get("p_dv") or float("nan")),
                "n_alive": len(alive),
                "n_total": len(mine),
                "rel_ip": _mean(alive, "rel_ip"),
                "rel_rmin": _mean(alive, "rel_rmin"),
                "rel_rmax": _mean(alive, "rel_rmax"),
                "rel_kappa": _mean(alive, "rel_kappa"),
                "two_phase_failed": len(two_dead),
                "source": candidate.get("source", ""),
            })
        (self.out_dir / "confirm_scores.json").write_text(
            json.dumps(scored, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        picked = choose_best(scored)
        gate_met = picked is not None
        if picked is None and scored:
            finite = [row for row in scored if _finite(row.get("e12"))]
            pool = finite or scored
            picked = dict(min(pool, key=lambda row: (
                -int(row.get("table_alive") or 0),
                float(row["e12"]) if _finite(row.get("e12")) else 1e9,
                int(row.get("env_steps") or 0),
            )))
        if picked is None:
            raise RuntimeError("没有可复核的检查点")
        picked["gate_met"] = bool(gate_met)
        self._install_best(picked)
        return picked

    def _fill_fast(self, candidates, ports, fast_eval_specs, run_jobs, write_episodes) -> None:
        missing = [row for row in candidates if not _finite(row.get("p_dv"))]
        if not missing:
            return
        jobs = []
        for candidate in missing:
            for spec in fast_eval_specs():
                jobs.append({
                    "checkpoint": candidate["checkpoint"],
                    "spec": spec,
                    "seed": int(spec["eval_seeds"][0]),
                })
        results = run_jobs(self.cfg, jobs, ports)
        grouped: dict[str, list] = {}
        for row in results:
            grouped.setdefault(str(row.get("checkpoint")), []).append(row)
        for candidate in missing:
            rows = grouped.get(str(candidate["checkpoint"]), [])
            if not rows:
                continue
            write_episodes(self.out_dir / Path(candidate["checkpoint"]).name / "val.csv", rows)
            summary = _fast_summary(rows)
            candidate["p_dv"] = summary["p_dv"]
            candidate["e4"] = summary["e4"]
            candidate["n_alive"] = summary["n_alive"]
            candidate["n_total"] = summary["n_total"]

    def _install_best(self, picked: dict) -> None:
        source = Path(picked["checkpoint"])
        dest = self.run_dir / "best"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source, dest)
        payload = {
            "checkpoint": str(source),
            "copied_to": str(dest),
            "iteration": int(picked.get("iteration") or 0),
            "env_steps": int(picked.get("env_steps") or 0),
            "e12": picked.get("e12"),
            "rel_ip": picked.get("rel_ip"),
            "rel_rmin": picked.get("rel_rmin"),
            "rel_rmax": picked.get("rel_rmax"),
            "rel_kappa": picked.get("rel_kappa"),
            "n_alive": int(picked.get("n_alive") or 0),
            "n_total": int(picked.get("n_total") or 0),
            "table_alive": int(picked.get("table_alive") or 0),
            "table_total": int(picked.get("table_total") or 0),
            "p_dv": picked.get("p_dv"),
            "two_phase_failed": int(picked.get("two_phase_failed") or 0),
            "gate_met": bool(picked.get("gate_met")),
            "source": picked.get("source", ""),
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
        (self.out_dir / "best.json").write_text(text, encoding="utf-8")
        (self.run_dir / "best.json").write_text(text, encoding="utf-8")
        print(
            f"best iteration={payload['iteration']} e12={payload['e12']} "
            f"gate={payload['gate_met']} pdv_gate={PDV_GATE}",
            flush=True)

    def _read_history(self) -> list[dict]:
        path = self.out_dir / "val_history.csv"
        if not path.is_file():
            return []
        with path.open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))


def _build_cfg(profile: str, run_dir: Path):
    import os

    from .profiles import apply_run_meta, build_config

    os.environ.pop("DINA_PLANT_ENDPOINTS", None)
    cfg = build_config(profile=profile, start_plants=False, record=False)
    apply_run_meta(cfg, run_dir)
    return cfg


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="14795 快验、早停，以及训练结束后的复核")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--endpoints", default="",
                        help="host:port 列表或 @登记目录。快验用 4 个，复核可传 36 个")
    parser.add_argument("--out", default="")
    parser.add_argument("--profile", default="full")
    parser.add_argument("--grid-every", type=int, default=0, help="保留参数，训练中不再跑网格")
    parser.add_argument("--val-split", default="fast", help="保留参数，快验固定为 fast")
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--all", action="store_true", help="不跳过积压的旧快验点")
    parser.add_argument("--confirm", action="store_true", help="训练停止后复核并写出 best")
    args = parser.parse_args(argv)

    import os

    from .multinode import endpoints_from_env, parse_endpoints

    endpoints = parse_endpoints(args.endpoints) if args.endpoints else endpoints_from_env(
        "DINA_EVAL_ENDPOINTS")
    if not endpoints and os.environ.get("DINA_PLANT_MODE", "") != "surrogate":
        raise SystemExit("评估节点没有 plant endpoint（--endpoints 或 DINA_EVAL_ENDPOINTS）")
    cfg = _build_cfg(args.profile, Path(args.run_dir))
    watcher = Watcher(cfg, Path(args.run_dir), endpoints,
                      Path(args.out) if args.out else None)
    if args.confirm:
        watcher.confirm(endpoints)
        return 0
    watcher.run(poll_s=args.poll_s, once=args.once, latest_only=not args.all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
