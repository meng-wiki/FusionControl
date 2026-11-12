"""Equal-weight average of four checkpoints for the fast eval from iteration 500.

Training is unchanged. Iterations 20-480 still score the raw checkpoint.
From iteration 500 the fast eval scores the policy weights at k-15, k-10,
k-5 and k, averaged with equal weights. E1, E3, best and P_ΔV are not
redefined here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SWA_FROM_ITER = 500
SWA_OFFSETS = (15, 10, 5, 0)
SWA_SUBDIR = "swa"
# r17 checkpoint_000103, iteration 520. Six digits, as recorded for the gate.
R17_BEST_E4_FINAL_TEXT = "0.025442"
PRECHECK_ITERS = (500, 520, 540, 560, 580, 600)
VERDICT_GO = "可开训"
VERDICT_RISK = "可开训但第 620 轮有风险"
VERDICT_STOP = "不开训"


def swa_member_iterations(iteration: int):
    """(k-15, k-10, k-5, k) at and after iteration 500. Earlier returns None."""
    iteration = int(iteration)
    if iteration < SWA_FROM_ITER:
        return None
    return tuple(iteration - int(offset) for offset in SWA_OFFSETS)


def swa_members(iteration: int, catalog: dict):
    """Checkpoint paths of the four members, in offset order. None if any is missing."""
    wanted = swa_member_iterations(iteration)
    if wanted is None:
        return None
    by_iter = {}
    for key, value in dict(catalog or {}).items():
        try:
            by_iter[int(key)] = value
        except (TypeError, ValueError):
            continue
    found = []
    for item in wanted:
        value = by_iter.get(int(item))
        if value in (None, ""):
            return None
        found.append(value)
    return tuple(found)


def swa_dir(run_dir, iteration: int) -> Path:
    """``run_dir/eval_node/swa/swa_iter######``. The name does not start with checkpoint_."""
    name = f"swa_iter{int(iteration):06d}"
    if name.startswith("checkpoint_"):
        raise RuntimeError(name)
    return Path(run_dir) / "eval_node" / SWA_SUBDIR / name


def swa_iteration_from_dir(path) -> int | None:
    name = Path(path).name
    prefix = "swa_iter"
    if not name.startswith(prefix):
        return None
    tail = name[len(prefix):]
    if len(tail) != 6 or not tail.isdigit():
        return None
    return int(tail)


def swa_confirm_catalog(catalog: dict, run_dir) -> dict:
    """Replace iterations >= 500 with the SWA directory. Drop a gap in the four members.

    The lookup uses the original catalog, so a replaced entry is not fed back
    into a later member list. This does not build the checkpoints.
    """
    raw = {}
    for key, value in dict(catalog or {}).items():
        try:
            raw[int(key)] = value
        except (TypeError, ValueError):
            continue
    swapped = dict(raw)
    for iteration in list(raw):
        if int(iteration) < SWA_FROM_ITER:
            continue
        members = swa_members(int(iteration), raw)
        if members is None:
            swapped.pop(int(iteration), None)
            continue
        swapped[int(iteration)] = str(swa_dir(run_dir, int(iteration)))
    return swapped


def _as_weight(value, key: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object or not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"权重 {key} 不是数值数组，dtype={array.dtype}")
    return array


def average_weights(members: list[dict]) -> dict:
    """Equal-weight mean. Keys, shapes and dtypes must match.

    Values are summed in member order in float64, divided by the member
    count, then cast back to the original dtype.
    """
    if not members:
        raise ValueError("没有可平均的权重")
    first = members[0]
    if not isinstance(first, dict):
        raise TypeError("权重必须是字典")
    keys = list(first.keys())
    for index, weights in enumerate(members):
        if not isinstance(weights, dict):
            raise TypeError(f"第 {index} 个成员的权重必须是字典")
        if list(weights.keys()) != keys:
            raise ValueError(
                f"权重键不一致: 成员 0 为 {keys}，成员 {index} 为 {list(weights.keys())}")
    averaged = {}
    count = len(members)
    for key in keys:
        arrays = [_as_weight(weights[key], key) for weights in members]
        reference = arrays[0]
        for index, array in enumerate(arrays[1:], start=1):
            if array.shape != reference.shape:
                raise ValueError(
                    f"权重 {key} 形状不一致: 成员 0 为 {reference.shape}，"
                    f"成员 {index} 为 {array.shape}")
            if array.dtype != reference.dtype:
                raise ValueError(
                    f"权重 {key} dtype 不一致: 成员 0 为 {reference.dtype}，"
                    f"成员 {index} 为 {array.dtype}")
        total = np.array(reference, dtype=np.float64, copy=True)
        for array in arrays[1:]:
            total += np.asarray(array, dtype=np.float64)
        averaged[key] = (total / count).astype(reference.dtype, copy=False)
    return averaged


def _member_record(members) -> list[str]:
    return [str(Path(member).expanduser().resolve()) for member in members]


def _policy_dir(member) -> Path:
    return Path(member) / "policies" / "default_policy"


def _unwrap_policy(loaded):
    if isinstance(loaded, dict):
        if "default_policy" in loaded:
            return loaded["default_policy"]
        if len(loaded) == 1:
            return next(iter(loaded.values()))
        raise RuntimeError(f"检查点里有多份策略: {sorted(loaded)}")
    return loaded


def _default_load_policy(path: Path):
    from ray.rllib.policy.policy import Policy

    return _unwrap_policy(Policy.from_checkpoint(str(path)))


def build_swa_checkpoint(members, out_dir, *, load_policy=None) -> Path:
    """Average ``members`` into ``out_dir/policies/default_policy``.

    When ``out_dir`` already exists and ``swa_members.json`` lists the same
    members, in the same order, return without loading again.
    """
    members = [Path(member) for member in members]
    if not members:
        raise ValueError("没有可平均的检查点")
    out_dir = Path(out_dir)
    record = _member_record(members)
    note = out_dir / "swa_members.json"
    if out_dir.is_dir() and note.is_file():
        try:
            previous = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
        if previous == record:
            return out_dir
    if load_policy is None:
        from .asymmetric_critic import ensure_registered
        from .evaluate_suite import ensure_rllib_loaded

        ensure_rllib_loaded()
        ensure_registered()
        load_policy = _default_load_policy
    policies = [load_policy(_policy_dir(member)) for member in members]
    averaged = average_weights([policy.get_weights() for policy in policies])
    last = policies[-1]
    last.set_weights(averaged)
    dest = out_dir / "policies" / "default_policy"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last.export_checkpoint(str(dest))
    note.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def iteration_catalog(run_dir) -> tuple[dict, dict]:
    """Return (name -> meta, iteration -> checkpoint path). Read-only."""
    from .eval_watcher import find_checkpoints, load_catalog

    by_name = load_catalog(Path(run_dir))
    catalog = {}
    for path in find_checkpoints(Path(run_dir)):
        meta = by_name.get(path.name) or {}
        if "iteration" in meta:
            catalog[int(meta["iteration"])] = str(path)
    return by_name, catalog


def _finite(value) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and abs(number) != float("inf")


def _history_row_to_note(row: dict) -> dict:
    env_steps = int(float(row["env_steps"])) if _finite(row.get("env_steps")) else 0
    iteration = int(float(row["iteration"]))
    n_alive = int(float(row["n_alive"])) if _finite(row.get("n_alive")) else 0
    n_total = int(float(row["n_total"])) if _finite(row.get("n_total")) else 4
    n_disrupt = int(float(row["n_disrupt"])) if _finite(row.get("n_disrupt")) else 0
    e4 = float(row["e4"]) if _finite(row.get("e4")) else float("nan")
    return {
        "env_steps": env_steps,
        "iteration": iteration,
        "e4": e4,
        "n_alive": n_alive,
        "n_total": n_total,
        "n_disrupt": n_disrupt,
    }


def replay_note(history_rows, swa_rows, *, lo: int = 20, hi: int = 480) -> dict:
    """Replay r17 iterations ``lo``..``hi`` unchanged, then the SWA rows."""
    from .selection import empty_fast_state, note_fast_eval

    state = None
    used = 0
    for row in history_rows:
        try:
            iteration = int(float(row.get("iteration")))
        except (TypeError, ValueError):
            continue
        if iteration < int(lo) or iteration > int(hi):
            continue
        noted = _history_row_to_note(row)
        state = note_fast_eval(state, **noted)
        used += 1
    at_raw_end = dict(state or empty_fast_state())
    trace = []
    for row in swa_rows:
        noted = _history_row_to_note(row)
        state = note_fast_eval(state, **noted)
        trace.append({
            "iteration": noted["iteration"],
            "e4": noted["e4"],
            "n_alive": noted["n_alive"],
            "n_disrupt": noted["n_disrupt"],
            "e1_streak": int(state.get("e1_streak") or 0),
            "e3_streak": int(state.get("e3_streak") or 0),
            "rule": state.get("rule") or "",
            "best_e4": state.get("best_e4"),
            "best_iteration": state.get("best_iteration"),
        })
    final = dict(state or empty_fast_state())
    final["raw_rows"] = used
    final["at_iteration_480"] = {
        "rule": at_raw_end.get("rule") or "",
        "e1_streak": int(at_raw_end.get("e1_streak") or 0),
        "e3_streak": int(at_raw_end.get("e3_streak") or 0),
        "best_e4": at_raw_end.get("best_e4"),
        "best_iteration": at_raw_end.get("best_iteration"),
    }
    final["trace"] = trace
    final["verdict"] = precheck_verdict(final)
    return final


def precheck_verdict(state: dict) -> str:
    """The three precheck outcomes. Do not relax the window or the weights."""
    rule = str(state.get("rule") or "")
    streak = int(state.get("e1_streak") or 0)
    if rule in ("E1", "E3"):
        return VERDICT_STOP
    if rule == "" and streak <= 4:
        return VERDICT_GO
    if rule == "" and streak == 5:
        return VERDICT_RISK
    return VERDICT_STOP


def _exported_weight_delta(raw_checkpoint, swa_dir_path) -> float:
    """Max abs difference between a raw policy and the exported SWA policy."""
    from .asymmetric_critic import ensure_registered
    from .evaluate_suite import ensure_rllib_loaded

    ensure_rllib_loaded()
    ensure_registered()
    left = _default_load_policy(_policy_dir(raw_checkpoint)).get_weights()
    right = _default_load_policy(_policy_dir(swa_dir_path)).get_weights()
    if list(left.keys()) != list(right.keys()):
        return float("inf")
    worst = 0.0
    for key in left:
        original = np.asarray(left[key])
        exported = np.asarray(right[key])
        if original.shape != exported.shape or original.dtype != exported.dtype:
            return float("inf")
        if original.size == 0:
            continue
        gap = float(np.max(np.abs(original.astype(np.float64) - exported.astype(np.float64))))
        if gap > worst:
            worst = gap
    return worst


def e4_text(value, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def e4_matches_reference(value, text: str = R17_BEST_E4_FINAL_TEXT) -> bool:
    return e4_text(value) == str(text)


def _read_history(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _summary_row(iteration: int, env_steps, summary: dict, checkpoint: Path, members) -> dict:
    return {
        "iteration": int(iteration),
        "env_steps": env_steps,
        "e4": summary.get("e4"),
        "rel_ip": summary.get("rel_ip"),
        "rel_rmin": summary.get("rel_rmin"),
        "rel_rmax": summary.get("rel_rmax"),
        "rel_kappa": summary.get("rel_kappa"),
        "n_alive": summary.get("n_alive"),
        "n_total": summary.get("n_total"),
        "p_dv": summary.get("p_dv"),
        "n_disrupt": summary.get("n_disrupt"),
        "checkpoint": str(checkpoint),
        "members": ";".join(str(Path(member)) for member in members),
    }


def _run_fast(cfg, checkpoint: Path, endpoints) -> dict:
    from .eval_watcher import _fast_summary, disruption_count
    from .evaluate_suite import run_suite

    rows = run_suite(cfg, str(checkpoint), split="fast", ports=list(endpoints))
    summary = _fast_summary(rows)
    summary["n_disrupt"] = disruption_count(rows)
    summary["rows"] = rows
    return summary


def _write_precheck_csv(path: Path, rows: list[dict]) -> None:
    fields = (
        "iteration", "env_steps", "e4",
        "rel_ip", "rel_rmin", "rel_rmax", "rel_kappa",
        "n_alive", "n_total", "p_dv", "n_disrupt",
        "checkpoint", "members",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_selfcheck(run_dir, out_dir, endpoints, iteration: int = 520) -> dict:
    """One-member SWA of ``iteration``. Its ē4 must match the r17 digits 0.025442."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_name, catalog = iteration_catalog(run_dir)
    raw = catalog.get(int(iteration))
    if not raw:
        raise SystemExit(f"catalog 里没有第 {iteration} 轮")
    dest = out_dir / "selfcheck" / f"swa_iter{int(iteration):06d}"
    if dest.exists():
        note = dest / "swa_members.json"
        if note.is_file():
            note.unlink()
    built = build_swa_checkpoint([raw], dest)
    delta = _exported_weight_delta(raw, built)
    if delta != 0.0:
        raise SystemExit(f"单成员平均与原检查点权重不一致，最大绝对差 {delta}，不跑快验")
    from .eval_watcher import _build_cfg

    cfg = _build_cfg("full", run_dir)
    summary = _run_fast(cfg, built, endpoints)
    text = e4_text(summary["e4"]) if summary["n_alive"] == 4 else ""
    meta = by_name.get(Path(raw).name) or {}
    payload = {
        "iteration": int(iteration),
        "checkpoint": str(raw),
        "swa": str(built),
        "e4": summary.get("e4"),
        "e4_text": text,
        "reference": R17_BEST_E4_FINAL_TEXT,
        "match": text == R17_BEST_E4_FINAL_TEXT,
        "n_alive": summary.get("n_alive"),
        "n_total": summary.get("n_total"),
        "p_dv": summary.get("p_dv"),
        "n_disrupt": summary.get("n_disrupt"),
        "rel_ip": summary.get("rel_ip"),
        "rel_rmin": summary.get("rel_rmin"),
        "rel_rmax": summary.get("rel_rmax"),
        "rel_kappa": summary.get("rel_kappa"),
        "env_steps": meta.get("env_steps"),
        "episodes": [
            {
                "start_ms": row.get("start_ms"),
                "eval_seed": row.get("eval_seed"),
                "e_bar": row.get("e_bar"),
                "survive_full": row.get("survive_full"),
            }
            for row in summary.get("rows") or []
        ],
    }
    (out_dir / "selfcheck.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "iteration", "e4", "e4_text", "reference", "match", "n_alive", "p_dv",
    )}, ensure_ascii=False, default=str), flush=True)
    if not payload["match"]:
        raise SystemExit(
            f"单成员自检 ē4={payload['e4']}，六位是 {text!r}，不是 {R17_BEST_E4_FINAL_TEXT}")
    return payload


def run_precheck(run_dir, iters, out_dir, endpoints) -> dict:
    """Build one SWA per iteration, run the fast eval once, replay note_fast_eval."""
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_name, catalog = iteration_catalog(run_dir)
    from .eval_watcher import _build_cfg

    cfg = _build_cfg("full", run_dir)
    written = []
    for iteration in iters:
        members = swa_members(int(iteration), catalog)
        if members is None:
            raise SystemExit(f"第 {iteration} 轮 SWA 成员不齐，不改窗口")
        dest = out_dir / f"swa_iter{int(iteration):06d}"
        built = build_swa_checkpoint(members, dest)
        summary = _run_fast(cfg, built, endpoints)
        meta = by_name.get(Path(members[-1]).name) or {}
        row = _summary_row(
            int(iteration), meta.get("env_steps"), summary, built, members)
        written.append(row)
        print(json.dumps({
            "iteration": row["iteration"],
            "e4": row["e4"],
            "rel": [row["rel_ip"], row["rel_rmin"], row["rel_rmax"], row["rel_kappa"]],
            "n_alive": row["n_alive"],
            "p_dv": row["p_dv"],
            "n_disrupt": row["n_disrupt"],
        }, ensure_ascii=False, default=str), flush=True)
    csv_path = out_dir / "swa_precheck.csv"
    _write_precheck_csv(csv_path, written)
    history = _read_history(run_dir / "eval_node" / "val_history.csv")
    state = replay_note(history, written)
    state["csv"] = str(csv_path)
    state["swa"] = [
        {"iteration": row["iteration"], "e4": row["e4"], "n_alive": row["n_alive"]}
        for row in written
    ]
    state_path = out_dir / "swa_precheck_state.json"
    state_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "rule": state.get("rule") or "",
        "e1_streak": state.get("e1_streak"),
        "e3_streak": state.get("e3_streak"),
        "best_e4": state.get("best_e4"),
        "best_iteration": state.get("best_iteration"),
        "verdict": state.get("verdict"),
        "csv": str(csv_path),
    }, ensure_ascii=False, default=str), flush=True)
    return state


def _parse_iters(text: str) -> list[int]:
    return [int(item) for item in str(text).split(",") if item.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="第 500 轮起的 SWA 快验")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pre = sub.add_parser("precheck", help="造 SWA、跑快验、回放 note_fast_eval")
    pre.add_argument("--run-dir", required=True)
    pre.add_argument("--iters", default=",".join(str(item) for item in PRECHECK_ITERS))
    pre.add_argument("--out", required=True)
    pre.add_argument("--endpoints", required=True)

    check = sub.add_parser("selfcheck", help="只用一个成员的 SWA，核对 ē4")
    check.add_argument("--run-dir", required=True)
    check.add_argument("--iter", dest="iteration", type=int, default=520)
    check.add_argument("--out", required=True)
    check.add_argument("--endpoints", required=True)

    args = parser.parse_args(argv)
    from .multinode import parse_endpoints

    endpoints = parse_endpoints(args.endpoints)
    if len(endpoints) < 4:
        raise SystemExit(f"快验需要 4 个 endpoint，得到 {len(endpoints)}")
    if args.cmd == "selfcheck":
        run_selfcheck(args.run_dir, args.out, endpoints, iteration=int(args.iteration))
        return 0
    run_precheck(args.run_dir, _parse_iters(args.iters), args.out, endpoints)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
