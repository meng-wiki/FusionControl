"""Chinese diagnostic figures for the 20561 round-13 run.

The axis is environment steps in thousands. A 20-iteration mean is the solid
line and the raw value is a thin pale line. Vertical dashes mark 200,000
(E1/E3), 280,000 (the schedule reaches its end) and D (learning-rate decay).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .curriculum import STARTS
from .references import TRAIN_SHOTS

FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
_MARKS = ((200.0, "20 万"), (280.0, "28 万"))
_CHANNELS = (("ip", "Ip"), ("rmin", "Rmin"), ("rmax", "Rmax"), ("kappa", "κ"))
_PAIRS = ("CS", "PF1-2", "PF3-4", "PF5-6", "PF7-8", "PF9-10")


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _col(rows, key) -> np.ndarray:
    out = []
    for row in rows:
        try:
            value = float(row.get(key, "nan"))
        except (TypeError, ValueError):
            value = float("nan")
        out.append(value)
    return np.asarray(out, dtype=float)


def _steps(rows) -> np.ndarray:
    return _col(rows, "env_steps") / 1000.0


def _smooth(values, window: int = 20) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return data
    out = np.full(data.shape, np.nan)
    for index in range(data.size):
        piece = data[max(0, index - window + 1):index + 1]
        piece = piece[np.isfinite(piece)]
        if piece.size:
            out[index] = float(piece.mean())
    return out


def _use_font(out_dir: Path) -> None:
    plt.rcParams["axes.unicode_minus"] = False
    if Path(FONT_PATH).is_file():
        font_manager.fontManager.addfont(FONT_PATH)
        name = font_manager.FontProperties(fname=FONT_PATH).get_name()
        plt.rcParams["font.family"] = name
        return
    note = out_dir / "字体.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("未找到文泉驿微米黑，已退回 DejaVu Sans\n", encoding="utf-8")
    plt.rcParams["font.family"] = "DejaVu Sans"


def _decay_mark(rows, run_dir: Path) -> float | None:
    values = _col(rows, "lr_decay_start")
    finite = values[np.isfinite(values)]
    if finite.size:
        return float(finite[-1]) / 1000.0
    path = Path(run_dir) / "schedule.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = float(payload.get("lr_decay_start"))
    except (OSError, TypeError, ValueError):
        return None
    if raw != raw:
        return None
    return raw / 1000.0


def _marks(ax, decay_k: float | None) -> None:
    for position, label in _MARKS:
        ax.axvline(position, color="0.45", linestyle="--", linewidth=0.8)
        ax.text(position, 0.98, label, transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=7, color="0.35")
    if decay_k is not None:
        ax.axvline(decay_k, color="C3", linestyle="--", linewidth=0.8)
        ax.text(decay_k, 0.02, "D", transform=ax.get_xaxis_transform(),
                ha="left", va="bottom", fontsize=8, color="C3")


def _legend(ax, **kwargs) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(**kwargs)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    tmp = path.with_name(path.name + ".tmp")
    fig.savefig(tmp, dpi=120, format="png")
    plt.close(fig)
    os.replace(tmp, path)
    return path


def _pair(ax, x, rows, key, label, color=None):
    y = _col(rows, key)
    ax.plot(x, y, color=color, linewidth=0.7, alpha=0.35)
    ax.plot(x, _smooth(y), color=color, linewidth=1.5, label=label)


def plot_zh(run_dir) -> list[str]:
    """Write the Chinese figures. Returns the paths that were written."""
    run_dir = Path(run_dir)
    rows = _read(run_dir / "diag.csv")
    if not rows:
        return []
    out = run_dir / "figures_zh"
    _use_font(out)
    x = _steps(rows)
    decay = _decay_mark(rows, run_dir)
    val = _read(run_dir / "eval_node" / "val_history.csv")
    control = _read(run_dir / "eval_node" / "val_history_train_shot.csv")
    ext = _read(run_dir / "eval_node" / "val_history_ext1200.csv")
    written = [
        _reward(out / "01_reward.png", x, rows, decay),
        _entropy(out / "02_entropy.png", x, rows, decay),
        _kl(out / "03_kl.png", x, rows, decay),
        _value(out / "04_value_loss.png", x, rows, decay),
        _disruption(out / "05_disruption.png", x, rows, decay),
        _train_error(out / "06_rel_error_train.png", x, rows, decay),
        _val_error(out / "07_rel_error_val.png", val, decay),
        _schedule(out / "08_schedule.png", x, rows, decay),
        _survival(out / "09_survival.png", x, rows, val, control, decay, ext),
        _flat_bias(out / "10_flat_bias.png", x, rows, val, control, decay),
    ]
    if ext:
        written.append(_ext1200(out / "11_ext1200.png", ext, decay))
    return [str(path) for path in written]


def snapshot_zh(run_dir, iteration) -> str:
    """Copy the current Chinese figures under the round-13 results root."""
    src = Path(run_dir) / "figures_zh"
    pngs = sorted(path for path in src.glob("*.png") if path.is_file())
    if not pngs or iteration in (None, ""):
        return ""
    try:
        label = int(float(iteration))
    except (TypeError, ValueError):
        return ""
    root = os.environ.get("DINA_RESULTS_DIR", "").strip()
    base = Path(root) if root else Path("/home/nkuai/data/workarea/dina-20561-r13-results")
    dest = base / "figures_zh_snapshots" / f"iter{label}"
    dest.mkdir(parents=True, exist_ok=True)
    for path in pngs:
        target = dest / path.name
        tmp = target.with_name(path.name + ".tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, target)
    return str(dest)


def _reward(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "return_mean", "回合回报")
    ax.set_ylabel("回合回报")
    right = ax.twinx()
    _pair(right, x, rows, "percent_reward", "每步跟踪分", "C1")
    _pair(right, x, rows, "bias_pen_mean", "偏差项每步扣分", "C3")
    right.set_ylabel("每步分数")
    _marks(ax, decay)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title("训练回报与每步奖励")
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="upper right", fontsize=8)
    return _save(fig, path)


def _entropy(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "entropy", "熵")
    ax.set_ylabel("熵")
    right = ax.twinx()
    for index, name in enumerate(_PAIRS):
        right.plot(x, _smooth(_col(rows, f"action_std_{index}")), linewidth=1.1, label=name)
    right.set_ylabel("动作标准差")
    _marks(ax, decay)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title("策略熵与动作标准差")
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="upper right", fontsize=7, ncol=2)
    return _save(fig, path)


def _kl(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "kl", "KL")
    ax.axhline(0.01, color="0.35", linestyle="--", linewidth=0.9, label="目标 0.01")
    ax.set_ylabel("KL")
    right = ax.twinx()
    _pair(right, x, rows, "cur_kl_coeff", "KL 系数", "C1")
    right.set_ylabel("KL 系数")
    _marks(ax, decay)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title("PPO KL 散度与 KL 系数")
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="upper right", fontsize=8)
    return _save(fig, path)


def _value(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "vf_loss", "价值损失")
    ax.set_yscale("log")
    ax.set_ylabel("价值损失")
    right = ax.twinx()
    _pair(right, x, rows, "vf_explained_var", "解释方差", "C1")
    right.set_ylabel("解释方差")
    _marks(ax, decay)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title("价值函数损失与解释方差")
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="upper right", fontsize=8)
    return _save(fig, path)


def _disruption(path, x, rows, decay):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    for key, label in (
            ("disrupt_rate", "破裂率"),
            ("coil_limit_rate", "线圈超限率"),
            ("plant_error_rate", "plant_error 率"),
            ("fail_rate", "未存活率")):
        _pair(axes[0], x, rows, key, label)
    axes[0].set_ylabel("比例")
    _legend(axes[0], fontsize=7, ncol=2)
    axes[0].set_title("破裂率与终止原因")
    for shot in TRAIN_SHOTS:
        _pair(axes[1], x, rows, f"fail_rate_shot_{shot}", f"炮 {shot}")
    for start in STARTS:
        axes[1].plot(x, _smooth(_col(rows, f"fail_rate_start_{start}")),
                     linewidth=1.1, linestyle="--", label=f"起点 {start}")
    right = axes[1].twinx()
    fail_660 = _col(rows, "fail_ms_p50_start_660")
    right.plot(x, fail_660, color="0.15", linewidth=1.6, label="660 失败时刻中位数")
    right.set_ylabel("660 失败时刻中位数 (ms)")
    axes[1].set_ylabel("未存活率")
    _legend(axes[1], fontsize=7, ncol=4)
    _legend(right, fontsize=7, loc="lower right")
    _marks(axes[0], decay)
    _marks(axes[1], decay)
    axes[1].set_xlabel("环境步数（千步），训练回合 200 步")
    return _save(fig, path)


def _train_error(path, x, rows, decay):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), _CHANNELS):
        _pair(ax, x, rows, f"rel_flat_table_{key}", "表任务")
        _pair(ax, x, rows, f"rel_flat_two_phase_{key}", "两段式", "C1")
        ax.axhline(0.035, color="0.35", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        _legend(ax, fontsize=7)
        _marks(ax, decay)
    axes[1, 0].set_xlabel("环境步数（千步），训练回合 200 步")
    axes[1, 1].set_xlabel("环境步数（千步），训练回合 200 步")
    fig.suptitle("训练平顶四路相对误差")
    return _save(fig, path)


def _alive_mask(rows) -> np.ndarray:
    alive = []
    for row in rows:
        try:
            got = int(float(row.get("n_alive") or 0))
            total = int(float(row.get("n_total") or 0))
        except (TypeError, ValueError):
            got, total = 0, 0
        alive.append(got == 4 and total == 4)
    return np.asarray(alive, dtype=bool)


def _val_error(path, rows, decay):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    if rows:
        x = _col(rows, "env_steps") / 1000.0
        alive = _alive_mask(rows)
        e4 = _col(rows, "e4")
        axes[0].plot(x[alive], e4[alive], "o", label="ē4（4/4）")
        if np.any(~alive):
            axes[0].plot(x[~alive], np.zeros(np.count_nonzero(~alive)), "x",
                         color="C3", label="非 4/4")
        for key, label, style in (
            ("e3_700_720_740", "ē3（700/720/740）", "--"),
            ("e2_700_740", "ē2（700/740）", "-."),
        ):
            y = _col(rows, key)
            mask = np.isfinite(y)
            if np.any(mask):
                axes[0].plot(x[mask], y[mask], "o", linestyle=style, label=label)
        best_iter = ""
        best_e = float("nan")
        for row in rows:
            try:
                value = float(row.get("best_e4", "nan"))
            except (TypeError, ValueError):
                continue
            if value == value:
                best_e = value
                best_iter = row.get("best_iteration", "")
        if best_e == best_e:
            axes[0].axhline(best_e, color="C2", linewidth=0.8, label=f"best 第 {best_iter} 轮")
            axes[0].axhline(0.98 * best_e, color="C2", linestyle=":", linewidth=0.8,
                            label="0.98×best")
        for key, label in (("rel_ip", "Ip"), ("rel_rmin", "Rmin"),
                           ("rel_rmax", "Rmax"), ("rel_kappa", "κ")):
            y = _col(rows, key)
            axes[1].plot(x[alive], y[alive], "o-", label=label)
        if np.any(~alive):
            axes[1].plot(x[~alive], np.zeros(np.count_nonzero(~alive)), "x", color="0.4")
    axes[0].axhline(0.035, color="0.35", linestyle="--", linewidth=0.8, label="0.035")
    axes[0].set_ylabel("ē4")
    axes[0].set_title("快验（起点起 200 步）")
    _legend(axes[0], fontsize=7)
    axes[1].set_ylabel("相对误差")
    _legend(axes[1], fontsize=7, ncol=4)
    axes[1].set_xlabel("环境步数（千步）")
    _marks(axes[0], decay)
    _marks(axes[1], decay)
    return _save(fig, path)


def _schedule(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    _pair(ax, x, rows, "offset_amp", "偏移倍率")
    ax.set_ylabel("偏移倍率")
    right = ax.twinx()
    _pair(right, x, rows, "terminal_penalty", "终止惩罚", "C1")
    right.set_ylabel("终止惩罚")
    third = ax.twinx()
    third.spines["right"].set_position(("axes", 1.12))
    y = _col(rows, "lr")
    third.plot(x, y, color="C2", linewidth=0.7, alpha=0.35)
    third.plot(x, _smooth(y), color="C2", linewidth=1.5, label="学习率")
    third.set_yscale("log")
    third.set_ylabel("学习率")
    _marks(ax, decay)
    ax.axvline(280.0, color="0.45", linestyle="--", linewidth=0.8)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title("难度进度与学习率")
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="center left", fontsize=8)
    _legend(third, loc="upper right", fontsize=8)
    return _save(fig, path)


def _survival_points(ax, rows, prefix: str):
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    for start in STARTS:
        y = []
        for row in rows:
            try:
                failed = float(row.get(f"n_fail_{start}", "nan"))
            except (TypeError, ValueError):
                failed = float("nan")
            y.append(1.0 if failed == 0.0 else (0.0 if failed == failed else float("nan")))
        ax.plot(x, y, "o", label=f"{prefix} {start}")


def _survival(path, x, rows, val, control, decay, ext=None):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=False)
    _pair(axes[0], x, rows, "episode_len_mean", "平均长度")
    right = axes[0].twinx()
    _pair(right, x, rows, "full_horizon_frac", "活满比例", "C1")
    _pair(right, x, rows, "reach_800_frac", "活过 800 ms", "C2")
    right.set_ylabel("比例")
    axes[0].set_ylabel("步数")
    axes[0].set_title("存活情况")
    _legend(axes[0], loc="upper left", fontsize=7)
    _legend(right, loc="upper right", fontsize=7)
    _marks(axes[0], decay)
    axes[0].set_xlabel("环境步数（千步），训练回合 200 步")
    _survival_points(axes[1], val, "14795")
    _survival_points(axes[1], control, "训练炮")
    _ext_survival_points(axes[1], ext)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_ylabel("该起点是否活满")
    axes[1].set_xlabel("环境步数（千步）")
    _legend(axes[1], fontsize=7, ncol=4)
    _marks(axes[1], decay)
    return _save(fig, path)


def _ext_survival_points(ax, rows):
    """Hollow points: the same four starts rolled to 1200 ms. Diagnostic only."""
    if not rows:
        return
    grouped = {}
    for row in rows:
        try:
            step = float(row.get("env_steps"))
            start = int(float(row.get("start_ms")))
            alive = float(row.get("alive_1200"))
        except (TypeError, ValueError):
            continue
        if step == step:
            grouped.setdefault(start, []).append((step / 1000.0, 1.0 if alive == 1.0 else 0.0))
    for start, points in grouped.items():
        xs = [item[0] for item in points]
        ys = [item[1] for item in points]
        ax.plot(xs, ys, "o", markerfacecolor="none", markeredgewidth=1.2,
                label=f"1200 ms {start}")


def _by_step(rows, key) -> dict:
    found = {}
    for row in rows or []:
        try:
            step = float(row.get("env_steps"))
            value = float(row.get(key, "nan"))
        except (TypeError, ValueError):
            continue
        if step == step:
            found[step] = value
    return found


def _aligned(val, other, key) -> np.ndarray:
    table = _by_step(other, key)
    out = []
    for row in val or []:
        try:
            step = float(row.get("env_steps"))
        except (TypeError, ValueError):
            out.append(float("nan"))
            continue
        out.append(table.get(step, float("nan")))
    return np.asarray(out, dtype=float)


def _flat_bias(path, x, rows, val, control, decay):
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=False)
    if val:
        vx = _col(val, "env_steps") / 1000.0
        for start in STARTS:
            axes[0].plot(vx, _col(val, f"bias_kappa_flat_{start}"), "o-", label=f"14795 κ {start}")
            axes[0].plot(vx, _col(val, f"bias_rmax_flat_{start}"), "s--", label=f"14795 Rmax {start} mm")
        train_k = _aligned(val, control, "bias_kappa_flat")
        train_r = _aligned(val, control, "bias_rmax_flat_mm")
        axes[0].plot(vx, train_k, color="0.25", linewidth=2.4, label="训练炮 κ")
        axes[0].plot(vx, train_r, color="0.45", linewidth=2.4, linestyle="--", label="训练炮 Rmax mm")
        axes[0].plot(vx, _col(val, "bias_kappa_flat") - train_k, color="0.25",
                     linewidth=1.0, linestyle=":", label="κ 差（14795 − 训练炮）")
        axes[0].plot(vx, _col(val, "bias_rmax_flat_mm") - train_r, color="0.45",
                     linewidth=1.0, linestyle=":", label="Rmax 差（14795 − 训练炮）mm")
    axes[0].axhline(0.0, color="black", linewidth=1.4)
    axes[0].set_title("快验平顶 κ 与 Rmax 偏差（800 ms 到各条终点，目标 − 实测，负数为偏高）")
    axes[0].set_ylabel("目标 − 实测")
    _legend(axes[0], fontsize=7, ncol=4)
    axes[0].set_xlabel("环境步数（千步）")
    _marks(axes[0], decay)
    _pair(axes[1], x, rows, "bias_m_abs_kappa", "训练 |m_κ|")
    _pair(axes[1], x, rows, "bias_m_abs_rmax", "训练 |m_Rmax|", "C1")
    axes[1].set_ylabel("偏差项均值绝对值")
    _legend(axes[1], fontsize=8)
    axes[1].set_xlabel("环境步数（千步）")
    _marks(axes[1], decay)
    return _save(fig, path)


def _cause_color(kind: str, alive: bool) -> str:
    if alive:
        return "C2"
    text = str(kind or "")
    if text.startswith("线圈超限") and "CS" in text:
        return "C0"
    if text.startswith("线圈超限"):
        return "C1"
    if text.startswith("破裂") or text == "":
        return "C3"
    return "0.35"


def _ext1200(path, rows, decay):
    """Death time and the three-part ē of the 1200 ms diagnostic roll."""
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True)
    axes[0].axhspan(860, 940, color="0.85", zorder=0, label="训练段终点 860–940 ms")
    markers = {660: "o", 700: "s", 720: "^", 740: "D"}
    seen = set()
    for row in rows:
        try:
            step = float(row.get("env_steps")) / 1000.0
            start = int(float(row.get("start_ms")))
            alive = int(float(row.get("alive_1200") or 0)) == 1
        except (TypeError, ValueError):
            continue
        if step != step:
            continue
        if alive:
            death = 1200.0
        else:
            try:
                death = float(row.get("death_ms"))
            except (TypeError, ValueError):
                death = float("nan")
        kind = str(row.get("fail_kind") or "")
        color = _cause_color(kind, alive)
        label_key = ("活到 1200", color) if alive else (kind or "破裂", color)
        label = ""
        if label_key not in seen:
            seen.add(label_key)
            label = label_key[0]
        axes[0].scatter(
            [step], [death], c=color, marker=markers.get(start, "o"),
            s=28, zorder=3, label=label or None)
    axes[0].set_ylabel("死亡时刻 (ms)")
    axes[0].set_ylim(600, 1250)
    axes[0].set_title("滚到 1200 ms（只作诊断，不参与早停）")
    _legend(axes[0], fontsize=7, ncol=3)
    _marks(axes[0], decay)
    grouped = {}
    for row in rows:
        try:
            step = float(row.get("env_steps"))
        except (TypeError, ValueError):
            continue
        if step != step:
            continue
        bucket = grouped.setdefault(step, {"e_200": [], "e_flat_out": [], "e_down": []})
        for key in bucket:
            try:
                value = float(row.get(key, "nan"))
            except (TypeError, ValueError):
                value = float("nan")
            if value == value:
                bucket[key].append(value)
    if grouped:
        steps = sorted(grouped)
        x = np.asarray(steps, dtype=float) / 1000.0
        for key, label, color in (
            ("e_200", "200 步段", "C0"),
            ("e_flat_out", "段外平顶到 1100", "C1"),
            ("e_down", "降段", "C3"),
        ):
            y = [float(np.mean(grouped[step][key])) if grouped[step][key] else float("nan")
                 for step in steps]
            axes[1].plot(x, y, "o-", color=color, label=label)
    axes[1].set_ylabel("ē")
    axes[1].set_xlabel("环境步数（千步）")
    axes[1].set_title("三段 ē（只作诊断，不参与早停）")
    _legend(axes[1], fontsize=8)
    _marks(axes[1], decay)
    return _save(fig, path)
