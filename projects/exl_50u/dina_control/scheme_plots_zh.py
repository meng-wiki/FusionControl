"""Chinese diagnostic figures for the 20561 round-20 run.

The axis is environment steps in thousands. A 20-iteration mean is the solid
line and the raw value is a thin pale line. Vertical dashes mark 200,000
(E1/E3), 280,000 (the schedule reaches its end) and D (learning-rate decay).
A solid line at the learning-rate drop (0.768 of budget B) marks that drop.
On the fast-eval and flat-bias figures the same step is labeled "积分列退出
CAPS". r16 and r17 curves are read-only; a missing file draws nothing. ē4 is
only a 5/5 fast eval. Any other row is a cross at 0, and the 1200 ms segment
errors are not ē4.
"""
from __future__ import annotations

import contextvars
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
R13_VAL_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r13-results/DINA_RAY/"
    "p20561r13_s0_94af775a/eval_node/val_history.csv"
)
R14_VAL_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r14-results/DINA_RAY/"
    "p20561r14_s0_d37bea12/eval_node/val_history.csv"
)
R16_DIAG = Path(
    "/home/nkuai/data/workarea/dina-20561-r16-results/DINA_RAY/"
    "p20561r16_s0_f33198d5/diag.csv"
)
R16_VAL_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r16-results/DINA_RAY/"
    "p20561r16_s0_f33198d5/eval_node/val_history.csv"
)
R17_DIAG = Path(
    "/home/nkuai/data/workarea/dina-20561-r17-results/DINA_RAY/"
    "p20561r17_s0_31830909/diag.csv"
)
R17_VAL_HISTORY = Path(
    "/home/nkuai/data/workarea/dina-20561-r17-results/DINA_RAY/"
    "p20561r17_s0_31830909/eval_node/val_history.csv"
)
REWARD_TITLE = "r20 = r19 + 第 481 轮起策略使用 z_κ"
E4_LEGEND = "ē4（5/5）"
FAST_EVAL_FIGURES = (
    "01_reward.png",
    "02_entropy.png",
    "05_disruption.png",
    "07_rel_error_val.png",
    "10_flat_bias.png",
)
# Table target minus the 14795 experimental Rmax at the four starts, mm.
_RMAX_MISMATCH_MM = ((660, -203.0), (700, -143.0), (720, -110.0), (740, -110.0))
_MARKS = ((200.0, "20 万"), (280.0, "28 万"))
_CHANNELS = (("ip", "Ip"), ("rmin", "Rmin"), ("rmax", "Rmax"), ("kappa", "κ"))
_PAIRS = ("CS", "PF1-2", "PF3-4", "PF5-6", "PF7-8", "PF9-10")
# Set by plot_zh from the run's recorded budget. Unset means the default 60 万,
# not whatever DINA_BUDGET_STEPS this process happens to have.
_PLOT_BUDGET: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "dina_plot_budget", default=None)


def _mark_budget() -> int:
    from .default_ray import budget_of_run
    value = _PLOT_BUDGET.get()
    if value is None:
        return budget_of_run(None)
    return int(value)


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
    from .default_ray import budget_of_run
    token = _PLOT_BUDGET.set(budget_of_run(run_dir))
    try:
        return _plot_zh_body(run_dir, rows)
    finally:
        _PLOT_BUDGET.reset(token)


def _plot_zh_body(run_dir: Path, rows: list[dict]) -> list[str]:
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
        _caps_gain(out / "14_caps_gain.png", x, rows, decay),
    ]
    if ext:
        written.append(_ext1200(out / "11_ext1200.png", ext, decay))
    if val or control or ext:
        written.append(_pf3(out / "12_pf3.png", val, control, ext, decay))
    if val:
        written.append(_start_mismatch(out / "13_start_mismatch.png", val, decay))
    return [str(path) for path in written]


def fast_eval_figure_names(iteration, has_ext: bool = False) -> tuple[str, ...]:
    """Figures to publish after one fast eval.

    01, 02, 05, 07 and 10 every time. 14 once the integral columns have left
    CAPS (iteration 481 and later). 11 when a 1200 ms roll exists.
    """
    names = list(FAST_EVAL_FIGURES)
    try:
        step = int(float(iteration))
    except (TypeError, ValueError):
        step = 0
    if step >= 481:
        names.append("14_caps_gain.png")
    if has_ext:
        names.append("11_ext1200.png")
    return tuple(names)


def snapshot_zh(run_dir, iteration) -> str:
    """Copy the current Chinese figures under the round-19 results root."""
    src = Path(run_dir) / "figures_zh"
    pngs = sorted(path for path in src.glob("*.png") if path.is_file())
    if not pngs or iteration in (None, ""):
        return ""
    try:
        label = int(float(iteration))
    except (TypeError, ValueError):
        return ""
    root = os.environ.get("DINA_RESULTS_DIR", "").strip()
    base = Path(root) if root else Path("/home/nkuai/data/workarea/dina-20561-r20-results")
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
    _overlay_series(ax, _read(R17_DIAG), "return_mean", "r17 回合回报")
    ax.set_ylabel("回合回报")
    right = ax.twinx()
    _pair(right, x, rows, "percent_reward", "每步跟踪分", "C1")
    _pair(right, x, rows, "bias_pen_mean", "偏差项每步扣分", "C3")
    right.set_ylabel("每步分数")
    _marks(ax, decay)
    ax.set_xlabel("环境步数（千步）")
    ax.set_title(REWARD_TITLE)
    _legend(ax, loc="upper left", fontsize=8)
    _legend(right, loc="upper right", fontsize=8)
    return _save(fig, path)


def _entropy(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "entropy", "熵")
    _overlay_series(ax, _read(R17_DIAG), "entropy", "r17 熵")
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
    _overlay_series(ax, _read(R17_DIAG), "kl", "r17 KL")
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


def _drop_mark(ax) -> None:
    from .default_ray import drop_step

    step = drop_step(_mark_budget())
    position = step / 1000.0
    ax.axvline(position, color="0.15", linestyle="-", linewidth=0.9)
    ax.text(position, 0.90, f"{step / 10_000:.2f} 万", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7, color="0.15")


def _overlay_series(ax, rows, key, label, color="0.55") -> None:
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    y = _col(rows, key)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        ax.plot(x[mask], y[mask], color=color, linewidth=0.8, label=label)


def _lr_r16(step: float) -> float:
    """Historical r16 learning-rate curve. Fixed at 26 万 / 12 万 / 60 万.

    It does not follow the current budget. r16 had no later drop to 3e-5.
    """
    origin = 260_000.0
    step = float(step)
    if step <= origin:
        return 3.0e-4
    ramp = 120_000.0
    ramp1_end = origin + ramp
    budget = 600_000.0
    if step < ramp1_end:
        alpha = (step - origin) / ramp
        return 3.0e-4 + alpha * (1.0e-4 - 3.0e-4)
    if step >= budget:
        return 3.0e-5
    alpha = (step - ramp1_end) / (budget - ramp1_end)
    return 1.0e-4 + alpha * (3.0e-5 - 1.0e-4)


def _value(path, x, rows, decay):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    _pair(ax, x, rows, "vf_loss", "价值损失")
    _overlay_series(ax, _read(R16_DIAG), "vf_loss", "r16 价值损失")
    _overlay_series(ax, _read(R17_DIAG), "vf_loss", "r17 价值损失", "0.35")
    ax.set_yscale("log")
    ax.set_ylabel("价值损失")
    right = ax.twinx()
    _pair(right, x, rows, "vf_explained_var", "解释方差", "C1")
    right.set_ylabel("解释方差")
    _marks(ax, decay)
    _drop_mark(ax)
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
    r16 = _read(R16_DIAG)
    for key, label, color in (
            ("disrupt_rate", "r16 破裂率", "0.72"),
            ("coil_limit_rate", "r16 线圈超限率", "0.58"),
            ("plant_error_rate", "r16 plant_error", "0.45"),
            ("fail_rate", "r16 未存活率", "0.32")):
        _overlay_series(axes[0], r16, key, label, color)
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
    _overlay_series(axes[1], r16, "fail_rate", "r16 未存活率", "0.40")
    _overlay_series(axes[0], _read(R17_DIAG), "fail_rate", "r17 未存活率", "0.25")
    _overlay_series(axes[1], _read(R17_DIAG), "fail_rate", "r17 未存活率", "0.25")
    _legend(axes[1], fontsize=7, ncol=4)
    _legend(right, fontsize=7, loc="lower right")
    _marks(axes[0], decay)
    _marks(axes[1], decay)
    _drop_mark(axes[0])
    _drop_mark(axes[1])
    axes[1].set_xlabel("环境步数（千步），训练回合 200 步")
    return _save(fig, path)


def _train_error(path, x, rows, decay):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.0), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), _CHANNELS):
        _pair(ax, x, rows, f"rel_flat_table_{key}", "表任务")
        _pair(ax, x, rows, f"rel_flat_two_phase_{key}", "两段式", "C1")
        _overlay_series(ax, _read(R17_DIAG), f"rel_flat_table_{key}", "r17 表任务", "0.45")
        ax.axhline(0.035, color="0.35", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        _legend(ax, fontsize=7)
        _marks(ax, decay)
    axes[1, 0].set_xlabel("环境步数（千步），训练回合 200 步")
    axes[1, 1].set_xlabel("环境步数（千步），训练回合 200 步")
    fig.suptitle("训练平顶四路相对误差")
    return _save(fig, path)


def _full_mask(rows, width: int) -> np.ndarray:
    alive = []
    for row in rows:
        try:
            got = int(float(row.get("n_alive") or 0))
            total = int(float(row.get("n_total") or width))
        except (TypeError, ValueError):
            got, total = 0, 0
        alive.append(got == int(width) and total == int(width))
    return np.asarray(alive, dtype=bool)


def _alive_mask(rows) -> np.ndarray:
    """Current fast eval is complete only at 5/5."""
    return _full_mask(rows, 5)


def _exempt_mark(ax) -> None:
    """Drop step: integral columns leave the CAPS spatial term."""
    from .default_ray import drop_step

    position = drop_step(_mark_budget()) / 1000.0
    ax.axvline(position, color="0.15", linestyle="-", linewidth=0.9)
    ax.text(position, 0.90, "积分列退出 CAPS", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=7, color="0.15")


def _val_error(path, rows, decay):
    """Fast-eval figure. Written even when no row is a real 5/5."""
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    if rows:
        x = _col(rows, "env_steps") / 1000.0
        alive = _alive_mask(rows)
        e4 = _col(rows, "e4")
        if np.any(alive):
            axes[0].plot(x[alive], e4[alive], "o", label=E4_LEGEND)
        if np.any(~alive):
            axes[0].plot(x[~alive], np.zeros(np.count_nonzero(~alive)), "x",
                         color="C3", label="非 5/5")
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
            if np.any(alive):
                axes[1].plot(x[alive], y[alive], "o-", label=label)
        if np.any(~alive):
            axes[1].plot(x[~alive], np.zeros(np.count_nonzero(~alive)), "x", color="0.4")
        _r16_e4(axes[0])
        _r13_channels(axes[1])
        _r16_channels(axes[1])
    _r17_e4(axes[0])
    _r17_channels(axes[1])
    axes[0].axhline(0.035, color="0.35", linestyle="--", linewidth=0.8, label="0.035")
    axes[0].set_ylabel("ē4")
    axes[0].set_title("快验（起点起 200 步）")
    _legend(axes[0], fontsize=7)
    axes[1].set_ylabel("相对误差")
    _legend(axes[1], fontsize=7, ncol=4)
    axes[1].set_xlabel("环境步数（千步）")
    _marks(axes[0], decay)
    _marks(axes[1], decay)
    _exempt_mark(axes[0])
    _exempt_mark(axes[1])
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
    if R16_DIAG.is_file():
        steps = _col(rows, "env_steps")
        old = np.array([_lr_r16(float(step)) for step in steps], dtype=float)
        third.plot(x, old, color="0.45", linewidth=0.8, label="r16 学习率")
    _overlay_series(third, _read(R17_DIAG), "lr", "r17 学习率", "0.25")
    third.set_yscale("log")
    third.set_ylabel("学习率")
    _marks(ax, decay)
    _drop_mark(ax)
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


def _r16_e4(ax) -> None:
    """r16 ē4 on 4/4 fast evals only. A missing file draws nothing."""
    rows = _read(R16_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    y = _col(rows, "e4")
    mask = _full_mask(rows, 4) & np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        ax.plot(x[mask], y[mask], color="0.45", linewidth=0.9, label="r16 ē4")


def _r17_e4(ax) -> None:
    """r17 ē4 on 4/4 fast evals only, thin gray. A missing file draws nothing."""
    rows = _read(R17_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    y = _col(rows, "e4")
    mask = _full_mask(rows, 4) & np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        ax.plot(x[mask], y[mask], color="0.55", linewidth=0.9, label="r17 ē4")


def _r17_channels(ax) -> None:
    """r17 four-channel relative errors on 4/4 rows, thin gray."""
    rows = _read(R17_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    alive = _full_mask(rows, 4)
    grays = ("0.72", "0.60", "0.48", "0.36")
    for (key, label), color in zip(
            (("rel_ip", "r17 Ip"), ("rel_rmin", "r17 Rmin"),
             ("rel_rmax", "r17 Rmax"), ("rel_kappa", "r17 κ")), grays):
        y = _col(rows, key)
        mask = alive & np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            ax.plot(x[mask], y[mask], color=color, linewidth=0.8, label=label)


def _r16_channels(ax) -> None:
    """r16 four-channel relative errors on 4/4 rows, thin gray. Missing file draws nothing."""
    rows = _read(R16_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    alive = _full_mask(rows, 4)
    grays = ("0.68", "0.55", "0.42", "0.30")
    for (key, label), color in zip(
            (("rel_ip", "r16 Ip"), ("rel_rmin", "r16 Rmin"),
             ("rel_rmax", "r16 Rmax"), ("rel_kappa", "r16 κ")), grays):
        y = _col(rows, key)
        mask = alive & np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            ax.plot(x[mask], y[mask], color=color, linewidth=0.8, label=label)


def _r13_channels(ax) -> None:
    """r13 four-channel relative errors, thin gray. Missing file draws nothing."""
    rows = _read(R13_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    grays = ("0.62", "0.50", "0.38", "0.26")
    for (key, label), color in zip(
            (("rel_ip", "r13 Ip"), ("rel_rmin", "r13 Rmin"),
             ("rel_rmax", "r13 Rmax"), ("rel_kappa", "r13 κ")), grays):
        y = _col(rows, key)
        mask = np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            ax.plot(x[mask], y[mask], color=color, linewidth=0.8, label=label)


def _r14_channels(ax) -> None:
    """r14 four-channel relative errors, light dashed. Missing file draws nothing."""
    rows = _read(R14_VAL_HISTORY)
    if not rows:
        return
    x = _col(rows, "env_steps") / 1000.0
    colors = ("#9ecae1", "#a1d99b", "#fdae6b", "#bcbddc")
    for (key, label), color in zip(
            (("rel_ip", "r14 Ip"), ("rel_rmin", "r14 Rmin"),
             ("rel_rmax", "r14 Rmax"), ("rel_kappa", "r14 κ")), colors):
        y = _col(rows, key)
        mask = np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            ax.plot(x[mask], y[mask], color=color, linestyle="--",
                    linewidth=0.9, label=label)


def _r17_flat_line(ax, key: str) -> None:
    """One r17 flat-bias series, thin gray. A missing column draws nothing."""
    rows = _read(R17_VAL_HISTORY)
    if not rows or key not in rows[0]:
        return
    x = _col(rows, "env_steps") / 1000.0
    y = _col(rows, key)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.any(mask):
        ax.plot(x[mask], y[mask], color="0.55", linewidth=0.9, label="r17")


def _caps_gain(path, x, rows, decay):
    """CAPS column gains and the two penalties. r17 draws only columns it has."""
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    series = (
        ("caps_z_sq", "积分列单列差分", "C0"),
        ("caps_err_sq", "误差列单列差分", "C1"),
        ("smooth_penalty", "CAPS 空间罚", "C2"),
        ("smooth_temporal_penalty", "CAPS 时间罚", "C3"),
    )
    for key, label, color in series:
        if any(key in row for row in rows):
            _pair(ax, x, rows, key, label, color)
    late_x = []
    late_rows = []
    for step, row in zip(x, rows):
        try:
            iteration = int(float(row.get("iteration")))
        except (TypeError, ValueError):
            continue
        if iteration >= 481:
            late_x.append(float(step))
            late_rows.append(row)
    if late_rows and any("int_abs_mean_kappa" in row for row in late_rows):
        _pair(ax, np.asarray(late_x, dtype=float), late_rows,
              "int_abs_mean_kappa", "z_κ", "C4")
    r17 = _read(R17_DIAG)
    r17_keys = set(r17[0]) if r17 else set()
    for key, label, color in (
        ("caps_z_sq", "r17 积分列单列差分", "0.65"),
        ("caps_err_sq", "r17 误差列单列差分", "0.50"),
        ("smooth_penalty", "r17 空间罚", "0.35"),
        ("smooth_temporal_penalty", "r17 时间罚", "0.22"),
    ):
        if key in ("caps_z_sq", "caps_err_sq") and key not in r17_keys:
            continue
        _overlay_series(ax, r17, key, label, color)
    _marks(ax, decay)
    _exempt_mark(ax)
    ax.set_xlabel("环境步数（千步）")
    ax.set_ylabel("差分或罚项")
    ax.set_title("CAPS 单列差分与平滑罚")
    _legend(ax, fontsize=7, ncol=2)
    return _save(fig, path)


def _flat_bias(path, x, rows, val, control, decay):
    del x, rows
    fig, axes = plt.subplots(3, 2, figsize=(9.4, 10.2), sharex=True)
    panels = (
        (axes[0, 0], "平顶 / 爬升 Ip 偏差 (kA)", "bias_ip_flat_kA",
         tuple(f"bias_ip_{start}" for start in STARTS), "bias_ip_ramp_kA"),
        (axes[0, 1], "平顶 / 爬升 Rmin 偏差 (mm)", "bias_rmin_flat_mm",
         (), "bias_rmin_ramp_mm"),
        (axes[1, 0], "平顶 / 爬升 Rmax 偏差 (mm)", "bias_rmax_flat_mm",
         tuple(f"bias_rmax_flat_{start}" for start in STARTS), "bias_rmax_ramp_mm"),
        (axes[1, 1], "平顶 κ 偏差", "bias_kappa_flat",
         tuple(f"bias_kappa_flat_{start}" for start in STARTS), None),
        (axes[2, 0], "平顶 R0 偏差 (mm)", "bias_r0_flat_mm",
         tuple(f"bias_r0_flat_{start}" for start in STARTS), None),
        (axes[2, 1], "平顶 a 偏差 (mm)", "bias_a_flat_mm",
         tuple(f"bias_a_flat_{start}" for start in STARTS), None),
    )
    if val:
        vx = _col(val, "env_steps") / 1000.0
        for ax, title, mean_key, per_start, ramp_key in panels:
            for key in per_start:
                ax.plot(vx, _col(val, key), "o", markersize=3, alpha=0.7, label=key.rsplit("_", 1)[-1])
            ax.plot(vx, _col(val, mean_key), color="C0", linewidth=2.0, label="平顶四条平均")
            train = _aligned(val, control, mean_key)
            if np.any(np.isfinite(train)):
                ax.plot(vx, train, color="0.35", linewidth=1.6, label="训练炮平顶")
            if ramp_key:
                ax.plot(vx, _col(val, ramp_key), color="C3", linewidth=1.6, label="爬升段四条平均")
                if "rmin" in ramp_key:
                    prefix = "bias_rmin_ramp"
                elif "ip" in ramp_key:
                    prefix = "bias_ip_ramp"
                else:
                    prefix = "bias_rmax_ramp"
                for start in STARTS:
                    ax.plot(vx, _col(val, f"{prefix}_{start}"),
                            linestyle="--", linewidth=0.8, label=f"爬升 {start}")
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_title(title)
            _r17_flat_line(ax, mean_key)
            _legend(ax, fontsize=6, ncol=3)
            _marks(ax, decay)
            _exempt_mark(ax)
    else:
        for ax, title, mean_key, *_rest in panels:
            ax.set_title(title)
            ax.axhline(0.0, color="black", linewidth=0.8)
            _r17_flat_line(ax, mean_key)
            _marks(ax, decay)
            _exempt_mark(ax)
    for ax in axes[2, :]:
        ax.set_xlabel("环境步数（千步）")
    fig.suptitle("偏差 = 目标 − 实测（负数为实测偏大）")
    return _save(fig, path)


def _start_mismatch(path, val, decay):
    """Start Rmax mismatch, the first 20 steps, and the signed ramp bias."""
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 9.2), sharex=True)
    panels = (
        (axes[0], "起点 Rmax 偏差 rmax_err0 (mm)", "rmax_err0"),
        (axes[1], "前 20 步 Rmax MAE (mm)", "mae_rmax_mm_first20"),
        (axes[2], "爬升段 Rmax 偏差 (mm)", "bias_rmax_ramp"),
    )
    x = _col(val, "env_steps") / 1000.0 if val else np.asarray([])
    for ax, title, prefix in panels:
        if val:
            for start in STARTS:
                ax.plot(x, _col(val, f"{prefix}_{start}"), "o-", markersize=3,
                        linewidth=1.1, label=str(start))
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_ylabel("mm")
        ax.set_title(title)
        _marks(ax, decay)
        if ax is not axes[0]:
            _legend(ax, fontsize=7, ncol=4)
    for start, mismatch in _RMAX_MISMATCH_MM:
        axes[0].axhline(mismatch, linestyle="--", linewidth=0.8,
                        label=f"表−实验 {start}")
    _legend(axes[0], fontsize=6, ncol=4)
    axes[2].set_xlabel("环境步数（千步）")
    fig.suptitle("只作诊断")
    return _save(fig, path)


def _mean_death(ext) -> tuple[np.ndarray, np.ndarray]:
    grouped: dict[float, list[float]] = {}
    for row in ext or []:
        try:
            step = float(row.get("env_steps"))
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
        if death == death:
            grouped.setdefault(step, []).append(death)
    if not grouped:
        return np.asarray([]), np.asarray([])
    steps = sorted(grouped)
    return (np.asarray(steps, dtype=float) / 1000.0,
            np.asarray([float(np.mean(grouped[step])) for step in steps], dtype=float))


def _pf3(path, val, control, ext, decay):
    """Window-end PF3 ratio, slope, and the extrapolated limit time. Diagnostic only."""
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 9.6), sharex=True)
    if val:
        x = _col(val, "env_steps") / 1000.0
        axes[0].plot(x, _col(val, "pf3_ratio_end"), "o-", label="14795 窗口末")
        axes[1].plot(x, _col(val, "pf3_slope_A_per_ms"), "o-", label="14795 斜率")
        axes[2].plot(x, _col(val, "pf3_ttl_ms"), "o-", color="C0", label="四条平均")
        for start in STARTS:
            axes[2].plot(x, _col(val, f"pf3_ttl_{start}"), "o-", markersize=3, label=str(start))
    if control:
        cx = _col(control, "env_steps") / 1000.0
        axes[0].plot(cx, _col(control, "pf3_ratio_end"), "s--", color="0.35", label="训练炮窗口末")
        axes[1].plot(cx, _col(control, "pf3_slope_A_per_ms"), "s--", color="0.35", label="训练炮斜率")
        axes[2].plot(cx, _col(control, "pf3_ttl_ms"), "s--", color="0.35", label="训练炮平均")
    axes[0].axhline(0.90, color="0.35", linestyle="--", linewidth=0.9, label="0.90 罚项起点")
    axes[0].axhline(1.0, color="C3", linestyle="--", linewidth=0.9, label="1.0 限值")
    death_x, death_y = _mean_death(ext)
    if death_x.size:
        right = axes[0].twinx()
        right.plot(death_x, death_y, color="C1", linewidth=1.4, label="1200 ms 平均死亡时刻")
        right.set_ylabel("1200 ms 平均死亡时刻 (ms)")
        _legend(right, loc="lower right", fontsize=7)
    axes[0].set_ylabel("|I_PF3| / 12 kA")
    axes[0].set_title("窗口末 PF3 电流比")
    _legend(axes[0], fontsize=7, ncol=2)
    _marks(axes[0], decay)
    axes[1].set_ylabel("PF3 斜率 (A/ms)")
    axes[1].set_title("最后 50 步 PF3 斜率")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    _legend(axes[1], fontsize=7)
    _marks(axes[1], decay)
    axes[2].set_ylabel("外推超限时刻 (ms)")
    axes[2].set_xlabel("环境步数（千步）")
    axes[2].set_title("pf3_ttl_ms（660 起点外推偏晚，只作提示）")
    _legend(axes[2], fontsize=7, ncol=3)
    _marks(axes[2], decay)
    fig.suptitle("只作诊断，不参与早停")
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
    axes[1].set_ylabel("段相对误差")
    axes[1].set_xlabel("环境步数（千步）")
    axes[1].set_title("1200 ms 三段相对误差（不是 ē4，只作诊断）")
    _legend(axes[1], fontsize=8)
    _marks(axes[1], decay)
    return _save(fig, path)
