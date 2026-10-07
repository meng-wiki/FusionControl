"""Stratified bootstrap intervals and inter-method tests for episode tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def stratified_bootstrap_ci(df, metric: str, n_boot: int = 10000,
                            alpha: float = 0.05, seed: int = 0):
    """Resample training seeds: mean inside each seed, then bootstrap across seeds."""
    rng = np.random.default_rng(seed)
    per_seed = df.groupby("train_seed")[metric].mean().to_numpy()
    if per_seed.size == 0:
        return float("nan"), float("nan"), float("nan")
    boots = rng.choice(per_seed, size=(int(n_boot), per_seed.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(per_seed.mean()), float(lo), float(hi)


def iqm(x) -> float:
    values = np.asarray(list(x), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    q1, q3 = np.quantile(values, [0.25, 0.75])
    kept = values[(values >= q1) & (values <= q3)]
    if kept.size == 0:
        return float(np.mean(values))
    return float(np.mean(kept))


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return float("nan"), float("nan")
    phat = float(successes) / float(n)
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denom
    return float(center - half), float(center + half)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values, same order as the input."""
    raw = np.asarray(list(pvalues), dtype=float)
    order = np.argsort(raw)
    adjusted = np.empty(raw.size, dtype=float)
    running = 0.0
    count = raw.size
    for rank, index in enumerate(order):
        value = (count - rank) * float(raw[index])
        running = max(running, value)
        adjusted[index] = min(running, 1.0)
    return adjusted


def _welch(a, b) -> float:
    from scipy import stats
    result = stats.ttest_ind(a, b, equal_var=False)
    return float(result.pvalue)


def _mannwhitney(a, b) -> float:
    from scipy import stats
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(result.pvalue)


def compare_methods(df, metric: str, methods) -> list[dict]:
    """Pairwise Welch and Mann-Whitney tests with Holm correction across pairs."""
    names = list(methods)
    pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    welch = []
    mann = []
    for left, right in pairs:
        a = df.loc[df["method"] == left].groupby("train_seed")[metric].mean().to_numpy()
        b = df.loc[df["method"] == right].groupby("train_seed")[metric].mean().to_numpy()
        welch.append(_welch(a, b) if a.size > 1 and b.size > 1 else float("nan"))
        mann.append(_mannwhitney(a, b) if a.size and b.size else float("nan"))
    welch_adj = holm(welch)
    mann_adj = holm(mann)
    rows = []
    for index, (left, right) in enumerate(pairs):
        rows.append({
            "metric": metric,
            "method_a": left,
            "method_b": right,
            "welch_p": welch[index],
            "welch_p_holm": float(welch_adj[index]),
            "mannwhitney_p": mann[index],
            "mannwhitney_p_holm": float(mann_adj[index]),
        })
    return rows


def summary_table(df, metrics) -> "object":
    import pandas as pd

    records = []
    for method, group in df.groupby("method"):
        for metric in metrics:
            mean, lo, hi = stratified_bootstrap_ci(group, metric)
            per_seed = group.groupby("train_seed")[metric].mean().to_numpy()
            records.append({
                "method": method,
                "metric": metric,
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
                "iqm": iqm(per_seed),
                "n_seeds": int(per_seed.size),
            })
    return pd.DataFrame(records)


def main():
    import argparse

    import pandas as pd

    parser = argparse.ArgumentParser(description="Aggregate episodes.csv into summary_table.csv")
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--out", default="summary_table.csv")
    parser.add_argument("--metrics", default="mae_ip_rel,mean_step_score,survived")
    args = parser.parse_args()
    frame = pd.read_csv(args.episodes)
    metrics = [part.strip() for part in args.metrics.split(",") if part.strip()]
    table = summary_table(frame, metrics)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
