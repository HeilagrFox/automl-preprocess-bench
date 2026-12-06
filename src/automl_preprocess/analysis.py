from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import Config, load_config
from .utils import read_json, write_json

REQUIRED_RECORD_KEYS = {"status", "dataset", "model", "strategy", "seed", "environment", "data"}


def load_runs(config: Config, series: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    raw_dir = config.root / "results" / series / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"No raw results in {raw_dir}")
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.json")):
        record = read_json(path)
        missing = REQUIRED_RECORD_KEYS.difference(record)
        if missing:
            raise ValueError(f"Record {path} misses keys: {sorted(missing)}")
        if record.get("status") != "success":
            failures.append(
                {"run_id": record.get("run_id", path.stem), "status": record.get("status")}
            )
            continue
        rows.append(
            {
                "run_id": record["run_id"],
                "dataset": record["dataset"],
                "model": record["model"],
                "strategy": record["strategy"],
                "seed": int(record["seed"]),
                "macro_f1": record["metrics"]["macro_f1"],
                "roc_auc": record["metrics"]["roc_auc"],
                "tprep_seconds": record["timing"]["tprep_seconds"],
                "tfit_seconds": record["timing"]["tfit_seconds"],
                "ttotal_seconds": record["timing"]["ttotal_seconds"],
                "cpu_seconds": record["timing"]["cpu_seconds"],
                "peak_rss_mib": record["resources"]["peak_rss_mib"],
                "started_at": record["started_at"],
                "config_sha256": record["environment"]["config_sha256"],
                "split_sha256": record["data"]["split_sha256"],
            }
        )
    if not rows:
        raise ValueError(f"Series {series} has no successful runs")
    frame = pd.DataFrame(rows).sort_values(["dataset", "model", "strategy", "seed"])
    return frame.reset_index(drop=True), failures


def _median_iqr(values: pd.Series) -> pd.Series:
    return pd.Series(
        {
            "median": values.median(),
            "iqr": values.quantile(0.75) - values.quantile(0.25),
        }
    )


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "macro_f1",
        "roc_auc",
        "tprep_seconds",
        "tfit_seconds",
        "ttotal_seconds",
        "cpu_seconds",
        "peak_rss_mib",
    ]
    grouped = frame.groupby(["dataset", "model", "strategy"], sort=True)
    summary = grouped[metrics].agg(["median", "count"])
    iqr = grouped[metrics].quantile(0.75) - grouped[metrics].quantile(0.25)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    iqr.columns = [f"{metric}_iqr" for metric in iqr.columns]
    result = summary.join(iqr)
    result = result.rename(columns={f"{metric}_count": "n" for metric in metrics})
    return result.loc[:, ~result.columns.duplicated()]


def sign_test_greater(differences: np.ndarray) -> dict[str, Any]:
    """One-sided exact sign test, H1: median(A - B1) > 0; ties are excluded."""
    nonzero = differences[differences != 0]
    positives = int((nonzero > 0).sum())
    n = int(len(nonzero))
    if n == 0:
        return {"n_nonzero": 0, "positives": 0, "p_value": 1.0}
    result = stats.binomtest(positives, n, 0.5, alternative="greater")
    return {"n_nonzero": n, "positives": positives, "p_value": float(result.pvalue)}


def bootstrap_median_ci(
    differences: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    if len(differences) == 0:
        return math.nan, math.nan
    if np.all(differences == differences[0]):
        return float(differences[0]), float(differences[0])
    result = stats.bootstrap(
        (differences,),
        np.median,
        confidence_level=0.95,
        n_resamples=samples,
        random_state=seed,
    )
    low = float(result.confidence_interval.low)
    high = float(result.confidence_interval.high)
    if not (np.isfinite(low) and np.isfinite(high)):
        # BCa is degenerate when almost all differences are identical; fall back to percentiles.
        rng = np.random.default_rng(seed)
        medians = np.median(
            rng.choice(differences, size=(samples, len(differences)), replace=True), axis=1
        )
        low, high = (float(v) for v in np.percentile(medians, [2.5, 97.5]))
    return low, high


def build_contrasts(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    statistics_config = config.raw["statistics"]
    samples = int(statistics_config["bootstrap_samples"])
    bootstrap_seed = int(statistics_config["bootstrap_seed"])
    threshold = float(statistics_config["practical_effect_threshold"])
    alpha = float(statistics_config["alpha"])

    records: list[dict[str, Any]] = []
    paired_groups = [("ALL", "ALL", frame)]
    for (dataset, model), group in frame.groupby(["dataset", "model"], sort=True):
        paired_groups.append((dataset, model, group))
    for dataset, model, group in paired_groups:
        wide = group.pivot_table(
            index=["dataset", "model", "seed"],
            columns="strategy",
            values=["macro_f1", "roc_auc", "ttotal_seconds"],
        )
        if ("macro_f1", "A") not in wide or ("macro_f1", "B1") not in wide:
            continue
        paired = wide.dropna(subset=[("macro_f1", "A"), ("macro_f1", "B1")])
        diff = (paired[("macro_f1", "A")] - paired[("macro_f1", "B1")]).to_numpy()
        if len(diff) == 0:
            continue
        low, high = bootstrap_median_ci(diff, samples, bootstrap_seed)
        test = sign_test_greater(diff)
        median_effect = float(np.median(diff))
        auc_diff = paired[("roc_auc", "A")] - paired[("roc_auc", "B1")]
        time_diff = paired[("ttotal_seconds", "A")] - paired[("ttotal_seconds", "B1")]
        records.append(
            {
                "dataset": dataset,
                "model": model,
                "n_pairs": int(len(diff)),
                "median_delta_macro_f1": median_effect,
                "delta_ci95_low": low,
                "delta_ci95_high": high,
                "sign_test_positives": test["positives"],
                "sign_test_n_nonzero": test["n_nonzero"],
                "sign_test_p_one_sided": test["p_value"],
                "median_delta_roc_auc": float(auc_diff.median()),
                "median_delta_ttotal_seconds": float(time_diff.median()),
                "statistically_significant": bool(test["p_value"] < alpha),
                "practically_significant": bool(median_effect >= threshold),
            }
        )
    return pd.DataFrame(records)


def _plot_quality(frame: pd.DataFrame, destination: Path, metric: str = "macro_f1") -> None:
    combos = list(frame.groupby(["dataset", "model"], sort=True))
    fig, axes = plt.subplots(len(combos), 1, figsize=(8, 3.2 * len(combos)), squeeze=False)
    strategies = ["B0", "B1", "A"]
    for axis, ((dataset, model), group) in zip(axes[:, 0], combos):
        data = [group.loc[group.strategy == s, metric].to_numpy() for s in strategies]
        axis.boxplot(data, tick_labels=strategies, showfliers=False)
        rng = np.random.default_rng(0)
        for index, values in enumerate(data, start=1):
            jitter = rng.uniform(-0.08, 0.08, size=len(values))
            axis.scatter(np.full(len(values), index) + jitter, values, s=14, alpha=0.7)
        axis.set_title(f"{dataset} / {model}: {metric} by strategy")
        axis.set_ylabel(metric)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_paired_scatter(frame: pd.DataFrame, destination: Path) -> None:
    combos = list(frame.groupby(["dataset", "model"], sort=True))
    fig, axes = plt.subplots(1, len(combos), figsize=(3.6 * len(combos), 3.6), squeeze=False)
    for axis, ((dataset, model), group) in zip(axes[0], combos):
        wide = group.pivot_table(index="seed", columns="strategy", values="macro_f1").dropna()
        axis.scatter(wide["B1"], wide["A"], s=30, alpha=0.8)
        low = float(min(wide["B1"].min(), wide["A"].min())) - 0.01
        high = float(max(wide["B1"].max(), wide["A"].max())) + 0.01
        axis.plot([low, high], [low, high], "k--", linewidth=0.8)
        axis.set_xlim(low, high)
        axis.set_ylim(low, high)
        axis.set_title(f"{dataset} / {model}")
        axis.set_xlabel("B1 macro-F1")
        axis.set_ylabel("A macro-F1")
    fig.suptitle("Paired view: points above the diagonal mean A wins (one point per seed)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_time_ecdf(frame: pd.DataFrame, destination: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    for strategy in ["B0", "B1", "A"]:
        values = np.sort(frame.loc[frame.strategy == strategy, "ttotal_seconds"].to_numpy())
        if len(values) == 0:
            continue
        axis.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=strategy)
    axis.set_xscale("log")
    axis.set_xlabel("total run time, seconds (log)")
    axis.set_ylabel("ECDF")
    axis.set_title("Empirical CDF of total run time by strategy (all datasets/models)")
    axis.legend()
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_prep_fit(frame: pd.DataFrame, destination: Path) -> None:
    summary = (
        frame.groupby(["dataset", "model", "strategy"])[["tprep_seconds", "tfit_seconds"]]
        .median()
        .reset_index()
    )
    combos = list(summary.groupby(["dataset", "model"], sort=True))
    fig, axes = plt.subplots(1, len(combos), figsize=(3.6 * len(combos), 3.6), squeeze=False)
    for axis, ((dataset, model), group) in zip(axes[0], combos):
        group = group.set_index("strategy").reindex(["B0", "B1", "A"])
        axis.bar(group.index, group["tprep_seconds"], label="Tprep")
        axis.bar(
            group.index, group["tfit_seconds"], bottom=group["tprep_seconds"], label="Tfit"
        )
        axis.set_yscale("log")
        axis.set_title(f"{dataset} / {model}")
        axis.set_ylabel("median seconds (log)")
    axes[0][0].legend()
    fig.suptitle("Where time goes: preprocessing vs model fit (medians)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_memory(frame: pd.DataFrame, destination: Path) -> None:
    summary = frame.groupby(["dataset", "model", "strategy"])["peak_rss_mib"].median().reset_index()
    fig, axis = plt.subplots(figsize=(9, 4.2))
    labels = [f"{d}/{m}" for d, m in sorted({(d, m) for d, m in zip(summary.dataset, summary.model)})]
    width = 0.25
    for offset, strategy in enumerate(["B0", "B1", "A"]):
        values = []
        for label in labels:
            dataset, model = label.split("/")
            match = summary.loc[
                (summary.dataset == dataset) & (summary.model == model) & (summary.strategy == strategy)
            ]
            values.append(float(match["peak_rss_mib"].iloc[0]) if len(match) else np.nan)
        positions = np.arange(len(labels)) + (offset - 1) * width
        axis.bar(positions, values, width=width, label=strategy)
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.set_ylabel("median peak RSS, MiB")
    axis.set_title("Peak memory by configuration")
    axis.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def adaptive_rules_table(config: Config, series: str) -> pd.DataFrame:
    """How strategy A actually processed each column, across seeds."""
    raw_dir = config.root / "results" / series / "raw"
    records = []
    for path in sorted(raw_dir.glob("*__A__*.json")):
        record = read_json(path)
        if record.get("status") != "success":
            continue
        for column, rule in record["preprocessing"]["selected_rules"].items():
            records.append(
                {
                    "dataset": record["dataset"],
                    "model": record["model"],
                    "seed": record["seed"],
                    "column": column,
                    "numeric_robust": rule.get("scaler") == "RobustScaler",
                    "categorical_missing_token": rule.get("imputer") == "constant",
                }
            )
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    return (
        frame.groupby(["dataset", "column"])
        .agg(
            robust_fraction=("numeric_robust", "mean"),
            missing_token_fraction=("categorical_missing_token", "mean"),
        )
        .reset_index()
    )


def _plot_adaptive_rules(rules: pd.DataFrame, destination: Path) -> None:
    datasets = sorted(rules.dataset.unique())
    fig, axes = plt.subplots(len(datasets), 1, figsize=(9, 2.8 * len(datasets)), squeeze=False)
    for axis, dataset in zip(axes[:, 0], datasets):
        group = rules.loc[rules.dataset == dataset].set_index("column")
        matrix = group[["robust_fraction"]].T
        image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axis.set_xticks(np.arange(len(group)), group.index, rotation=45, ha="right", fontsize=7)
        axis.set_yticks([0], ["robust fraction"])
        axis.set_title(f"{dataset}: fraction of seeds where A chose median + RobustScaler")
        for index, value in enumerate(matrix.to_numpy()[0]):
            axis.text(index, 0, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white")
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_differences(frame: pd.DataFrame, destination: Path) -> None:
    combos = list(frame.groupby(["dataset", "model"], sort=True))
    fig, axes = plt.subplots(1, len(combos), figsize=(3.6 * len(combos), 3.4), squeeze=False)
    for axis, ((dataset, model), group) in zip(axes[0], combos):
        wide = group.pivot_table(index="seed", columns="strategy", values="macro_f1")
        diff = (wide["A"] - wide["B1"]).dropna()
        axis.bar(diff.index.astype(str), diff.to_numpy())
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.axhline(0.02, color="red", linewidth=0.8, linestyle="--")
        axis.set_title(f"{dataset} / {model}")
        axis.set_ylabel("A - B1 macro-F1")
        axis.tick_params(axis="x", rotation=90, labelsize=7)
    fig.suptitle("Paired differences by seed (red line: practical threshold 0.02)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_time(frame: pd.DataFrame, destination: Path) -> None:
    combos = list(frame.groupby(["dataset", "model"], sort=True))
    fig, axes = plt.subplots(len(combos), 1, figsize=(8, 3.0 * len(combos)), squeeze=False)
    strategies = ["B0", "B1", "A"]
    for axis, ((dataset, model), group) in zip(axes[:, 0], combos):
        data = [group.loc[group.strategy == s, "ttotal_seconds"].to_numpy() for s in strategies]
        axis.boxplot(data, tick_labels=strategies, showfliers=True)
        axis.set_yscale("log")
        axis.set_title(f"{dataset} / {model}: total time (log scale)")
        axis.set_ylabel("seconds")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _plot_quality_cost(frame: pd.DataFrame, destination: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    markers = {"LR": "o", "RF": "s"}
    for (dataset, model, strategy), group in frame.groupby(["dataset", "model", "strategy"]):
        axis.scatter(
            group["ttotal_seconds"].median(),
            group["macro_f1"].median(),
            marker=markers.get(model, "o"),
            s=70 if strategy == "A" else 45,
            alpha=0.85,
        )
        axis.annotate(
            f"{dataset}/{model}/{strategy}",
            (group["ttotal_seconds"].median(), group["macro_f1"].median()),
            fontsize=7,
        )
    axis.set_xscale("log")
    axis.set_xlabel("median total time, seconds (log)")
    axis.set_ylabel("median macro-F1")
    axis.set_title("Quality vs computational cost (medians per configuration)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def drift_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of metric/time with chronological run order."""
    ordered = frame.sort_values("started_at")
    records = []
    for (dataset, model, strategy), group in ordered.groupby(["dataset", "model", "strategy"]):
        group = group.sort_values("started_at")
        order = np.arange(len(group))
        row: dict[str, Any] = {"dataset": dataset, "model": model, "strategy": strategy, "n": len(group)}
        for metric in ("macro_f1", "ttotal_seconds"):
            if len(group) >= 3 and group[metric].nunique() > 1:
                rho, pvalue = stats.spearmanr(order, group[metric].to_numpy())
                row[f"{metric}_spearman_rho"] = float(rho)
                row[f"{metric}_spearman_p"] = float(pvalue)
            else:
                row[f"{metric}_spearman_rho"] = 0.0
                row[f"{metric}_spearman_p"] = 1.0
        records.append(row)
    return pd.DataFrame(records)


def _plot_drift(frame: pd.DataFrame, destination: Path) -> None:
    ordered = frame.sort_values("started_at").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for (dataset, model, strategy), group in ordered.groupby(["dataset", "model", "strategy"]):
        positions = group.index.to_numpy()
        axes[0].plot(positions, group["macro_f1"], ".", ms=4, alpha=0.6)
        axes[1].plot(positions, group["ttotal_seconds"], ".", ms=4, alpha=0.6)
    axes[0].set_ylabel("macro-F1")
    axes[1].set_ylabel("total time, s")
    axes[1].set_xlabel("chronological run order (all configurations)")
    axes[0].set_title("Drift control: metrics and time vs run order")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame, columns: list[str], float_fmt: str = "{:.4f}") -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            cells.append(float_fmt.format(value) if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_analysis_md(
    series: str,
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    contrasts: pd.DataFrame,
    drift: pd.DataFrame,
    failures: list[dict[str, Any]],
    config: Config,
) -> str:
    alpha = float(config.raw["statistics"]["alpha"])
    threshold = float(config.raw["statistics"]["practical_effect_threshold"])
    overall = contrasts.loc[contrasts.dataset == "ALL"].iloc[0]
    supported = bool(overall["statistically_significant"] and overall["practically_significant"])
    decision = (
        "Гипотеза ПОДДЕРЖАЛАСЬ: адаптивная стратегия A статистически значимо и практически "
        "превосходит B1 по macro-F1."
        if supported
        else "Гипотеза НЕ ПОДДЕРЖАЛАСЬ: превосходство A над B1 не прошло проверку "
        "статистической и/или практической значимости."
    )
    per_config = contrasts.loc[contrasts.dataset != "ALL"]
    drift_alerts = drift.loc[drift["ttotal_seconds_spearman_p"] < alpha]
    parts = [
        f"# Анализ серии `{series}`",
        "",
        f"Успешных прогонов: {len(frame)}. Ошибочных/таймаутов: {len(failures)}.",
        "",
        "## Решение по гипотезе",
        "",
        f"Критерий: односторонний точный знаковый тест p < {alpha} и медиана Δ macro-F1 ≥ {threshold}.",
        "",
        f"По всем парным блокам (n = {int(overall['n_pairs'])}): медиана Δ = "
        f"{overall['median_delta_macro_f1']:.4f}, 95 % bootstrap CI = "
        f"[{overall['delta_ci95_low']:.4f}; {overall['delta_ci95_high']:.4f}], "
        f"p = {overall['sign_test_p_one_sided']:.6f}.",
        "",
        f"**{decision}**",
        "",
        "## Контрасты A − B1 по конфигурациям",
        "",
        _markdown_table(
            per_config,
            [
                "dataset",
                "model",
                "n_pairs",
                "median_delta_macro_f1",
                "delta_ci95_low",
                "delta_ci95_high",
                "sign_test_p_one_sided",
                "median_delta_ttotal_seconds",
            ],
        ),
        "",
        "## Медианы macro-F1 по конфигурациям",
        "",
        _markdown_table(
            summary.reset_index(),
            ["dataset", "model", "strategy", "n", "macro_f1_median", "macro_f1_iqr", "roc_auc_median", "ttotal_seconds_median"],
        ),
        "",
        "## Диагностика дрейфа времени",
        "",
        (
            "Значимый тренд времени (Spearman, p < " + str(alpha) + ") обнаружен в конфигурациях: "
            + ", ".join(
                f"{r.dataset}/{r.model}/{r.strategy}" for r in drift_alerts.itertuples()
            )
            if len(drift_alerts)
            else "Значимого монотонного тренда времени прогонов не обнаружено (Spearman по порядку запуска)."
        ),
        "",
        "## Графики",
        "",
        "- `figures/quality.png` — macro-F1 по стратегиям с точками прогонов;",
        "- `figures/auc.png` — ROC-AUC по стратегиям;",
        "- `figures/paired_scatter.png` — A против B1 по seed с диагональю;",
        "- `figures/differences.png` — парные разности A − B1 по seed;",
        "- `figures/time.png` — время прогонов;",
        "- `figures/time_ecdf.png` — ECDF времени по стратегиям;",
        "- `figures/prep_fit.png` — вклад предобработки и обучения во время;",
        "- `figures/memory.png` — пиковая память по конфигурациям;",
        "- `figures/quality_cost.png` — соотношение «качество — затраты»;",
        "- `figures/drift.png` — метрики и время в хронологическом порядке;",
        "- `figures/adaptive_rules.png` + `adaptive_rules.csv` — какие правила выбирала стратегия A.",
        "",
    ]
    if failures:
        parts += ["## Ошибочные прогоны", ""]
        parts += [f"- {item['run_id']}: {item['status']}" for item in failures]
        parts.append("")
    return "\n".join(parts)


def analyze_series(config: Config, series: str) -> dict[str, Any]:
    frame, failures = load_runs(config, series)
    summary = summarize(frame)
    contrasts = build_contrasts(frame, config)
    drift = drift_diagnostics(frame)

    out_dir = config.root / "results" / series
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "runs.csv", index=False)
    summary.to_csv(out_dir / "summary.csv")
    contrasts.to_csv(out_dir / "contrasts.csv", index=False)
    drift.to_csv(out_dir / "drift.csv", index=False)

    _plot_quality(frame, figures / "quality.png")
    _plot_quality(frame, figures / "auc.png", metric="roc_auc")
    _plot_paired_scatter(frame, figures / "paired_scatter.png")
    _plot_differences(frame, figures / "differences.png")
    _plot_time(frame, figures / "time.png")
    _plot_time_ecdf(frame, figures / "time_ecdf.png")
    _plot_prep_fit(frame, figures / "prep_fit.png")
    _plot_memory(frame, figures / "memory.png")
    _plot_quality_cost(frame, figures / "quality_cost.png")
    _plot_drift(frame, figures / "drift.png")

    rules = adaptive_rules_table(config, series)
    if not rules.empty:
        rules.to_csv(out_dir / "adaptive_rules.csv", index=False)
        _plot_adaptive_rules(rules, figures / "adaptive_rules.png")

    report = render_analysis_md(series, frame, summary, contrasts, drift, failures, config)
    (out_dir / "analysis.md").write_text(report, encoding="utf-8")
    return {"runs": len(frame), "failures": len(failures), "output": str(out_dir)}


def analyze_aa(config: Config, series_a: str, series_b: str) -> dict[str, Any]:
    """A/A check: two groups of identical B1 runs must not differ significantly."""
    frame_a, _ = load_runs(config, series_a)
    frame_b, _ = load_runs(config, series_b)
    merged = frame_a.merge(frame_b, on=["dataset", "model", "strategy", "seed"], suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("A/A groups have no matching runs")
    diff = (merged["macro_f1_a"] - merged["macro_f1_b"]).to_numpy()
    nonzero = diff[diff != 0]
    positives = int((nonzero > 0).sum())
    if len(nonzero):
        p_value = float(stats.binomtest(positives, len(nonzero), 0.5).pvalue)
    else:
        p_value = 1.0
    alpha = float(config.raw["statistics"]["alpha"])
    report = {
        "series_a": series_a,
        "series_b": series_b,
        "n_pairs": int(len(merged)),
        "median_macro_f1_a": float(merged["macro_f1_a"].median()),
        "median_macro_f1_b": float(merged["macro_f1_b"].median()),
        "median_difference": float(np.median(diff)),
        "two_sided_sign_test_p": p_value,
        "alpha": alpha,
        "passed": bool(p_value > alpha),
        "note": "B1 is deterministic per seed, so nonzero differences indicate stand noise.",
    }
    out_dir = config.root / "results" / "aa"
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 4))
    for row in merged.sort_values("seed").itertuples():
        label = f"{row.dataset}/{row.model}/seed {row.seed}"
        axis.plot([0, 1], [row.macro_f1_a, row.macro_f1_b], "o-", ms=4, linewidth=0.8, label=label)
    axis.set_xticks([0, 1], [series_a, series_b])
    axis.set_ylabel("macro-F1")
    axis.set_title("A/A test: identical B1 configurations in two groups (one line per seed)")
    axis.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "aa.png", dpi=150)
    plt.close(fig)
    write_json(out_dir / "aa_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze benchmark series")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--series", default="reference")
    parser.add_argument("--aa", nargs=2, metavar=("SERIES_A", "SERIES_B"))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.aa:
        report = analyze_aa(config, args.aa[0], args.aa[1])
        print(f"A/A passed: {report['passed']} (p = {report['two_sided_sign_test_p']:.4f})")
    else:
        result = analyze_series(config, args.series)
        print(f"Analyzed {result['runs']} runs, failures: {result['failures']}")
        print(f"Output: {result['output']}")


if __name__ == "__main__":
    main()
