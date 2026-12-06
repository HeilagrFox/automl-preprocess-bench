"""Analyzer smoke test on small synthetic raw records."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from automl_preprocess.analysis import (
    analyze_aa,
    analyze_series,
    bootstrap_median_ci,
    sign_test_greater,
)
from automl_preprocess.utils import write_json


def _record(dataset, model, strategy, seed, macro_f1, started_at):
    return {
        "schema_version": 1,
        "run_id": f"{dataset}__{model}__{strategy}__{seed}",
        "status": "success",
        "dataset": dataset,
        "model": model,
        "strategy": strategy,
        "seed": seed,
        "started_at": started_at,
        "environment": {"config_sha256": "cfg"},
        "metrics": {"macro_f1": macro_f1, "roc_auc": macro_f1, "probability_threshold": 0.5},
        "timing": {
            "tprep_seconds": 0.01,
            "tfit_seconds": 0.01,
            "ttotal_seconds": 0.02,
            "cpu_seconds": 0.02,
            "timer": "perf_counter_ns",
        },
        "resources": {"peak_rss_mib": 100.0, "memory_method": "test"},
        "preprocessing": {
            "selected_rules": (
                {"feature": {"scaler": "RobustScaler", "imputer": "median"}} if strategy == "A" else {}
            )
        },
        "data": {"split_sha256": "split", "snapshot_sha256": "snap"},
    }


@pytest.fixture
def synthetic_series(config, tmp_path):
    rng = np.random.default_rng(7)
    for series in ("toy", "aa_a", "aa_b"):
        for seed in range(101, 111):
            strategies = ("B0", "B1", "A") if series == "toy" else ("B1",)
            for strategy in strategies:
                base = {"B0": 0.70, "B1": 0.72, "A": 0.76}[strategy]
                for model in ("LR", "RF"):
                    value = base + float(rng.normal(0, 0.01))
                    record = _record(
                        "toyset", model, strategy, seed, value, f"2026-12-06T00:{seed - 101:02d}:00+00:00"
                    )
                    write_json(
                        tmp_path / "results" / series / "raw" / f"{record['run_id']}.json", record
                    )
    return replace(config, root=tmp_path)


def test_analyzer_produces_all_artifacts(synthetic_series):
    result = analyze_series(synthetic_series, "toy")
    assert result["runs"] == 60
    out = synthetic_series.root / "results" / "toy"
    for name in ("runs.csv", "summary.csv", "contrasts.csv", "drift.csv", "adaptive_rules.csv", "analysis.md"):
        assert (out / name).exists(), name
    for figure in (
        "quality",
        "auc",
        "paired_scatter",
        "differences",
        "time",
        "time_ecdf",
        "prep_fit",
        "memory",
        "quality_cost",
        "drift",
        "adaptive_rules",
    ):
        assert (out / "figures" / f"{figure}.png").exists(), figure
    report = (out / "analysis.md").read_text(encoding="utf-8")
    assert "Гипотеза ПОДДЕРЖАЛАСЬ" in report


def test_sign_test_properties():
    assert sign_test_greater(np.asarray([0.0, 0.0]))["p_value"] == 1.0
    assert sign_test_greater(np.asarray([0.01] * 10))["p_value"] == pytest.approx(1 / 1024)
    low, high = bootstrap_median_ci(np.asarray([0.01] * 10), 100, 0)
    assert low == high == pytest.approx(0.01)
    # Almost-degenerate differences must still yield a finite interval (percentile fallback).
    low, high = bootstrap_median_ci(np.asarray([0.0] * 18 + [0.01, -0.02]), 200, 0)
    assert np.isfinite(low) and np.isfinite(high)


def test_overall_contrast_uses_all_paired_blocks(synthetic_series):
    analyze_series(synthetic_series, "toy")
    contrasts = pd.read_csv(synthetic_series.root / "results" / "toy" / "contrasts.csv")
    overall = contrasts.loc[contrasts.dataset == "ALL"].iloc[0]
    assert overall["n_pairs"] == 20  # 2 models x 10 seeds, not averaged per seed


def test_aa_check_passes_on_equivalent_groups(synthetic_series):
    report = analyze_aa(synthetic_series, "aa_a", "aa_b")
    assert report["n_pairs"] == 20  # 2 models x 10 seeds
    assert report["passed"]
