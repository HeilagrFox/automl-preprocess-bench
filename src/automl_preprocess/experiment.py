from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.metrics import f1_score, roc_auc_score

from . import __version__
from .config import Config, DatasetSpec, load_config
from .data import PreparedSplit, load_prepared_split
from .pipelines import build_model, build_preprocessor, normalise_categoricals
from .profiling import adaptive_decisions, profile_train
from .utils import read_json, sha256_file, write_json


def compute_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> tuple[np.ndarray, dict[str, float]]:
    """Single metric implementation shared by the experiment and calibration tests."""
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    metrics = {
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "probability_threshold": float(threshold),
    }
    return predictions, metrics


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _peak_rss_mib() -> tuple[float, str]:
    """Peak RSS of the current process, cross-platform."""
    if sys.platform == "win32":
        peak_bytes = psutil.Process().memory_info().peak_wset
        return float(peak_bytes) / (1024.0 * 1024.0), "psutil.peak_wset (Windows bytes)"
    import resource

    peak_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak_kib / (1024.0 * 1024.0), "resource.ru_maxrss (macOS bytes)"
    return peak_kib / 1024.0, "resource.ru_maxrss (Linux KiB)"


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _environment_metadata(config: Config) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "package_version": __version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "total_memory_mib": round(psutil.virtual_memory().total / (1024 * 1024), 3),
        "git_commit": _git_commit(config.root),
        "docker_image_id": os.environ.get("IMAGE_ID"),
        "config_sha256": sha256_file(config.path),
    }


def _run_path(config: Config, series: str, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", series):
        raise ValueError("Series may contain only letters, digits, dot, underscore and hyphen")
    return config.root / "results" / series / "raw" / f"{run_id}.json"


def _base_record(
    config: Config,
    spec: DatasetSpec,
    model_name: str,
    strategy: str,
    seed: int,
    series: str,
) -> dict[str, Any]:
    run_id = f"{spec.name}__{model_name}__{strategy}__{seed}"
    return {
        "schema_version": 1,
        "run_id": run_id,
        "series": series,
        "dataset": spec.name,
        "openml_id": spec.openml_id,
        "model": model_name,
        "strategy": strategy,
        "seed": seed,
        "started_at": _utc_now(),
        "environment": _environment_metadata(config),
    }


def execute_prepared_run(
    config: Config,
    split: PreparedSplit,
    model_name: str,
    strategy: str,
) -> dict[str, Any]:
    """Execute one already-loaded run; data loading and imports stay outside timers."""
    if model_name not in config.models:
        raise ValueError(f"Unknown model: {model_name}")
    if strategy not in config.strategies:
        raise ValueError(f"Unknown strategy: {strategy}")

    warning_messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        total_start_ns = time.perf_counter_ns()
        cpu_start = time.process_time()

        profile = profile_train(split.X_train) if strategy == "A" else None
        decisions = adaptive_decisions(profile, config.adaptive_rules) if profile else None
        X_train = normalise_categoricals(split.X_train)
        X_test = normalise_categoricals(split.X_test)
        preprocessor, preprocessing_metadata = build_preprocessor(
            X_train, strategy, config.adaptive_rules, decisions
        )
        transformed_train = preprocessor.fit_transform(X_train)
        prep_end_ns = time.perf_counter_ns()

        model = build_model(model_name, config.models[model_name], split.seed)
        fit_start_ns = time.perf_counter_ns()
        model.fit(transformed_train, split.y_train)
        fit_end_ns = time.perf_counter_ns()

        transformed_test = preprocessor.transform(X_test)
        probabilities_by_class = model.predict_proba(transformed_test)
        total_end_ns = time.perf_counter_ns()
        cpu_seconds = time.process_time() - cpu_start
        warning_messages = [str(item.message) for item in caught]

    classes = list(model.classes_)
    positive_index = classes.index(1)
    probabilities = np.asarray(probabilities_by_class)[:, positive_index]
    threshold = float(config.experiment["probability_threshold"])
    predictions, metrics = compute_metrics(split.y_test, probabilities, threshold)
    peak_rss_mib, memory_method = _peak_rss_mib()

    return {
        "status": "success",
        "profile": profile,
        "preprocessing": preprocessing_metadata,
        "model_parameters": model.get_params(),
        "metrics": metrics,
        "timing": {
            "tprep_seconds": (prep_end_ns - total_start_ns) / 1e9,
            "tfit_seconds": (fit_end_ns - fit_start_ns) / 1e9,
            "ttotal_seconds": (total_end_ns - total_start_ns) / 1e9,
            "cpu_seconds": float(cpu_seconds),
            "timer": "perf_counter_ns",
        },
        "resources": {
            "peak_rss_mib": peak_rss_mib,
            "memory_method": memory_method,
        },
        "data": {
            "snapshot_sha256": split.snapshot_sha256,
            "split_sha256": split.split_sha256,
            "split_file_sha256": split.split_file_sha256,
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "train_masked_cells": int(split.train_mask.sum()),
            "test_masked_cells": int(split.test_mask.sum()),
        },
        "predictions": {
            "y_true": split.y_test.tolist(),
            "y_pred": predictions.tolist(),
            "positive_probability": probabilities.tolist(),
        },
        "warnings": warning_messages,
        "error": None,
    }


def run_single(
    config: Config,
    spec: DatasetSpec,
    model_name: str,
    strategy: str,
    seed: int,
    series: str,
) -> Path:
    base = _base_record(config, spec, model_name, strategy, seed, series)
    destination = _run_path(config, series, base["run_id"])
    try:
        split = load_prepared_split(config, spec, seed)
        result = execute_prepared_run(config, split, model_name, strategy)
        base.update(result)
    except Exception as error:  # A failed measurement is an experimental result, not missing data.
        base.update(
            {
                "status": "error",
                "error": {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()},
            }
        )
    base["finished_at"] = _utc_now()
    write_json(destination, base)
    return destination


def _failure_record(
    config: Config,
    spec: DatasetSpec,
    model_name: str,
    strategy: str,
    seed: int,
    series: str,
    status: str,
    message: str,
) -> None:
    record = _base_record(config, spec, model_name, strategy, seed, series)
    record.update(
        {
            "status": status,
            "finished_at": _utc_now(),
            "error": {"type": status, "message": message},
        }
    )
    write_json(_run_path(config, series, record["run_id"]), record)


def run_series(
    config: Config,
    series: str,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    strategies: list[str] | None = None,
    seeds: list[int] | None = None,
    resume: bool = True,
) -> dict[str, int]:
    available_datasets = {spec.name: spec for spec in config.datasets}
    selected_datasets = datasets or list(available_datasets)
    selected_models = models or list(config.models)
    selected_strategies = strategies or list(config.strategies)
    selected_seeds = seeds or [int(seed) for seed in config.experiment["seeds"]]
    for values, available, label in (
        (selected_datasets, set(available_datasets), "datasets"),
        (selected_models, set(config.models), "models"),
        (selected_strategies, set(config.strategies), "strategies"),
    ):
        unknown = set(values).difference(available)
        if unknown:
            raise ValueError(f"Unknown {label}: {', '.join(sorted(unknown))}")

    combinations = [
        (available_datasets[dataset], model, strategy, int(seed))
        for dataset in selected_datasets
        for strategy in selected_strategies
        for model in selected_models
        for seed in selected_seeds
    ]
    order_seed = int(config.experiment["order_seed"])
    np.random.default_rng(order_seed).shuffle(combinations)
    timeout = int(config.experiment["timeout_seconds"])
    pause = float(config.experiment["pause_seconds"])
    counts = {"success": 0, "error": 0, "timeout": 0, "skipped": 0}

    for index, (spec, model_name, strategy, seed) in enumerate(combinations, start=1):
        run_id = f"{spec.name}__{model_name}__{strategy}__{seed}"
        destination = _run_path(config, series, run_id)
        if resume and destination.exists():
            existing = read_json(destination)
            if existing.get("status") == "success":
                counts["skipped"] += 1
                print(f"[{index}/{len(combinations)}] skip {run_id}", flush=True)
                continue

        environment = os.environ.copy()
        environment.update(
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": str(seed),
            }
        )
        command = [
            sys.executable,
            "-m",
            "automl_preprocess.worker",
            "--config",
            str(config.path),
            "--dataset",
            spec.name,
            "--model",
            model_name,
            "--strategy",
            strategy,
            "--seed",
            str(seed),
            "--series",
            series,
        ]
        print(f"[{index}/{len(combinations)}] run {run_id}", flush=True)
        try:
            completed = subprocess.run(
                command,
                cwd=config.root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if not destination.exists():
                message = (completed.stderr or completed.stdout or "Worker produced no result").strip()
                _failure_record(config, spec, model_name, strategy, seed, series, "error", message)
        except subprocess.TimeoutExpired:
            _failure_record(
                config,
                spec,
                model_name,
                strategy,
                seed,
                series,
                "timeout",
                f"Run exceeded {timeout} seconds",
            )

        record = read_json(destination)
        status = str(record.get("status", "error"))
        counts[status if status in counts else "error"] += 1
        if pause > 0 and index < len(combinations):
            time.sleep(pause)
    return counts


def _positive_ints(values: list[str] | None) -> list[int] | None:
    return [int(value) for value in values] if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the preprocessing benchmark")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--series", default="reference")
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--strategies", nargs="*")
    parser.add_argument("--seeds", nargs="*")
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--pause-seconds", type=float)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.timeout_seconds is not None:
        config.experiment["timeout_seconds"] = args.timeout_seconds
    if args.pause_seconds is not None:
        config.experiment["pause_seconds"] = args.pause_seconds
    counts = run_series(
        config,
        series=args.series,
        datasets=args.datasets,
        models=args.models,
        strategies=args.strategies,
        seeds=_positive_ints(args.seeds),
        resume=not args.no_resume,
    )
    print(json.dumps(counts, sort_keys=True))
    if counts["error"] or counts["timeout"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
