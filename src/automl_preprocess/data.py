from __future__ import annotations

import argparse
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from .config import Config, DatasetSpec, load_config
from .utils import read_json, sha256_bytes, sha256_file, write_json

TARGET_COLUMN = "__target__"


def _savez_deterministic(path: Path, arrays: dict[str, Any]) -> None:
    """Save NPZ with fixed ZIP timestamps so the file SHA-256 is reproducible."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())


@dataclass
class PreparedSplit:
    dataset: DatasetSpec
    seed: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_mask: np.ndarray
    test_mask: np.ndarray
    split_sha256: str
    split_file_sha256: str
    snapshot_sha256: str


def _schema_for_frame(frame: pd.DataFrame, spec: DatasetSpec) -> dict[str, Any]:
    features = frame.drop(columns=[TARGET_COLUMN])
    numeric_columns = [column for column in features if is_numeric_dtype(features[column])]
    categorical_columns = [column for column in features if column not in numeric_columns]
    target = frame[TARGET_COLUMN].astype("string")
    classes = sorted(str(value) for value in target.dropna().unique())
    expected = sorted([spec.positive_class, spec.negative_class])
    if classes != expected:
        raise ValueError(
            f"Unexpected target labels for {spec.name}: got {classes}, expected {expected}"
        )
    return {
        "format_version": 1,
        "name": spec.name,
        "openml_id": spec.openml_id,
        "openml_version": spec.version,
        "target_column": TARGET_COLUMN,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "positive_class": spec.positive_class,
        "negative_class": spec.negative_class,
        "class_counts": {str(key): int(value) for key, value in target.value_counts().items()},
        "rows": int(len(frame)),
        "columns": [str(column) for column in features.columns],
    }


def _normalise_frame(frame: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    for column in schema["numeric_columns"]:
        result[column] = pd.to_numeric(result[column], errors="raise").astype("float64")
    for column in schema["categorical_columns"]:
        result[column] = result[column].astype("string")
    result[TARGET_COLUMN] = result[TARGET_COLUMN].astype("string")
    return result


def _download_snapshot(spec: DatasetSpec, destination: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    # scikit-learn accepts either data_id or name+version. The latter pins the snapshot.
    bunch = fetch_openml(
        name=spec.name,
        version=spec.version,
        as_frame=True,
        parser="auto",
    )
    returned_id = int(bunch.details["id"])
    if returned_id != spec.openml_id:
        raise ValueError(f"OpenML ID mismatch for {spec.name}: got {returned_id}, expected {spec.openml_id}")
    # Use data/target directly to avoid depending on the original target column name.
    features = bunch.data.copy()
    target = bunch.target.copy().astype("string")
    features.columns = [str(column) for column in features.columns]
    if TARGET_COLUMN in features.columns:
        raise ValueError(f"Reserved target column {TARGET_COLUMN} occurs in {spec.name}")
    features.insert(len(features.columns), TARGET_COLUMN, target)
    features = features.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    schema = _schema_for_frame(features, spec)
    schema["excluded_missing_target_rows"] = int(len(bunch.data) - len(features))
    features = _normalise_frame(features, schema)

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Pin LF line endings so the snapshot SHA-256 is platform-independent.
    features.to_csv(destination, index=False, lineterminator="\n")
    schema["snapshot_sha256"] = sha256_file(destination)
    write_json(destination.with_suffix(".schema.json"), schema)
    return features, schema


def _load_snapshot(
    spec: DatasetSpec, destination: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    schema_path = destination.with_suffix(".schema.json")
    if not destination.exists() or not schema_path.exists():
        return _download_snapshot(spec, destination)
    schema = read_json(schema_path)
    expected = (spec.openml_id, spec.version, spec.positive_class, spec.negative_class)
    actual = (
        schema["openml_id"],
        schema["openml_version"],
        schema["positive_class"],
        schema["negative_class"],
    )
    if actual != expected:
        raise ValueError(f"Cached schema for {spec.name} does not match the configuration")
    if sha256_file(destination) != schema["snapshot_sha256"]:
        raise ValueError(f"Snapshot hash mismatch for {spec.name}; remove it to download again")
    dtype = {column: "string" for column in schema["categorical_columns"]}
    dtype[TARGET_COLUMN] = "string"
    frame = pd.read_csv(destination, dtype=dtype)
    frame = _normalise_frame(frame, schema)
    return frame, schema


def make_missing_mask(
    features: pd.DataFrame,
    numeric_columns: list[str],
    missing_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mask floor(rate * observed cells) independently in each numeric column."""
    mask = np.zeros(features.shape, dtype=np.bool_)
    positions = {column: index for index, column in enumerate(features.columns)}
    for column in numeric_columns:
        observed = np.flatnonzero(features[column].notna().to_numpy())
        count = int(np.floor(len(observed) * missing_rate))
        if count:
            selected = rng.choice(observed, size=count, replace=False)
            mask[selected, positions[column]] = True
    return mask


def _apply_mask(features: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    result = features.copy()
    for column_index, column in enumerate(result.columns):
        rows = mask[:, column_index]
        if rows.any():
            if is_numeric_dtype(result[column]):
                result.loc[rows, column] = np.nan
            else:
                result.loc[rows, column] = pd.NA
    return result


def _split_arrays_hash(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> str:
    parts: list[bytes] = []
    for name, array in (
        ("train_indices", train_indices),
        ("test_indices", test_indices),
        ("train_mask", train_mask),
        ("test_mask", test_mask),
    ):
        contiguous = np.ascontiguousarray(array)
        parts.extend(
            [
                name.encode("utf-8"),
                str(contiguous.dtype).encode("ascii"),
                str(contiguous.shape).encode("ascii"),
                contiguous.tobytes(),
            ]
        )
    return sha256_bytes(b"".join(parts))


def _encode_target(frame: pd.DataFrame, schema: dict[str, Any]) -> np.ndarray:
    target = frame[TARGET_COLUMN].astype("string")
    mapping = {schema["negative_class"]: 0, schema["positive_class"]: 1}
    return target.map(mapping).to_numpy(dtype=np.int64)


def _build_split(
    frame: pd.DataFrame,
    schema: dict[str, Any],
    spec: DatasetSpec,
    seed: int,
    test_size: float,
    missing_rate: float,
) -> dict[str, Any]:
    target = _encode_target(frame, schema)
    indices = np.arange(len(frame), dtype=np.int64)
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=target,
    )
    train_indices = np.sort(train_indices)
    test_indices = np.sort(test_indices)

    features = frame.drop(columns=[TARGET_COLUMN])
    train_features = features.iloc[train_indices].reset_index(drop=True)
    test_features = features.iloc[test_indices].reset_index(drop=True)
    seed_sequence = np.random.SeedSequence([seed, spec.openml_id])
    train_seed, test_seed = seed_sequence.spawn(2)
    train_mask = make_missing_mask(
        train_features, schema["numeric_columns"], missing_rate, np.random.default_rng(train_seed)
    )
    test_mask = make_missing_mask(
        test_features, schema["numeric_columns"], missing_rate, np.random.default_rng(test_seed)
    )
    return {
        "train_indices": train_indices,
        "test_indices": test_indices,
        "train_mask": train_mask,
        "test_mask": test_mask,
        "seed": np.asarray(seed, dtype=np.int64),
        "openml_id": np.asarray(spec.openml_id, dtype=np.int64),
        "test_size": np.asarray(test_size, dtype=np.float64),
        "missing_rate": np.asarray(missing_rate, dtype=np.float64),
    }


def _validate_split_arrays(
    arrays: dict[str, Any],
    spec: DatasetSpec,
    seed: int,
    test_size: float,
    missing_rate: float,
) -> None:
    if int(arrays["seed"]) != seed or int(arrays["openml_id"]) != spec.openml_id:
        raise ValueError(f"Split identity mismatch for {spec.name}, seed {seed}")
    if not np.isclose(float(arrays["test_size"]), test_size) or not np.isclose(
        float(arrays["missing_rate"]), missing_rate
    ):
        raise ValueError(f"Split parameters changed for {spec.name}, seed {seed}; regenerate splits")


def _split_summary(arrays: dict[str, Any], path: Path) -> dict[str, Any]:
    return {
        "seed": int(arrays["seed"]),
        "path": str(path),
        "sha256": sha256_file(path),
        "arrays_sha256": _split_arrays_hash(
            arrays["train_indices"],
            arrays["test_indices"],
            arrays["train_mask"],
            arrays["test_mask"],
        ),
        "train_rows": int(len(arrays["train_indices"])),
        "test_rows": int(len(arrays["test_indices"])),
        "train_masked_cells": int(arrays["train_mask"].sum()),
        "test_masked_cells": int(arrays["test_mask"].sum()),
    }


def prepare_all(config: Config, selected_datasets: set[str] | None = None, force: bool = False) -> dict[str, Any]:
    snapshots_dir = config.resolve(config.data["snapshots_dir"])
    splits_dir = config.resolve(config.data["splits_dir"])
    manifest_path = config.resolve(config.data["manifest_path"])
    test_size = float(config.data["test_size"])
    missing_rate = float(config.data["numeric_missing_rate"])
    seeds = [int(seed) for seed in config.experiment["seeds"]]
    warmup_seed = int(config.experiment["warmup_seed"])
    if warmup_seed not in seeds:
        seeds = [warmup_seed, *seeds]

    manifest: dict[str, Any] = {
        "format_version": 1,
        "config_sha256": sha256_file(config.path),
        "test_size": test_size,
        "numeric_missing_rate": missing_rate,
        "datasets": {},
    }
    available = {spec.name: spec for spec in config.datasets}
    if selected_datasets:
        unknown = selected_datasets.difference(available)
        if unknown:
            raise ValueError(f"Unknown datasets: {', '.join(sorted(unknown))}")
    specs = [spec for spec in config.datasets if not selected_datasets or spec.name in selected_datasets]

    for spec in specs:
        snapshot_path = snapshots_dir / f"{spec.name}.csv"
        if force:
            frame, schema = _download_snapshot(spec, snapshot_path)
        else:
            frame, schema = _load_snapshot(spec, snapshot_path)
        dataset_manifest = {
            "openml_id": spec.openml_id,
            "openml_version": spec.version,
            "snapshot": str(snapshot_path.relative_to(config.root)),
            "snapshot_sha256": schema["snapshot_sha256"],
            "schema": schema,
            "splits": [],
        }
        for seed in seeds:
            split_path = splits_dir / spec.name / f"seed_{seed}.npz"
            arrays: dict[str, Any]
            if split_path.exists() and not force:
                with np.load(split_path, allow_pickle=False) as saved:
                    arrays = {key: saved[key] for key in saved.files}
                _validate_split_arrays(arrays, spec, seed, test_size, missing_rate)
            else:
                arrays = _build_split(frame, schema, spec, seed, test_size, missing_rate)
                split_path.parent.mkdir(parents=True, exist_ok=True)
                _savez_deterministic(split_path, arrays)
            summary = _split_summary(arrays, split_path)
            summary["path"] = str(split_path.relative_to(config.root))
            dataset_manifest["splits"].append(summary)
        manifest["datasets"][spec.name] = dataset_manifest

    write_json(manifest_path, manifest)
    return manifest


def load_prepared_split(config: Config, spec: DatasetSpec, seed: int) -> PreparedSplit:
    snapshot_path = config.resolve(config.data["snapshots_dir"]) / f"{spec.name}.csv"
    split_path = config.resolve(config.data["splits_dir"]) / spec.name / f"seed_{seed}.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split {split_path}; run prepare-data first")
    frame, schema = _load_snapshot(spec, snapshot_path)
    with np.load(split_path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    _validate_split_arrays(
        arrays,
        spec,
        seed,
        float(config.data["test_size"]),
        float(config.data["numeric_missing_rate"]),
    )

    train_indices = arrays["train_indices"]
    test_indices = arrays["test_indices"]
    features = frame.drop(columns=[TARGET_COLUMN])
    target = _encode_target(frame, schema)
    X_train = features.iloc[train_indices].reset_index(drop=True)
    X_test = features.iloc[test_indices].reset_index(drop=True)
    train_mask = arrays["train_mask"]
    test_mask = arrays["test_mask"]
    X_train = _apply_mask(X_train, train_mask)
    X_test = _apply_mask(X_test, test_mask)
    return PreparedSplit(
        dataset=spec,
        seed=seed,
        X_train=X_train,
        X_test=X_test,
        y_train=target[train_indices],
        y_test=target[test_indices],
        train_indices=train_indices,
        test_indices=test_indices,
        train_mask=train_mask,
        test_mask=test_mask,
        split_sha256=_split_arrays_hash(train_indices, test_indices, train_mask, test_mask),
        split_file_sha256=sha256_file(split_path),
        snapshot_sha256=schema["snapshot_sha256"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare OpenML snapshots, splits and missing-value masks")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--datasets", nargs="*", help="Optional subset of dataset names")
    parser.add_argument("--force", action="store_true", help="Redownload snapshots and regenerate splits")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = prepare_all(config, set(args.datasets) if args.datasets else None, args.force)
    prepared = ", ".join(manifest["datasets"])
    print(f"Prepared datasets: {prepared}")
    print(f"Manifest: {config.resolve(config.data['manifest_path'])}")


if __name__ == "__main__":
    main()
