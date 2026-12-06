from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .analysis import REQUIRED_RECORD_KEYS
from .config import Config, load_config
from .utils import read_json, sha256_file


def verify(config: Config, series: str) -> dict[str, Any]:
    problems: list[str] = []

    manifest_path = config.resolve(config.data["manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError("data/manifest.json is missing; run prepare-data first")
    manifest = read_json(manifest_path)
    for name, dataset in manifest["datasets"].items():
        snapshot = config.root / dataset["snapshot"]
        if not snapshot.exists() or sha256_file(snapshot) != dataset["snapshot_sha256"]:
            problems.append(f"snapshot hash mismatch: {name}")
        for split in dataset["splits"]:
            split_path = config.root / split["path"]
            if not split_path.exists() or sha256_file(split_path) != split["sha256"]:
                problems.append(f"split hash mismatch: {name} seed {split['seed']}")

    expected = {
        f"{spec.name}__{model}__{strategy}__{seed}"
        for spec in config.datasets
        for model in config.models
        for strategy in config.strategies
        for seed in config.experiment["seeds"]
    }
    raw_dir = config.root / "results" / series / "raw"
    records: dict[str, dict[str, Any]] = {}
    if raw_dir.is_dir():
        for path in raw_dir.glob("*.json"):
            records[path.stem] = read_json(path)
    for run_id in sorted(expected.difference(records)):
        problems.append(f"missing run: {run_id}")

    statuses: dict[str, int] = {}
    for run_id, record in sorted(records.items()):
        status = str(record.get("status", "error"))
        statuses[status] = statuses.get(status, 0) + 1
        missing = REQUIRED_RECORD_KEYS.difference(record)
        if missing:
            problems.append(f"{run_id}: missing keys {sorted(missing)}")
            continue
        if status != "success":
            problems.append(f"{run_id}: status {status}")
        if record["environment"]["config_sha256"] != manifest["config_sha256"]:
            problems.append(f"{run_id}: config hash differs from prepared-data configuration")

    return {
        "series": series,
        "expected_runs": len(expected),
        "found_runs": len(records),
        "statuses": statuses,
        "problems": problems,
        "passed": not problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify data hashes and raw run records")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--series", default="reference")
    args = parser.parse_args()
    report = verify(load_config(args.config), args.series)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
