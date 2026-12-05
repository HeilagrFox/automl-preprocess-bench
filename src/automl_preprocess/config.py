from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    openml_id: int
    version: int
    positive_class: str
    negative_class: str


@dataclass(frozen=True)
class Config:
    path: Path
    root: Path
    raw: dict[str, Any]

    @property
    def datasets(self) -> list[DatasetSpec]:
        return [
            DatasetSpec(
                name=str(item["name"]),
                openml_id=int(item["openml_id"]),
                version=int(item["version"]),
                positive_class=str(item["positive_class"]),
                negative_class=str(item["negative_class"]),
            )
            for item in self.raw["datasets"]
        ]

    @property
    def data(self) -> dict[str, Any]:
        return self.raw["data"]

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw["experiment"]

    @property
    def models(self) -> dict[str, Any]:
        return self.raw["models"]

    @property
    def strategies(self) -> list[str]:
        return [str(value) for value in self.raw["strategies"]]

    @property
    def adaptive_rules(self) -> dict[str, Any]:
        return self.raw["adaptive_rules"]

    def resolve(self, relative_path: str) -> Path:
        path = Path(relative_path)
        return path if path.is_absolute() else self.root / path


def load_config(path: str | Path) -> Config:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Experiment configuration must be a YAML mapping")

    required = {
        "data",
        "datasets",
        "strategies",
        "models",
        "adaptive_rules",
        "experiment",
        "statistics",
    }
    missing = sorted(required.difference(raw))
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")

    if not raw["datasets"]:
        raise ValueError("At least one dataset is required")
    names = [item["name"] for item in raw["datasets"]]
    if len(names) != len(set(names)):
        raise ValueError("Dataset names must be unique")
    if set(raw["strategies"]) != {"B0", "B1", "A"}:
        raise ValueError("Strategies must contain exactly B0, B1 and A")
    if not 0 < float(raw["data"]["test_size"]) < 1:
        raise ValueError("data.test_size must be between 0 and 1")
    if not 0 <= float(raw["data"]["numeric_missing_rate"]) <= 1:
        raise ValueError("data.numeric_missing_rate must be between 0 and 1")

    seeds = [int(seed) for seed in raw["experiment"]["seeds"]]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("experiment.seeds must be non-empty and unique")

    return Config(path=config_path, root=config_path.parent.parent, raw=raw)
