from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl_preprocess.config import load_config
from automl_preprocess.data import PreparedSplit


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1] / "configs" / "experiment.yaml")


@pytest.fixture
def prepared_split(config):
    rng = np.random.default_rng(42)
    rows = 80
    X = pd.DataFrame(
        {
            "skewed": np.concatenate([np.zeros(rows - 24), np.full(8, 100.0), rng.normal(size=16)]),
            "regular": rng.normal(size=rows),
            "category": pd.Series(rng.choice(["a", "b", "c"], size=rows), dtype="string"),
            "constant": 1.0,
        }
    )
    X.loc[[2, 5, 8, 13], "category"] = pd.NA
    y = np.asarray([0, 1] * (rows // 2), dtype=np.int64)
    split = int(rows * 0.8)
    return PreparedSplit(
        dataset=config.datasets[0],
        seed=101,
        X_train=X.iloc[:split].reset_index(drop=True),
        X_test=X.iloc[split:].reset_index(drop=True),
        y_train=y[:split],
        y_test=y[split:],
        train_indices=np.arange(split),
        test_indices=np.arange(split, rows),
        train_mask=np.zeros((split, X.shape[1]), dtype=np.bool_),
        test_mask=np.zeros((rows - split, X.shape[1]), dtype=np.bool_),
        split_sha256="split-test",
        split_file_sha256="split-file-test",
        snapshot_sha256="snapshot-test",
    )
