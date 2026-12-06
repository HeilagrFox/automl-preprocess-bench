"""Imputation, unknown-category and degenerate-column behaviour of all strategies."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from automl_preprocess.pipelines import build_preprocessor, normalise_categoricals
from automl_preprocess.profiling import adaptive_decisions, profile_train


def _frame() -> pd.DataFrame:
    return normalise_categoricals(
        pd.DataFrame(
            {
                "num": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
                "cat": pd.Series(["a", "b", None, "a", "b", "a"], dtype="string"),
                "empty": [np.nan] * 6,
                "constant": [3.14] * 6,
            }
        )
    )


@pytest.mark.parametrize("strategy", ["B0", "B1", "A"])
def test_empty_and_constant_columns_dropped_identically(strategy, config):
    X = _frame()
    decisions = adaptive_decisions(profile_train(X), config.adaptive_rules)
    preprocessor, metadata = build_preprocessor(X, strategy, config.adaptive_rules, decisions)
    assert metadata["dropped_columns"] == ["empty", "constant"]
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)


@pytest.mark.parametrize("strategy", ["B0", "B1", "A"])
def test_unknown_categories_in_test_are_ignored(strategy, config):
    X = _frame()
    decisions = adaptive_decisions(profile_train(X), config.adaptive_rules)
    preprocessor, _ = build_preprocessor(X, strategy, config.adaptive_rules, decisions)
    preprocessor.fit(X)
    X_test = X.copy()
    X_test.loc[0, "cat"] = "never-seen-category"
    X_test.loc[1, "num"] = np.nan
    transformed = preprocessor.transform(X_test)
    assert transformed.shape[0] == len(X_test)
    assert np.isfinite(np.asarray(transformed.todense() if hasattr(transformed, "todense") else transformed)).all()


def test_mean_vs_median_numeric_imputation(config):
    X = _frame()
    b1, meta_b1 = build_preprocessor(X, "B1", config.adaptive_rules)
    b0, meta_b0 = build_preprocessor(X, "B0", config.adaptive_rules)
    assert meta_b1["selected_rules"]["num"]["imputer"] == "mean"
    assert meta_b0["selected_rules"]["num"]["imputer"] == "median"
    assert meta_b1["selected_rules"]["num"]["scaler"] == "StandardScaler"
    assert meta_b0["selected_rules"]["num"]["scaler"] is None


def test_missing_token_collision_gets_suffix(config):
    X = normalise_categoricals(
        pd.DataFrame({"cat": pd.Series(["__MISSING__", "x", None, "x"], dtype="string")})
    )
    decisions = {"cat": {"imputer": "constant", "encoder": "OneHotEncoder"}}
    preprocessor, metadata = build_preprocessor(X, "A", config.adaptive_rules, decisions)
    assert metadata["selected_rules"]["cat"]["missing_token"] == "__MISSING___1"
    transformed = preprocessor.fit_transform(X)
    dense = transformed.todense() if hasattr(transformed, "todense") else transformed
    assert np.asarray(dense).sum() == len(X)  # every row keeps exactly one active category
