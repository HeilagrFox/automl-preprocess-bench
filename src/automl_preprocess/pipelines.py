from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler


def normalise_categoricals(features: pd.DataFrame) -> pd.DataFrame:
    result = features.copy()
    for column in result.columns:
        if not is_numeric_dtype(result[column]):
            series = result[column]
            result[column] = series.astype(object).where(series.notna(), np.nan)
    return result


def usable_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    keep = [column for column in features.columns if features[column].notna().any() and features[column].nunique(dropna=True) > 1]
    dropped = [str(column) for column in features.columns if column not in keep]
    return keep, dropped


def _missing_token(series: pd.Series, requested: str) -> str:
    existing = set(series.dropna().astype(str))
    token = requested
    suffix = 1
    while token in existing:
        token = f"{requested}_{suffix}"
        suffix += 1
    return token


def build_preprocessor(
    features: pd.DataFrame,
    strategy: str,
    rules: dict[str, Any],
    decisions: dict[str, Any] | None = None,
) -> tuple[ColumnTransformer, dict[str, Any]]:
    if strategy not in {"B0", "B1", "A"}:
        raise ValueError(f"Unknown strategy: {strategy}")
    keep, dropped = usable_columns(features)
    if not keep:
        raise ValueError("No non-constant, non-empty feature columns remain")
    if strategy == "A" and decisions is None:
        raise ValueError("Adaptive strategy requires train-only decisions")

    transformers = []
    selected: dict[str, Any] = {}
    for index, column in enumerate(keep):
        numeric = is_numeric_dtype(features[column])
        if numeric:
            if strategy == "B0":
                imputation, scaling = "median", None
            elif strategy == "B1":
                imputation, scaling = "mean", "StandardScaler"
            else:
                choice = decisions[str(column)]
                imputation, scaling = choice["imputer"], choice["scaler"]
            steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy=imputation))]
            if scaling == "StandardScaler":
                steps.append(("scaler", StandardScaler()))
            elif scaling == "RobustScaler":
                steps.append(("scaler", RobustScaler()))
            transformers.append((f"num_{index}", Pipeline(steps), [column]))
            selected[str(column)] = {"imputer": imputation, "scaler": scaling}
        else:
            if strategy == "A":
                imputation = decisions[str(column)]["imputer"]
            else:
                imputation = "most_frequent"
            if imputation == "constant":
                token = _missing_token(features[column], str(rules["missing_token"]))
                imputer = SimpleImputer(strategy="constant", fill_value=token)
            else:
                token = None
                imputer = SimpleImputer(strategy="most_frequent")
            encoder = OneHotEncoder(handle_unknown="ignore")
            transformers.append(
                (f"cat_{index}", Pipeline([("imputer", imputer), ("encoder", encoder)]), [column])
            )
            selected[str(column)] = {
                "imputer": imputation,
                "encoder": "OneHotEncoder",
                "missing_token": token,
            }

    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    return preprocessor, {"dropped_columns": dropped, "selected_rules": selected}


def build_model(name: str, specification: dict[str, Any], seed: int):
    parameters = dict(specification.get("parameters", {}))
    parameters["random_state"] = seed
    model_class = specification["class"]
    if model_class == "LogisticRegression":
        return LogisticRegression(**parameters)
    if model_class == "RandomForestClassifier":
        parameters.setdefault("n_jobs", 1)
        return RandomForestClassifier(**parameters)
    raise ValueError(f"Unsupported model class: {model_class}")
