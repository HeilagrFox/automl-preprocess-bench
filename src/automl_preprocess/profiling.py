from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def profile_train(features: pd.DataFrame) -> dict[str, Any]:
    """Compute preprocessing decisions exclusively from the training dataframe."""
    columns: dict[str, Any] = {}
    for column in features.columns:
        series = features[column]
        missing_fraction = float(series.isna().mean())
        base: dict[str, Any] = {
            "missing_fraction": missing_fraction,
            "observed": int(series.notna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if is_numeric_dtype(series):
            observed = series.dropna().astype("float64")
            if len(observed) >= 3 and observed.nunique() > 1:
                skew_value = float(observed.skew())
                skew = skew_value if np.isfinite(skew_value) else 0.0
            else:
                skew = 0.0
            if observed.empty:
                q1 = q3 = iqr = 0.0
                outlier_fraction = 0.0
            else:
                q1 = float(observed.quantile(0.25))
                q3 = float(observed.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outlier_fraction = float(((observed < lower) | (observed > upper)).mean())
                else:
                    outlier_fraction = 0.0
            base.update(
                {
                    "kind": "numeric",
                    "skew": skew,
                    "q1": q1,
                    "q3": q3,
                    "iqr": float(iqr),
                    "outlier_fraction": outlier_fraction,
                }
            )
        else:
            base["kind"] = "categorical"
        columns[str(column)] = base
    return {"rows": int(len(features)), "columns": columns}


def adaptive_decisions(profile: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    decisions: dict[str, Any] = {}
    for column, values in profile["columns"].items():
        if values["kind"] == "numeric":
            robust = (
                abs(float(values["skew"])) > float(rules["skew_threshold"])
                or float(values["outlier_fraction"]) > float(rules["outlier_fraction_threshold"])
            )
            decisions[column] = {
                "imputer": "median" if robust else "mean",
                "scaler": "RobustScaler" if robust else "StandardScaler",
                "reason": "skew_or_outliers" if robust else "default",
            }
        else:
            use_missing_category = (
                float(values["missing_fraction"]) >= float(rules["categorical_missing_threshold"])
            )
            decisions[column] = {
                "imputer": "constant" if use_missing_category else "most_frequent",
                "encoder": "OneHotEncoder",
            }
    return decisions
