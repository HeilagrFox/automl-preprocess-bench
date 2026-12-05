import pandas as pd

from automl_preprocess.profiling import adaptive_decisions, profile_train


def test_adaptive_rules_use_train_statistics(config):
    frame = pd.DataFrame(
        {
            "skewed": [0.0] * 90 + [100.0] * 10,
            "regular": list(range(100)),
            "category": pd.Series([None] * 5 + ["x"] * 95, dtype="string"),
        }
    )
    profile = profile_train(frame)
    decisions = adaptive_decisions(profile, config.adaptive_rules)
    assert decisions["skewed"]["imputer"] == "median"
    assert decisions["skewed"]["scaler"] == "RobustScaler"
    assert decisions["regular"]["imputer"] == "mean"
    assert decisions["category"]["imputer"] == "constant"
