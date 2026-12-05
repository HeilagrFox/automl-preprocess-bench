from automl_preprocess.experiment import execute_prepared_run
from automl_preprocess.pipelines import build_preprocessor, normalise_categoricals
from automl_preprocess.profiling import adaptive_decisions, profile_train


def test_preprocessor_drops_constant_columns(prepared_split, config):
    X = normalise_categoricals(prepared_split.X_train)
    profile = profile_train(X)
    decisions = adaptive_decisions(profile, config.adaptive_rules)
    preprocessor, metadata = build_preprocessor(X, "A", config.adaptive_rules, decisions)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert metadata["dropped_columns"] == ["constant"]
    assert "constant" not in metadata["selected_rules"]


def test_single_prepared_run_returns_metrics_and_predictions(prepared_split, config):
    result = execute_prepared_run(config, prepared_split, "LR", "A")
    assert result["status"] == "success"
    assert 0 <= result["metrics"]["macro_f1"] <= 1
    assert 0 <= result["metrics"]["roc_auc"] <= 1
    assert result["timing"]["tprep_seconds"] > 0
    assert result["timing"]["tfit_seconds"] > 0
    assert result["timing"]["ttotal_seconds"] >= result["timing"]["tfit_seconds"]
    assert len(result["predictions"]["y_true"]) == len(prepared_split.y_test)
    assert len(result["predictions"]["positive_probability"]) == len(prepared_split.y_test)
