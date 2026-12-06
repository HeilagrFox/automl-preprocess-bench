"""Leakage guard: mutating the test split must not change train-derived artefacts."""

import copy

import numpy as np
import pandas as pd
import pytest

from automl_preprocess.experiment import execute_prepared_run


def _mutated_test_split(prepared_split):
    mutated = copy.deepcopy(prepared_split)
    mutated.X_test = mutated.X_test.copy()
    for column in mutated.X_test.columns:
        if pd.api.types.is_numeric_dtype(mutated.X_test[column]):
            mutated.X_test[column] = 1e9
        else:
            mutated.X_test[column] = "unseen-category"
    return mutated


@pytest.mark.parametrize("strategy", ["B0", "B1", "A"])
def test_test_mutation_does_not_change_preprocessing(prepared_split, config, strategy):
    reference = execute(prepared_split, config, strategy)
    mutated = execute(_mutated_test_split(prepared_split), config, strategy)
    assert reference["profile"] == mutated["profile"]
    assert reference["preprocessing"] == mutated["preprocessing"]
    assert reference["model_parameters"] == mutated["model_parameters"]


def execute(split, config, strategy):
    return execute_prepared_run(config, split, "LR", strategy)


@pytest.mark.parametrize("strategy", ["B0", "B1", "A"])
@pytest.mark.parametrize("model", ["LR", "RF"])
def test_repeated_run_reproduces_metrics_and_predictions(prepared_split, config, strategy, model):
    first = execute_prepared_run(config, prepared_split, model, strategy)
    second = execute_prepared_run(config, prepared_split, model, strategy)
    assert first["metrics"] == second["metrics"]
    assert first["predictions"] == second["predictions"]
    assert first["preprocessing"] == second["preprocessing"]
