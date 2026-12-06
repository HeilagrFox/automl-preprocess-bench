"""Calibration of the metric pipeline against hand-computed values."""

import numpy as np
import pytest

from automl_preprocess.experiment import compute_metrics

Y_TRUE = np.asarray([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
Y_PRED = np.asarray([0, 0, 1, 0, 1, 1, 1, 1], dtype=np.int64)
# F1(class 0) = 2/3, F1(class 1) = 4/5 -> macro-F1 = 11/15.
PROBABILITIES = np.asarray([0.1, 0.2, 0.7, 0.4, 0.6, 0.7, 0.8, 0.9])


def test_macro_f1_matches_hand_computed_value():
    predictions, metrics = compute_metrics(Y_TRUE, PROBABILITIES, threshold=0.5)
    np.testing.assert_array_equal(predictions, Y_PRED)
    assert metrics["macro_f1"] == pytest.approx(11 / 15, abs=1e-12)


def test_roc_auc_is_one_for_perfect_ranking():
    perfectly_ranked = np.asarray([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    _, metrics = compute_metrics(Y_TRUE, perfectly_ranked, threshold=0.5)
    assert metrics["roc_auc"] == pytest.approx(1.0, abs=1e-12)


def test_threshold_is_applied_to_probabilities():
    predictions, _ = compute_metrics(Y_TRUE, PROBABILITIES, threshold=0.65)
    np.testing.assert_array_equal(
        predictions, np.asarray([0, 0, 1, 0, 0, 1, 1, 1], dtype=np.int64)
    )
