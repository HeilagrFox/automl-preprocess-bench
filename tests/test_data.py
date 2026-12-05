import numpy as np
import pandas as pd

from automl_preprocess.data import make_missing_mask


def test_missing_mask_is_deterministic_and_per_column():
    frame = pd.DataFrame(
        {
            "a": np.arange(10.0),
            "b": np.where(np.arange(10) < 2, np.nan, np.arange(10.0) * 2),
            "c": list("abcdefghij"),
        }
    )
    first = make_missing_mask(frame, ["a", "b"], 0.2, np.random.default_rng(123))
    second = make_missing_mask(frame, ["a", "b"], 0.2, np.random.default_rng(123))
    np.testing.assert_array_equal(first, second)
    assert first[:, 0].sum() == 2
    assert first[:, 1].sum() == 1
    assert not first[:, 2].any()


def test_existing_missing_values_reduce_masked_observed_cells():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
    mask = make_missing_mask(frame, ["a"], 0.5, np.random.default_rng(123))
    assert mask.sum() == 2
    assert not mask[1, 0]
