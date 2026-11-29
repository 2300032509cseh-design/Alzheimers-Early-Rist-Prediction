import numpy as np

from src.evaluation.calibration_selection import compare_calibration_on_training_folds


def test_calibration_comparison_is_reproducible_and_training_only(splits):
    train = splits["train"].iloc[:1000].copy()
    features = splits["all_features"]
    first = compare_calibration_on_training_folds(train, features)
    second = compare_calibration_on_training_folds(train, features)

    assert first == second
    assert first["training_rows"] == len(train)
    assert first["n_splits"] == 5
    assert first["seed"] == 42
    assert first["selected_method"] in {"raw", "platt", "isotonic"}
    assert "confidence interval" in first["uncertainty"]
    for method in ("raw", "platt", "isotonic"):
        for metric in ("auroc", "ece", "brier_score"):
            result = first["metrics"][method][metric]
            assert len(result["folds"]) == 5
            assert np.isfinite(result["mean"])
            assert np.isfinite(result["std"])
            assert result["std"] >= 0
        assert all(row["validation"] <= len(train) for row in first["fold_sizes"])


def test_selection_rejects_training_data_with_one_class():
    import pandas as pd
    import pytest

    frame = pd.DataFrame({"feature": np.arange(20), "dementia_risk": np.zeros(20, dtype=int)})
    with pytest.raises(ValueError, match="both target classes"):
        compare_calibration_on_training_folds(frame, ["feature"])
