"""Unit tests: preprocessing, target variable, splits."""
import pytest
import pandas as pd
import numpy as np


def test_splits_sizes(splits):
    tr, ca, te = splits["train"], splits["calib"], splits["test"]
    total = len(tr) + len(ca) + len(te)
    assert len(tr) / total == pytest.approx(0.70, abs=0.02)
    assert len(ca) / total == pytest.approx(0.15, abs=0.02)


def test_no_overlap(splits):
    """Train / calib / test must be strictly disjoint."""
    tr = set(splits["train"].index.tolist())
    ca = set(splits["calib"].index.tolist())
    te = set(splits["test"].index.tolist())
    # After reset_index each split has 0-based indices; check via row content hashes
    tr_h = set(pd.util.hash_pandas_object(splits["train"][["edad","sexo","recuerdo1"]]).tolist())
    ca_h = set(pd.util.hash_pandas_object(splits["calib"][["edad","sexo","recuerdo1"]]).tolist())
    te_h = set(pd.util.hash_pandas_object(splits["test"] [["edad","sexo","recuerdo1"]]).tolist())
    assert len(tr_h & ca_h) == 0, "Train/calib overlap!"
    assert len(tr_h & te_h) == 0, "Train/test overlap!"
    assert len(ca_h & te_h) == 0, "Calib/test overlap!"


def test_target_prevalence(splits):
    """Target prevalence should be between 10% and 40%."""
    for split_name in ["train", "calib", "test"]:
        prev = splits[split_name]["dementia_risk"].mean()
        assert 0.10 <= prev <= 0.40, f"{split_name} prevalence {prev:.3f} out of range"


def test_cognitive_features_present(splits):
    expected = ["recuerdo1", "recuerdo2", "visualscan", "orientacion", "serial7"]
    for col in expected:
        assert col in splits["train"].columns, f"Missing cognitive column: {col}"


def test_no_target_in_features(splits):
    """The target column must not appear in the feature list."""
    assert "dementia_risk" not in splits["all_features"]


def test_feature_registry_coverage(splits):
    """All features in all_features must exist as columns in train."""
    missing = [f for f in splits["all_features"] if f not in splits["train"].columns]
    assert missing == [], f"Features in registry missing from train: {missing}"
