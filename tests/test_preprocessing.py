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
    positions = splits["source_positions"]
    names = ("train", "calib", "test")
    order = np.concatenate([positions[k] for k in names])
    np.testing.assert_array_equal(order, np.random.RandomState(42).permutation(len(order)))
    hashes = [set(pd.util.hash_pandas_object(splits[k][splits["all_features"]], index=False))
              for k in names]
    for i in range(len(names)):
        for j in range(i):
            assert hashes[i].isdisjoint(hashes[j])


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


def test_heldout_changes_cannot_affect_other_rows_predictors(monkeypatch):
    from src.data.dataset_loader import MHASDatasetLoader
    loader = MHASDatasetLoader()
    raw = loader.load_raw_data().iloc[:200].copy()
    raw["salud"] = np.arange(len(raw), dtype=float)
    raw["edo_civil"] = raw["salud"]
    order = np.random.RandomState(42).permutation(len(raw))
    # Include genuinely missing values in all three partitions.
    raw.loc[raw.index[order[[1, 141, 171]]], ["recuerdo1", "salud", "edo_civil"]] = np.nan
    monkeypatch.setattr(loader, "load_raw_data", lambda: raw.copy())
    before = loader.get_multimodal_splits(include_biological=True)
    original_labels = loader.preprocess_data(raw)["dementia_risk"]
    for name, positions in before["source_positions"].items():
        np.testing.assert_array_equal(before[name]["dementia_risk"], original_labels.iloc[positions])
    for name in ("calib", "test"):
        changed = before["source_positions"][name][::2]
        raw.loc[raw.index[changed], ["edad", "recuerdo1", "edo_civil", "salud"]] = [90, 100, 900, 900]
    after = loader.get_multimodal_splits(include_biological=True)
    columns = before["all_features"]
    for name in ("train", "calib", "test"):
        keep = slice(None) if name == "train" else slice(1, None, 2)
        pd.testing.assert_frame_equal(before[name][columns].iloc[keep], after[name][columns].iloc[keep])


def test_nt5_detects_copied_predictors(splits, monkeypatch):
    from src.data.dataset_loader import MHASDatasetLoader
    from src.evaluation.negative_tests import MandatoryNegativeTestCampaign
    altered = dict(splits, test=splits["test"].copy())
    cols = splits["all_features"]
    altered["test"].loc[0, cols] = splits["train"].loc[0, cols]
    loader = MHASDatasetLoader()
    monkeypatch.setattr(loader, "get_multimodal_splits", lambda: altered)
    audit = MandatoryNegativeTestCampaign(None, loader).run_nt5_leakage_audit()
    assert audit["status"] == "HOLD"
    assert audit["overlap"]["train/test"]["predictor_vectors"] >= 1
