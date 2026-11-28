"""Unit tests: Platt and Isotonic calibrators fit & ECE ≤ 0.05."""
import pytest
import numpy as np
from src.models.calibration_layer import ProbabilityCalibrator


def test_platt_calibrator_fits(trained_model, splits):
    assert trained_model.is_calibrated


def test_isotonic_ece_below_threshold(trained_model, splits):
    test_df = splits["test"]
    iso_p   = trained_model.predict_proba(test_df, method="isotonic")
    y       = test_df["dementia_risk"].values
    ece     = ProbabilityCalibrator.calculate_ece(y, iso_p)
    assert ece <= 0.05, f"Isotonic ECE {ece:.4f} exceeds 0.05 threshold"


def test_platt_ece_below_threshold(trained_model, splits):
    test_df = splits["test"]
    platt_p = trained_model.predict_proba(test_df, method="platt")
    y       = test_df["dementia_risk"].values
    ece     = ProbabilityCalibrator.calculate_ece(y, platt_p)
    assert ece <= 0.05, f"Platt ECE {ece:.4f} exceeds 0.05 threshold"


def test_calibrated_probs_in_unit_interval(trained_model, splits):
    test_df = splits["test"]
    for method in ["platt", "isotonic"]:
        p = trained_model.predict_proba(test_df, method=method)
        assert (p >= 0).all() and (p <= 1).all(), f"{method}: probabilities out of [0,1]"


def test_isotonic_ece_better_than_uncalibrated(trained_model, splits):
    test_df  = splits["test"]
    y        = test_df["dementia_risk"].values
    raw_p    = trained_model.predict_uncalibrated(test_df)
    iso_p    = trained_model.predict_proba(test_df, method="isotonic")
    ece_raw  = ProbabilityCalibrator.calculate_ece(y, raw_p)
    ece_iso  = ProbabilityCalibrator.calculate_ece(y, iso_p)
    assert ece_iso <= ece_raw, f"Isotonic ECE {ece_iso:.4f} worse than raw {ece_raw:.4f}"
