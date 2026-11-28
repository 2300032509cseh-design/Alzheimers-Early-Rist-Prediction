"""Unit tests: ECE formula correctness."""
import pytest
import numpy as np
from src.models.calibration_layer import ProbabilityCalibrator


def test_ece_perfect_calibration():
    """Perfect calibration → ECE == 0."""
    y    = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
    probs = np.array([0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1])
    ece = ProbabilityCalibrator.calculate_ece(y, probs, n_bins=5)
    assert ece < 0.05


def test_ece_overconfident():
    """All probs = 0.9 but 50% positive → high ECE."""
    y    = np.array([0, 1] * 50)
    probs = np.full(100, 0.9)
    ece = ProbabilityCalibrator.calculate_ece(y, probs, n_bins=10)
    assert ece > 0.30


def test_ece_underconfident():
    """All probs = 0.1 but 80% positive → high ECE."""
    y    = np.ones(100); y[:20] = 0
    probs = np.full(100, 0.1)
    ece = ProbabilityCalibrator.calculate_ece(y, probs, n_bins=10)
    assert ece > 0.50


def test_ece_range():
    """ECE must always be in [0, 1]."""
    rng = np.random.default_rng(0)
    y    = rng.integers(0, 2, 200).astype(float)
    probs = rng.uniform(0, 1, 200)
    ece = ProbabilityCalibrator.calculate_ece(y, probs)
    assert 0.0 <= ece <= 1.0
