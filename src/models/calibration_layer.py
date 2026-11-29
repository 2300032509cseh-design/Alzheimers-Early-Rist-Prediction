import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

class ProbabilityCalibrator:
    """
    O3 Probability Calibration Layer using Platt Scaling (Sigmoidal) and Isotonic Regression.
    Reduces Expected Calibration Error (ECE) to guarantee reliable risk percentages for clinical use.
    """
    def __init__(self, method: str = "isotonic"):
        self.method = method.lower()
        if self.method == "platt":
            self.calibrator = LogisticRegression(C=1e5, solver="lbfgs")
        elif self.method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds="clip")
        else:
            raise ValueError(f"Unknown calibration method: {method}. Choose 'platt' or 'isotonic'.")

    def fit(self, uncalibrated_probs: np.ndarray, y_true: np.ndarray):
        uncalibrated_probs = np.clip(uncalibrated_probs, 1e-6, 1 - 1e-6)
        if self.method == "platt":
            # Platt scaling operates on log-odds / logits
            logits = np.log(uncalibrated_probs / (1 - uncalibrated_probs)).reshape(-1, 1)
            self.calibrator.fit(logits, y_true)
        else:
            self.calibrator.fit(uncalibrated_probs, y_true)

    def calibrate(self, uncalibrated_probs: np.ndarray) -> np.ndarray:
        uncalibrated_probs = np.clip(uncalibrated_probs, 1e-6, 1 - 1e-6)
        if self.method == "platt":
            logits = np.log(uncalibrated_probs / (1 - uncalibrated_probs)).reshape(-1, 1)
            return self.calibrator.predict_proba(logits)[:, 1]
        else:
            return self.calibrator.predict(uncalibrated_probs)

    @staticmethod
    def calculate_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        bins = calibration_bins(y_true, y_prob, n_bins)
        return sum(b["count"] * abs(b["observed"] - b["predicted"]) for b in bins) / len(y_true)


def calibration_bins(y_true, y_prob, n_bins=10):
    """Nonempty reliability bins: [0, first edge], then (left, right]."""
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected equally sized, nonempty 1-D labels and probabilities")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    index = np.searchsorted(np.linspace(0, 1, n_bins + 1)[1:-1], p)
    bins = []
    for i in np.unique(index):
        mask = index == i
        bins.append({"count": int(mask.sum()), "predicted": float(p[mask].mean()),
                     "observed": float(y[mask].mean())})
    return bins
