import hashlib

import numpy as np

from config.config import CFG
from src.data.feature_registry import COGNITIVE
from src.evaluation import controlled_model_comparison as comparison
from src.models.calibration_layer import ProbabilityCalibrator


def test_controlled_comparison_uses_shared_config_and_disjoint_calibration(
    splits, monkeypatch, tmp_path
):
    calls = {"models": [], "calibration_labels": []}

    class FakeEstimator:
        def fit(self, features, labels):
            self.columns = list(features.columns)
            calls["models"].append((self.columns, len(features), labels.index.tolist()))

        def predict_proba(self, features):
            score = features.iloc[:, 0].to_numpy(dtype=float)
            probabilities = 1 / (1 + np.exp(-score))
            return np.column_stack([1 - probabilities, probabilities])

    class FakeModel:
        def __init__(self, **kwargs):
            calls.setdefault("configs", []).append(kwargs)
            self.model = FakeEstimator()
            self.isotonic_calibrator = FakeCalibrator("isotonic")

    class FakeCalibrator:
        calculate_ece = staticmethod(ProbabilityCalibrator.calculate_ece)

        def __init__(self, method):
            assert method == "isotonic"

        def fit(self, probabilities, labels):
            calls["calibration_labels"].append(np.asarray(labels).copy())

        def calibrate(self, probabilities):
            return np.asarray(probabilities)

    monkeypatch.setattr(comparison, "MultimodalCalibratedModel", FakeModel)
    monkeypatch.setattr(comparison, "ProbabilityCalibrator", FakeCalibrator)
    train = splits["train"].iloc[:1000].copy()
    calibration = splits["calib"].copy()
    selected = [feature for feature in splits["feature_domains"]["cognitive"]
                if feature in splits["all_features"]]
    result = comparison.compare_feature_sets_on_training(
        train, calibration, splits["all_features"]
    )

    assert result["partitions"] == {
        "train_rows": len(train), "calibration_rows": len(calibration),
        "test_rows": None, "test_used": False,
    }
    assert result["feature_counts"]["O2_cognitive_only"] == len(selected)
    assert result["feature_counts"]["O3_multimodal"] == len(splits["all_features"])
    assert all(config == comparison._model_config() for config in calls["configs"])
    assert all(config == calls["configs"][0] for config in calls["configs"])
    assert all(columns == selected for columns, _, _ in calls["models"][0::2])
    assert all(columns == splits["all_features"] for columns, _, _ in calls["models"][1::2])
    assert len(calls["calibration_labels"]) == 12
    assert len(result["metrics"]["O2_cognitive_only"]["raw"]["auroc"]["folds"]) == 5
    assert set(result["metrics"]["O3_multimodal"]) == {"raw", "isotonic"}
    assert set(result["metrics"]["O3_multimodal"]["raw"]) == {
        "auroc", "ece", "brier_score"
    }
    assert result["existing_system_comparison"]["metrics"] is None


def test_comparison_saving_does_not_touch_historical_results(tmp_path, splits):
    historical = tmp_path / "evaluation_report.json"
    selection = tmp_path / "calibration_selection.json"
    historical.write_text("historical evaluation", encoding="utf-8")
    selection.write_text("historical selection", encoding="utf-8")
    before = [hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (historical, selection)]
    output = tmp_path / "controlled_model_comparison_v1.json"
    report = {
        "schema_version": 1,
        "test_used": False,
        "training_rows": len(splits["train"]),
        "calibration_rows": len(splits["calib"]),
    }
    comparison.save_comparison(report, output)
    after = [hashlib.sha256(path.read_bytes()).hexdigest()
             for path in (historical, selection)]
    assert before == after
    assert output.exists()
