import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import education_disparity as ed


def test_missing_education_and_one_class_groups():
    frame = pd.DataFrame({ed.GROUP: [ed.LOW, ed.LOW, ed.HIGH, None],
                          ed.TARGET: [1, 1, 0, 1], "edad": [70, 80, 60, 50]})
    summary = ed.describe_partition(frame, ["edad"])
    assert summary["missing_education"] == 1
    assert summary["groups"][ed.LOW]["predictor_means"]["edad"] == 75
    scores = ed.summarize_scores(frame, np.array([.5, .7, 0., 1.]))
    low = scores["subgroups"][ed.LOW]
    assert low["tpr"] == 1 and low["fpr"] is None and low["auroc"] is None
    assert low["ece"] == pytest.approx(.4)
    assert low["brier"] == pytest.approx(.17)
    assert scores["subgroups"][ed.HIGH]["tpr"] is None
    assert scores["low_over_high_mean_score"] is None
    json.dumps(scores, allow_nan=False)


def test_paired_models_and_disjoint_isotonic_folds(monkeypatch):
    def partition(start):
        x = np.arange(start, start + 60)
        return pd.DataFrame({"recuerdo1": x / 200, "edad": x, ed.TARGET: x % 2,
                             ed.GROUP: np.where(x % 3, ed.LOW, ed.HIGH)})

    train, calib = partition(0), partition(100)
    fitted_columns = []

    class Model:
        def __init__(self, **kwargs):
            self.model = self

        def fit(self, x, y):
            assert x["recuerdo1"].max() < .5
            fitted_columns.append(list(x))

        def predict_proba(self, x):
            p = x["recuerdo1"].to_numpy()
            return np.column_stack((1 - p, p))

    predictions = []

    class Calibrator(ed.ProbabilityCalibrator):
        def fit(self, scores, y):
            self.fitting = set(scores)
            super().fit(scores, y)

        def calibrate(self, scores):
            assert self.fitting.isdisjoint(scores)
            predictions.extend(scores)
            return super().calibrate(scores)

    monkeypatch.setattr(ed, "MultimodalCalibratedModel", Model)
    monkeypatch.setattr(ed, "ProbabilityCalibrator", Calibrator)
    report = ed.investigate(train, calib, ["recuerdo1", "edad"])
    assert fitted_columns == [["recuerdo1"], ["recuerdo1", "edad"]]
    assert sorted(predictions) == sorted(list(calib["recuerdo1"]) * 2)
    assert report["nt1_inclusive_bounds"] == [.8, 1.2]
    for result in report["models"].values():
        assert result["isotonic"]["threshold"] == .5
        assert result["raw"]["subgroups"][ed.HIGH]["n_samples"] == 20
    json.dumps(report, allow_nan=False)