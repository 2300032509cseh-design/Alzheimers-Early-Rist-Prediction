"""Phase 3 analysis on frozen, separately exported development partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.data.feature_expansion import get_expanded_feature_list
from src.data.feature_registry import BEHAVIORAL, CLINICAL, COGNITIVE, DEMOGRAPHIC, TARGET
from src.evaluation.controlled_model_comparison import _feature_sets, _model_config
from src.evaluation.fairness_audit import SubgroupFairnessAuditor
from src.models.calibration_layer import ProbabilityCalibrator
from src.models.multimodal_model import MultimodalCalibratedModel

LOW = "Low Educ (<6 yrs)"
HIGH = "High Educ (>=6 yrs)"
GROUP = "edu_subgroup"
OUTPUT = Path(__file__).resolve().parents[2] / "results/education_disparity_investigation_v1.json"


def describe_partition(frame, features):
    groups = {}
    for label in (LOW, HIGH):
        rows = frame.loc[frame[GROUP].eq(label)]
        y = rows[TARGET]
        groups[label] = {
            "rows": len(rows), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
            "proxy_prevalence": float(y.mean()) if len(y) else None,
            "predictor_means": {
                col: float(rows[col].mean()) if rows[col].notna().any() else None
                for col in features
            },
        }
    return {"rows": len(frame), "missing_education": int(frame[GROUP].isna().sum()),
            "groups": groups}


def summarize_scores(frame, scores):
    audit = SubgroupFairnessAuditor().evaluate_subgroup_fairness(frame, scores, GROUP)
    means = {}
    for label, group in audit["subgroups"].items():
        mask = frame[GROUP].eq(label).fillna(False).to_numpy(dtype=bool)
        p, y = scores[mask], frame.loc[mask, TARGET].to_numpy()
        means[label] = float(p.mean())
        group.update({
            "score_mean": means[label],
            "score_quantiles": dict(zip(("p10", "p25", "median", "p75", "p90"),
                                        np.quantile(p, [.1, .25, .5, .75, .9]).tolist())),
            "ece": ProbabilityCalibrator.calculate_ece(y, p),
            "brier": float(brier_score_loss(y, p)),
        })
    ratio = means[LOW] / means[HIGH] if LOW in means and means.get(HIGH, 0) > 0 else None
    audit["low_over_high_mean_score"] = ratio
    return audit


def investigate(train, calib, features, n_splits=5, seed=42):
    for frame in (train, calib):
        if not frame[TARGET].isin([0, 1]).all() or frame[TARGET].nunique() != 2:
            raise ValueError("Each partition requires complete binary proxy labels and both classes")
        if not frame[GROUP].dropna().isin([LOW, HIGH]).all():
            raise ValueError("Unexpected education label")
    if calib[TARGET].value_counts().min() < n_splits:
        raise ValueError("Too few calibration rows per class for cross-fitting")
    config = _model_config()
    y = calib[TARGET].to_numpy()
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(calib, y))
    models = {}
    for name, columns in _feature_sets(features).items():
        model = MultimodalCalibratedModel(**config).model
        model.fit(train[columns], train[TARGET])
        raw = model.predict_proba(calib[columns])[:, 1]
        isotonic = np.empty_like(raw)
        for fitting, validation in folds:
            calibrator = ProbabilityCalibrator("isotonic")
            calibrator.fit(raw[fitting], y[fitting])
            isotonic[validation] = calibrator.calibrate(raw[validation])
        calibrated = summarize_scores(calib, isotonic)
        ratio = calibrated["low_over_high_mean_score"]
        status = "UNAVAILABLE" if ratio is None else ("PASS" if 0.8 <= ratio <= 1.2 else "HOLD")
        models[name] = {"features": columns, "raw": summarize_scores(calib, raw),
                        "isotonic": calibrated, "nt1_isotonic_status": status}
    return {
        "schema_version": 1, "seed": seed, "folds": n_splits, "model_config": config,
        "protocol": "Fit on train, score calibration rows with shared stratified out-of-fold isotonic calibration.",
        "interpretation": "Descriptive row-level associations with a cognitive and functional proxy. "
                          "Some predictors also contribute to the proxy. Small class denominators limit rate precision.",
        "nt1_inclusive_bounds": [0.8, 1.2],
        "train": describe_partition(train, features), "calibration": describe_partition(calib, features),
        "models": models,
    }


def read_partition(path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Supply a prepared CSV or Parquet partition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    args = parser.parse_args()
    if args.train.samefile(args.calibration):
        parser.error("Training and calibration must be distinct partitions")
    train, calib = read_partition(args.train), read_partition(args.calibration)
    features = get_expanded_feature_list(train, COGNITIVE + DEMOGRAPHIC + BEHAVIORAL + CLINICAL)
    report = investigate(train, calib, features)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")