"""Training-only, reproducible comparison of probability calibration methods."""
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from config.config import CFG
from src.models.calibration_layer import ProbabilityCalibrator
from src.models.multimodal_model import MultimodalCalibratedModel


def compare_calibration_on_training_folds(
    train_df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "dementia_risk",
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Estimate method metrics using training rows only.

    Each outer validation fold is scored by a model fit on a disjoint subset.
    A further split of that subset reserves calibration rows for Platt/isotonic.
    """
    y = train_df[target_col].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Training-fold comparison requires both target classes")
    if np.min(np.bincount(y.astype(int))) < n_splits:
        raise ValueError("Each target class must have at least n_splits rows")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics = {name: [] for name in ("raw", "platt", "isotonic")}
    fold_sizes = []
    model_config = {key: value for key, value in CFG["lgbm"].items() if key != "verbose"}

    for fold_index, (development_indices, validation_indices) in enumerate(
        cv.split(train_df[feature_cols], y)
    ):
        development = train_df.iloc[development_indices]
        validation = train_df.iloc[validation_indices]
        fit_indices, calibration_indices = train_test_split(
            np.arange(len(development)),
            test_size=0.15,
            random_state=seed + fold_index,
            stratify=development[target_col],
        )
        fitting = development.iloc[fit_indices]
        calibration = development.iloc[calibration_indices]
        model = MultimodalCalibratedModel(**model_config)
        model.model.fit(fitting[feature_cols], fitting[target_col])

        calibration_raw = model.model.predict_proba(calibration[feature_cols])[:, 1]
        validation_raw = model.model.predict_proba(validation[feature_cols])[:, 1]
        calibrators = {
            "platt": ProbabilityCalibrator("platt"),
            "isotonic": ProbabilityCalibrator("isotonic"),
        }
        predictions = {"raw": validation_raw}
        for name, calibrator in calibrators.items():
            calibrator.fit(calibration_raw, calibration[target_col].to_numpy())
            predictions[name] = calibrator.calibrate(validation_raw)

        validation_y = validation[target_col].to_numpy()
        for name, probabilities in predictions.items():
            fold_metrics[name].append({
                "auroc": float(roc_auc_score(validation_y, probabilities)),
                "ece": float(ProbabilityCalibrator.calculate_ece(validation_y, probabilities)),
                "brier_score": float(brier_score_loss(validation_y, probabilities)),
            })
        fold_sizes.append({
            "fit": len(fitting), "calibration": len(calibration),
            "validation": len(validation),
        })

    summary = {}
    for name, folds in fold_metrics.items():
        summary[name] = {
            metric: {
                "mean": float(np.mean([fold[metric] for fold in folds])),
                "std": float(np.std([fold[metric] for fold in folds], ddof=1)),
                "folds": [fold[metric] for fold in folds],
            }
            for metric in ("auroc", "ece", "brier_score")
        }

    # Predeclared selection rule: lowest mean validation Brier score.
    selected = min(summary, key=lambda name: summary[name]["brier_score"]["mean"])
    return {
        "protocol": "five-fold stratified CV on training partition only",
        "selection_metric": "mean validation Brier score",
        "selected_method": selected,
        "n_splits": n_splits,
        "seed": seed,
        "training_rows": len(train_df),
        "fold_sizes": fold_sizes,
        "metrics": summary,
        "uncertainty": "fold standard deviation; descriptive, not a confidence interval",
    }
