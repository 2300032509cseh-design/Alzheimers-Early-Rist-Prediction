"""Controlled O2/O3 feature-set comparison using training rows only."""
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from config.config import CFG
from src.data.feature_registry import COGNITIVE
from src.models.calibration_layer import ProbabilityCalibrator
from src.models.multimodal_model import MultimodalCalibratedModel

RESULT_PATH = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "controlled_model_comparison_v1.json"
)


def _model_config():
    return {key: value for key, value in CFG["lgbm"].items() if key != "verbose"}


def _feature_sets(all_features):
    o2 = [feature for feature in COGNITIVE if feature in all_features]
    o3 = list(all_features)
    if not o2 or not o3:
        raise ValueError("O2 and O3 feature sets must both be nonempty")
    return {"O2_cognitive_only": o2, "O3_multimodal": o3}


def _metrics(y_true, probabilities):
    return {
        "auroc": float(roc_auc_score(y_true, probabilities)),
        "ece": float(ProbabilityCalibrator.calculate_ece(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def compare_feature_sets_on_training(
    train_df,
    calib_df,
    all_features,
    target_col="dementia_risk",
    n_splits=5,
    seed=42,
):
    """Compare O2/O3 on reproducible training folds; calibrate on disjoint rows.

    The function intentionally accepts no test partition. Calibration-partition
    rows are used only for the final calibrator fit, never for reported metrics.
    """
    feature_sets = _feature_sets(all_features)
    y = train_df[target_col].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Training-fold comparison requires both target classes")
    if np.min(np.bincount(y.astype(int))) < n_splits:
        raise ValueError("Each target class must have at least n_splits rows")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model_config = _model_config()
    fold_results = {key: {"raw": [], "isotonic": []} for key in feature_sets}
    fold_sizes = []

    for fold_index, (development_idx, validation_idx) in enumerate(
        cv.split(train_df, y)
    ):
        development = train_df.iloc[development_idx]
        validation = train_df.iloc[validation_idx]
        fit_idx, calibration_idx = train_test_split(
            np.arange(len(development)),
            test_size=0.15,
            random_state=seed + fold_index,
            stratify=development[target_col],
        )
        fitting = development.iloc[fit_idx]
        calibration = development.iloc[calibration_idx]
        fold_sizes.append({
            "fit": len(fitting), "calibration": len(calibration),
            "validation": len(validation),
        })

        for name, features in feature_sets.items():
            model = MultimodalCalibratedModel(**model_config)
            model.model.fit(fitting[features], fitting[target_col])
            calibration_raw = model.model.predict_proba(calibration[features])[:, 1]
            validation_raw = model.model.predict_proba(validation[features])[:, 1]
            calibrator = ProbabilityCalibrator("isotonic")
            calibrator.fit(calibration_raw, calibration[target_col].to_numpy())
            validation_iso = calibrator.calibrate(validation_raw)
            validation_y = validation[target_col].to_numpy()
            fold_results[name]["raw"].append(_metrics(validation_y, validation_raw))
            fold_results[name]["isotonic"].append(_metrics(validation_y, validation_iso))

    summaries = {}
    for name, methods in fold_results.items():
        summaries[name] = {}
        for method, folds in methods.items():
            summaries[name][method] = {
                metric: {
                    "mean": float(np.mean([fold[metric] for fold in folds])),
                    "std": float(np.std([fold[metric] for fold in folds], ddof=1)),
                    "folds": [fold[metric] for fold in folds],
                }
                for metric in ("auroc", "ece", "brier_score")
            }

    # Final model/calibrator fitting uses only the authorized train/calibration
    # partitions. These fitted objects are not scored on calibration rows here.
    for features in feature_sets.values():
        final_model = MultimodalCalibratedModel(**model_config)
        final_model.model.fit(train_df[features], train_df[target_col])
        calibration_raw = final_model.model.predict_proba(calib_df[features])[:, 1]
        final_model.isotonic_calibrator.fit(
            calibration_raw, calib_df[target_col].to_numpy()
        )

    return {
        "schema_version": 1,
        "comparison": "controlled feature-set comparison",
        "protocol": "five-fold stratified CV within training partition",
        "calibration_method": "isotonic",
        "seed": seed,
        "n_splits": n_splits,
        "partitions": {
            "train_rows": len(train_df),
            "calibration_rows": len(calib_df),
            "test_rows": None,
            "test_used": False,
        },
        "shared_model_config": model_config,
        "feature_counts": {name: len(features) for name, features in feature_sets.items()},
        "fold_sizes": fold_sizes,
        "metrics": summaries,
        "uncertainty": "fold standard deviation; descriptive, not a confidence interval",
        "existing_system_comparison": {
            "description": (
                "Historical O2 versus O3 differs in both feature set and model "
                "configuration. It is not an architecture-only comparison."
            ),
            "o2_config": {
                "n_estimators": 100, "learning_rate": 0.05, "max_depth": 5,
                "num_leaves": 31, "random_state": 42,
            },
            "o3_config": model_config,
            "metrics": None,
            "status": "not reevaluated; held-out test evaluation not approved in this phase",
        },
    }


def save_comparison(result: Dict[str, Any], path=RESULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return path


if __name__ == "__main__":
    from src.data.dataset_loader import MHASDatasetLoader

    splits = MHASDatasetLoader().get_multimodal_splits()
    report = compare_feature_sets_on_training(
        splits["train"], splits["calib"], splits["all_features"],
        target_col=splits["target"],
    )
    output_path = save_comparison(report)
    print(f"Saved controlled comparison to {output_path}")
