"""
Modality Ablation Study
=======================
Trains one LightGBM + Isotonic calibrator per modality set in MODALITY_SETS,
then evaluates AUROC, ECE, and the equalized-odds gap (sex subgroup).

Results are saved to results/ablation_report.json.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
# Force UTF-8 output so Unicode characters render on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.data.dataset_loader import MHASDatasetLoader
from src.data.feature_registry import MODALITY_SETS, BIOLOGICAL, TARGET
from src.data.biological_features import add_simulated_biological_block, log_transform_biomarkers
from src.models.calibration_layer import ProbabilityCalibrator

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    return ProbabilityCalibrator.calculate_ece(y_true, probs, n_bins=n_bins)


def _eq_odds_gap(df: pd.DataFrame, probs: np.ndarray, target: str = TARGET) -> dict:
    """Returns TPR gap and FPR gap between Male / Female subgroups."""
    y = df[target].values
    sex = df["sex_label"].values
    tprs, fprs, aurocs = {}, {}, {}
    for grp in ["Male", "Female"]:
        mask = sex == grp
        if mask.sum() < 10:
            continue
        yg, pg = y[mask], probs[mask]
        thresh = 0.5
        pred = (pg >= thresh).astype(int)
        tp = ((pred == 1) & (yg == 1)).sum()
        fp = ((pred == 1) & (yg == 0)).sum()
        fn = ((yg == 1) & (pred == 0)).sum()
        tn = ((yg == 0) & (pred == 0)).sum()
        tprs[grp] = tp / (tp + fn + 1e-9)
        fprs[grp] = fp / (fp + tn + 1e-9)
        if yg.sum() > 0 and (1 - yg).sum() > 0:
            aurocs[grp] = roc_auc_score(yg, pg)
        else:
            aurocs[grp] = float("nan")

    tpr_gap = abs(tprs.get("Male", 0) - tprs.get("Female", 0))
    fpr_gap = abs(fprs.get("Male", 0) - fprs.get("Female", 0))
    eq_odds = tpr_gap + fpr_gap
    worst_auroc = min(aurocs.values()) if aurocs else float("nan")
    return {
        "tpr_gap": round(tpr_gap, 5),
        "fpr_gap": round(fpr_gap, 5),
        "equalized_odds_gap": round(eq_odds, 5),
        "worst_subgroup_auroc": round(worst_auroc, 5),
        "subgroup_aurocs": {k: round(v, 5) for k, v in aurocs.items()},
    }


def _filter_to_available(feat_list: list, df: pd.DataFrame) -> list:
    """Drop any feature names not present as columns in df."""
    available = [f for f in feat_list if f in df.columns]
    missing = set(feat_list) - set(available)
    if missing:
        print(f"    ⚠  Skipping missing columns: {sorted(missing)}")
    return available


def _train_and_eval(
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    run_label: str,
) -> dict:
    """
    Train LightGBM → fit Isotonic calibrator → evaluate on test split.
    Returns a metric dict.
    """
    features = _filter_to_available(feature_cols, train_df)
    if len(features) == 0:
        return {"error": "No valid features available."}

    X_tr, y_tr = train_df[features], train_df[TARGET]
    X_cal, y_cal = calib_df[features], calib_df[TARGET]
    X_te, y_te = test_df[features], test_df[TARGET]

    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=45,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_time = time.perf_counter() - t0

    # Calibrate on held-out calibration partition
    uncalib_cal = model.predict_proba(X_cal)[:, 1]
    iso = ProbabilityCalibrator(method="isotonic")
    iso.fit(uncalib_cal, y_cal.values)

    # Evaluate on test
    uncalib_te = model.predict_proba(X_te)[:, 1]
    iso_te = iso.calibrate(uncalib_te)

    auroc_uncalib = roc_auc_score(y_te, uncalib_te)
    auroc_iso = roc_auc_score(y_te, iso_te)
    ece_uncalib = _ece(y_te.values, uncalib_te)
    ece_iso = _ece(y_te.values, iso_te)
    brier = brier_score_loss(y_te, iso_te)

    fairness = _eq_odds_gap(test_df, iso_te)

    # Feature importances (top 10)
    importances = sorted(
        zip(features, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )[:10]

    return {
        "run_label": run_label,
        "n_features": len(features),
        "train_time_s": round(train_time, 3),
        "uncalibrated": {
            "auroc": round(auroc_uncalib, 5),
            "ece": round(ece_uncalib, 5),
        },
        "isotonic_calibrated": {
            "auroc": round(auroc_iso, 5),
            "ece": round(ece_iso, 5),
            "brier_score": round(brier, 5),
        },
        "fairness": fairness,
        "top10_features": [{"feature": f, "importance": int(imp)} for f, imp in importances],
        "biological_block_used": any(f in BIOLOGICAL for f in features),
        "evidence_note": (
            "⚠ Biological block contains SIMULATED values. "
            "Do NOT cite these metrics in primary AUROC/ECE claims."
        ) if any(f in BIOLOGICAL for f in features) else "All features from MHAS real data.",
    }


# ─── Main ablation sweep ──────────────────────────────────────────────────────

def run_ablation(output_path: str = "results/ablation_report.json") -> dict:
    print("=" * 60)
    print("Modality Ablation Study — MHAS NIA PREPARE")
    print("=" * 60)

    # Load & preprocess real data
    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    train_df, calib_df, test_df = splits["train"], splits["calib"], splits["test"]

    # Add simulated biological block to all three splits (same seed → consistent IDs)
    train_df = add_simulated_biological_block(train_df, seed=42)
    calib_df = add_simulated_biological_block(calib_df, seed=43)
    test_df = add_simulated_biological_block(test_df, seed=44)

    # Log-transform plasma biomarkers
    train_df = log_transform_biomarkers(train_df)
    calib_df = log_transform_biomarkers(calib_df)
    test_df = log_transform_biomarkers(test_df)

    results = {}
    for label, feat_list in MODALITY_SETS.items():
        print(f"\n▶  {label}  ({len(feat_list)} features)")
        res = _train_and_eval(train_df, calib_df, test_df, feat_list, label)
        results[label] = res
        print(f"   AUROC (ISO): {res.get('isotonic_calibrated', {}).get('auroc', 'n/a'):.4f}"
              f"  |  ECE: {res.get('isotonic_calibrated', {}).get('ece', 'n/a'):.4f}"
              f"  |  EO-gap: {res.get('fairness', {}).get('equalized_odds_gap', 'n/a'):.4f}")

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Modality Set':<28} {'AUROC':>8} {'ECE':>8} {'EO-gap':>8} {'#Feats':>7}")
    print("-" * 60)
    for lbl, r in results.items():
        iso = r.get("isotonic_calibrated", {})
        fair = r.get("fairness", {})
        print(f"{lbl:<28} {iso.get('auroc', 0):>8.4f} {iso.get('ece', 0):>8.4f} "
              f"{fair.get('equalized_odds_gap', 0):>8.4f} {r.get('n_features', 0):>7}")
    print("=" * 60)

    # Persist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅  Ablation report saved → {output_path}")
    return results


if __name__ == "__main__":
    run_ablation()
