import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import time
import json
import numpy as np
import pandas as pd
from typing import Dict, Any

from src.data.dataset_loader import MHASDatasetLoader
from src.models.baseline_single_modality import SingleModalityBaseline
from src.models.multimodal_model import MultimodalCalibratedModel
from pathlib import Path
from config.config import CFG
from src.models.calibration_layer import calibration_bins
from src.evaluation.fairness_audit import SubgroupFairnessAuditor
from src.evaluation.negative_tests import MandatoryNegativeTestCampaign
from src.evaluation.calibration_selection import compare_calibration_on_training_folds

REPORT_PATH = Path(__file__).resolve().parents[2] / "results" / "evaluation_report.json"
CALIBRATION_SELECTION_PATH = (
    Path(__file__).resolve().parents[2] / "results" / "calibration_selection.json"
)


def measure_latency(predict, batch, repeats=50):
    """Warm the inference path, then time each complete predict call in milliseconds."""
    predict(batch)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        predict(batch)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"p95_ms": float(np.percentile(samples, 95)), "batch_size": len(batch), "repeats": repeats}


def evaluate_complete_system() -> Dict[str, Any]:
    print("=" * 60)
    print("      EVALUATING COMPLETE ENGINEERING SYSTEM (CP1 + CP2)")
    print("=" * 60)
    
    # 1. Load Data
    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    train_df, calib_df, test_df = splits["train"], splits["calib"], splits["test"]
    cog_feats = splits["feature_domains"]["cognitive"]
    all_feats = splits["all_features"]

    calibration_selection = compare_calibration_on_training_folds(
        train_df, all_feats, target_col=splits["target"]
    )
    CALIBRATION_SELECTION_PATH.parent.mkdir(exist_ok=True)
    with CALIBRATION_SELECTION_PATH.open("w", encoding="utf-8") as f:
        json.dump(calibration_selection, f, indent=2, allow_nan=False)

    # 2. Train O2 Reference Baseline
    print("\n[1/5] Training O2 Single-Modality Baseline...")
    t0 = time.time()
    baseline = SingleModalityBaseline()
    baseline.fit(train_df, cog_feats)
    t_base_train = time.time() - t0

    base_eval = baseline.evaluate(test_df)

    # 3. Train O3 Multimodal Calibrated Model
    print("\n[2/5] Training O3 Multimodal Model & Fitting Platt/Isotonic Calibrators...")
    t0 = time.time()
    mm_model = MultimodalCalibratedModel.from_config()
    mm_model.fit(train_df, calib_df, all_feats)
    t_mm_train = time.time() - t0

    latency = {}
    for name, predict in [("baseline", baseline.predict_proba), ("isotonic", mm_model.predict_proba)]:
        latency[name] = {label: measure_latency(predict, test_df.iloc[:size])
                         for label, size in [("single_patient", 1), ("batch", 100)]}
    base_lat_p95 = latency["baseline"]["batch"]["p95_ms"]
    cand_lat_p95 = latency["isotonic"]["batch"]["p95_ms"]

    cand_eval = mm_model.evaluate(test_df)
    iso_metrics = cand_eval["isotonic"]

    # 4. Fairness Audits (Sex, Age, Education)
    print("\n[3/5] Auditing Subgroup Fairness (AC-1, KPI-3)...")
    auditor = SubgroupFairnessAuditor()
    base_probs = baseline.predict_proba(test_df)
    cand_probs = mm_model.predict_proba(test_df, method="isotonic")

    fairness = {dim: {name: auditor.evaluate_subgroup_fairness(test_df, probs, dim)
                      for name, probs in [("baseline", base_probs), ("isotonic", cand_probs)]}
                for dim in ["sex_label", "age_subgroup", "edu_subgroup"]}
    base_fairness = fairness["sex_label"]["baseline"]
    cand_fairness = fairness["sex_label"]["isotonic"]
    gaps = [models["isotonic"] for models in fairness.values()]
    complete = all(g["equalized_odds_gap"] is not None and not g["missing_labels"]
                   and not any(group["small_group"] for group in g["subgroups"].values()) for g in gaps)
    max_gap = max(max(g["tpr_gap"], g["fpr_gap"]) for g in gaps) if complete else None
    worst = cand_fairness["worst_subgroup_auroc"]
    ref = base_fairness["worst_subgroup_auroc"]
    reliability = {name: calibration_bins(test_df["dementia_risk"], probs) for name, probs in [
        ("uncalibrated", mm_model.predict_uncalibrated(test_df)),
        ("platt", mm_model.predict_proba(test_df, method="platt")), ("isotonic", cand_probs)]}

    # 6. Negative Test Campaign
    print("\n[5/5] Executing Mandatory Negative Test Campaign (NT-1 to NT-6)...")
    neg_campaign = MandatoryNegativeTestCampaign(mm_model, loader)
    neg_results = neg_campaign.run_all_negative_tests(test_df)

    # 7. KPI Summary Table
    kpis = {
        "KPI-1 (AUROC)": {
            "baseline": base_eval["auroc"],
            "target": max(0.85, base_eval["auroc"] + 0.02),
            "achieved": iso_metrics["auroc"],
            "status": "PASS" if iso_metrics["auroc"] >= max(0.85, base_eval["auroc"] + 0.02) else "HOLD"
        },
        "KPI-2 (ECE)": {
            "baseline": base_eval["ece"],
            "target": 0.05,
            "achieved": iso_metrics["ece"],
            "status": "PASS" if iso_metrics["ece"] <= 0.05 else "HOLD"
        },
        "KPI-3 (Largest TPR or FPR gap across sex, age and education)": {
            "baseline": None, "target": CFG["kpi"]["fairness_gap_max"], "achieved": max_gap,
            "status": "UNAVAILABLE" if max_gap is None else
                      "PASS" if max_gap <= CFG["kpi"]["fairness_gap_max"] else "HOLD",
        },
        "KPI-4 (SHAP fidelity)": {"baseline": None, "target": 0.90, "achieved": None, "status": "UNAVAILABLE"},
        "KPI-5 (Worst sex subgroup AUROC)": {
            "baseline": ref, "target": 0.95 * ref if ref is not None else None, "achieved": worst,
            "status": "UNAVAILABLE" if ref is None or worst is None else "PASS" if worst >= 0.95 * ref else "HOLD",
        },
        "KPI-6 (Inference Latency p95 ms/100)": {
            "baseline": base_lat_p95,
            "target": f"<= 0.80 * O2 ({0.80 * base_lat_p95:.2f}ms)",
            "achieved": cand_lat_p95,
            "status": "PASS" if cand_lat_p95 <= 0.80 * base_lat_p95 else "HOLD"
        }
    }

    report = {
        "schema_version": 2, "test_rows": len(test_df), "fairness": fairness,
        "latency": latency, "reliability_bins": reliability,
        "calibration_selection": calibration_selection,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kpis": kpis,
        "single_modality_baseline": base_eval,
        "multimodal_calibrated": cand_eval,
        "sex_subgroup_fairness": cand_fairness,
        "negative_tests": neg_results
    }

    # Save evaluation report to JSON
    REPORT_PATH.parent.mkdir(exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    print("\n" + "=" * 60)
    print("                SUMMARY OF SYSTEM EVALUATION")
    print("=" * 60)
    for k, v in kpis.items():
        print(f"  {k:<35} | Base: {str(v['baseline']):<8} | Achieved: {str(v['achieved']):<15} | Status: [{v['status']}]")
    
    return report

if __name__ == "__main__":
    evaluate_complete_system()
