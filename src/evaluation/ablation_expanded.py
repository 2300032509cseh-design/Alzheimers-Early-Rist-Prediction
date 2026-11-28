"""
Expanded Modality Ablation — Tier-1 Real Feature Groups
=========================================================
Sweeps from cognitive-composite-only → full expanded feature set.
Saves results/ablation_expanded_report.json.

No simulated data in this sweep — all features are real MHAS columns.
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss

from src.data.dataset_loader import MHASDatasetLoader
from src.data.feature_expansion import (
    expand_features, get_expanded_feature_list,
    CESD_ITEMS, MOTOR_COLS, HEALTH_SERVICE_COLS,
    SES_COLS, EXTENDED_BEHAV_COLS, TRAJECTORY_COLS, INTERACTION_COLS
)
from src.data.feature_registry import COGNITIVE, DEMOGRAPHIC, CLINICAL, BEHAVIORAL
from src.models.calibration_layer import ProbabilityCalibrator

TARGET = "dementia_risk"


def _ece(y, p, n_bins=10):
    return ProbabilityCalibrator.calculate_ece(y, p, n_bins=n_bins)


def _eq_odds(df, probs):
    y   = df[TARGET].values
    sex = df["sex_label"].values if "sex_label" in df.columns else np.zeros(len(df))
    tpr_gap = fpr_gap = 0.0
    tprs, fprs = {}, {}
    for grp in np.unique(sex):
        m  = sex == grp
        yg = y[m]; pg = probs[m]
        pred = (pg >= 0.5).astype(int)
        tp = ((pred==1)&(yg==1)).sum(); fp = ((pred==1)&(yg==0)).sum()
        fn = ((yg==1)&(pred==0)).sum(); tn = ((yg==0)&(pred==0)).sum()
        tprs[grp] = tp/(tp+fn+1e-9)
        fprs[grp] = fp/(fp+tn+1e-9)
    if len(tprs) == 2:
        vals = list(tprs.values()); tpr_gap = abs(vals[0]-vals[1])
        vals = list(fprs.values()); fpr_gap = abs(vals[0]-vals[1])
    return round(tpr_gap+fpr_gap, 5)


def train_eval(tr, ca, te, feats, label):
    feats = [f for f in feats if f in tr.columns]
    if len(feats) == 0:
        return {"error": "no features"}

    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03,
                                max_depth=6, num_leaves=45,
                                subsample=0.8, colsample_bytree=0.8,
                                min_child_samples=20, random_state=42, verbose=-1)
    t0 = time.perf_counter()
    model.fit(tr[feats], tr[TARGET])
    train_s = round(time.perf_counter()-t0, 2)

    cal_raw = model.predict_proba(ca[feats])[:,1]
    iso = ProbabilityCalibrator("isotonic"); iso.fit(cal_raw, ca[TARGET].values)

    te_raw = model.predict_proba(te[feats])[:,1]
    te_iso = iso.calibrate(te_raw)
    y_te   = te[TARGET].values

    auroc = round(roc_auc_score(y_te, te_iso), 5)
    ece   = round(_ece(y_te, te_iso), 5)
    brier = round(brier_score_loss(y_te, te_iso), 5)
    eo    = _eq_odds(te, te_iso)

    imps = sorted(zip(feats, model.feature_importances_), key=lambda x: x[1], reverse=True)[:12]

    return {
        "label": label, "n_features": len(feats), "train_time_s": train_s,
        "auroc": auroc, "ece": ece, "brier": brier, "eo_gap": eo,
        "top12": [{"f": f, "imp": int(i)} for f,i in imps],
    }


def run_expanded_ablation(out="results/ablation_expanded_report.json"):
    print("=" * 65)
    print("Expanded Modality Ablation — Tier-1 Real MHAS Features")
    print("=" * 65)

    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    tr, ca, te = splits["train"], splits["calib"], splits["test"]

    # Apply expansion to all three splits
    tr = expand_features(tr)
    ca = expand_features(ca)
    te = expand_features(te)

    base_cog  = [f for f in COGNITIVE  if f in tr.columns]
    base_demo = [f for f in DEMOGRAPHIC if f in tr.columns]
    base_clin = [f for f in CLINICAL   if f in tr.columns]
    base_beh  = [f for f in BEHAVIORAL if f in tr.columns]

    cesd  = [f for f in CESD_ITEMS          if f in tr.columns]
    motor = [f for f in MOTOR_COLS           if f in tr.columns]
    hserv = [f for f in HEALTH_SERVICE_COLS  if f in tr.columns]
    ses   = [f for f in SES_COLS             if f in tr.columns]
    ebeh  = [f for f in EXTENDED_BEHAV_COLS  if f in tr.columns]
    traj  = [f for f in TRAJECTORY_COLS      if f in tr.columns]
    inter = [f for f in INTERACTION_COLS     if f in tr.columns]

    # Modality sets — cumulative build-up
    sets = {
        "1_cognitive_composite":        base_cog,
        "2_cog+demo":                   base_cog + base_demo,
        "3_cog+demo+clinical":          base_cog + base_demo + base_clin,
        "4_cog+demo+clin+behav":        base_cog + base_demo + base_clin + base_beh,
        "5_+cesd_items":                base_cog + base_demo + base_clin + base_beh + cesd,
        "6_+motor_detail":              base_cog + base_demo + base_clin + base_beh + cesd + motor,
        "7_+health_services":           base_cog + base_demo + base_clin + base_beh + cesd + motor + hserv,
        "8_+ses":                       base_cog + base_demo + base_clin + base_beh + cesd + motor + hserv + ses,
        "9_+extended_behav":            base_cog + base_demo + base_clin + base_beh + cesd + motor + hserv + ses + ebeh,
        "10_+trajectory_interactions":  base_cog + base_demo + base_clin + base_beh + cesd + motor + hserv + ses + ebeh + traj + inter,
    }

    results = {}
    hdr = f"{'Set':<35} {'AUROC':>7} {'ECE':>7} {'EO-gap':>7} {'#F':>5}"
    print(hdr); print("-"*65)
    for lbl, feats in sets.items():
        r = train_eval(tr, ca, te, list(dict.fromkeys(feats)), lbl)
        results[lbl] = r
        print(f"{lbl:<35} {r.get('auroc',0):>7.4f} {r.get('ece',0):>7.4f} "
              f"{r.get('eo_gap',0):>7.4f} {r.get('n_features',0):>5}")
    print("=" * 65)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out}")
    return results


if __name__ == "__main__":
    run_expanded_ablation()
