import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import confusion_matrix, roc_auc_score

class SubgroupFairnessAuditor:
    """
    Independent Acceptance & Fairness Audit System (AC-1, KPI-3).
    Evaluates Equalized Odds (TPR and FPR parity across race/sex/age subgroups)
    and calculates subgroup performance metrics.
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate_subgroup_fairness(
        self, 
        df: pd.DataFrame, 
        y_prob: np.ndarray, 
        subgroup_col: str, 
        target_col: str = "dementia_risk"
    ) -> Dict[str, Any]:
        
        y = df[target_col].to_numpy()
        probs = np.asarray(y_prob, dtype=float)
        if probs.shape != y.shape or not np.isin(y, [0, 1]).all() or not np.all(
            np.isfinite(probs) & (probs >= 0) & (probs <= 1)
        ):
            raise ValueError("Invalid labels or misaligned probabilities")
        labels = df.get(subgroup_col, pd.Series(None, index=df.index, dtype=object))
        groups = {}
        for label in labels.dropna().unique():
            mask = labels.eq(label).fillna(False).to_numpy(dtype=bool)
            outcomes, scores = y[mask], probs[mask]
            tn, fp, fn, tp = confusion_matrix(outcomes, scores >= self.threshold, labels=[0, 1]).ravel()
            groups[str(label)] = {
                "n_samples": len(scores), "positives": int(tp + fn), "negatives": int(tn + fp),
                "prevalence": float(outcomes.mean()), "small_group": len(scores) < 10,
                "tpr": float(tp / (tp + fn)) if tp + fn else None,
                "fpr": float(fp / (fp + tn)) if fp + tn else None,
                "precision": float(tp / (tp + fp)) if tp + fp else None,
                "auroc": float(roc_auc_score(outcomes, scores)) if len(np.unique(outcomes)) == 2 else None,
            }
        expected = {"sex_label": ["Male", "Female"], "age_subgroup": ["<60","60-69","70-79","80+"],
                    "edu_subgroup": ["Low Educ (<6 yrs)", "High Educ (>=6 yrs)"]}
        missing = sorted(set(expected.get(subgroup_col, [])) - groups.keys())
        def gap(metric):
            values = [g[metric] for g in groups.values()]
            if missing or len(values) < 2 or None in values:
                return None
            return max(values) - min(values)
        tpr_gap, fpr_gap = gap("tpr"), gap("fpr")
        both_defined = tpr_gap is not None and fpr_gap is not None
        return {"subgroup_col": subgroup_col, "threshold": self.threshold, "subgroups": groups,
                "missing_labels": int(labels.isna().sum()), "absent_groups": missing,
                "tpr_gap": tpr_gap, "fpr_gap": fpr_gap,
                "equalized_odds_gap": tpr_gap + fpr_gap if both_defined else None,
                "worst_subgroup_auroc": min(g["auroc"] for g in groups.values()) if both_defined else None}

if __name__ == "__main__":
    from src.data.dataset_loader import MHASDatasetLoader
    from src.models.multimodal_model import MultimodalCalibratedModel

    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()

    mm_model = MultimodalCalibratedModel()
    mm_model.fit(splits["train"], splits["calib"], splits["all_features"])

    test_probs = mm_model.predict_proba(splits["test"], method="isotonic")
    auditor = SubgroupFairnessAuditor()

    sex_audit = auditor.evaluate_subgroup_fairness(splits["test"], test_probs, "sex_label")
    print("Sex Subgroup Fairness Audit:")
    print(f"  Equalized Odds Gap: {sex_audit['equalized_odds_gap']!s} (TPR Gap: {sex_audit['tpr_gap']!s}, FPR Gap: {sex_audit['fpr_gap']!s})")
    for sg, vals in sex_audit["subgroups"].items():
        print(f"  [{sg}] AUROC: {vals['auroc']!s} | TPR: {vals['tpr']!s} | FPR: {vals['fpr']!s}")
