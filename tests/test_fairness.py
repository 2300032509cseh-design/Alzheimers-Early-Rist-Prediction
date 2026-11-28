"""Unit tests: fairness metric computation."""
import pytest
import numpy as np
import pandas as pd
from src.evaluation.fairness_audit import SubgroupFairnessAuditor


@pytest.fixture
def auditor():
    return SubgroupFairnessAuditor()


def test_tpr_fpr_symmetric(auditor, splits, trained_model):
    test_df = splits["test"]
    probs   = trained_model.predict_proba(test_df, method="isotonic")
    result  = auditor.evaluate_subgroup_fairness(test_df, probs, "sex_label")
    assert "Male" in result["subgroups"] or "Female" in result["subgroups"]
    assert "tpr_gap" in result
    assert "equalized_odds_gap" in result
    assert 0 <= result["tpr_gap"] <= 1
    assert 0 <= result["equalized_odds_gap"] <= 2


def test_fairness_gap_within_tolerance(auditor, splits, trained_model):
    """EO gap for sex must be ≤ 10% (loose bound — tighter bound in KPIs)."""
    test_df = splits["test"]
    probs   = trained_model.predict_proba(test_df, method="isotonic")
    result  = auditor.evaluate_subgroup_fairness(test_df, probs, "sex_label")
    gap = result["equalized_odds_gap"]
    assert gap <= 0.10, f"EO gap {gap:.4f} exceeds 10% loose tolerance"


def test_worst_subgroup_auroc(auditor, splits, trained_model):
    """Worst subgroup AUROC >= 95% of single-modality baseline AUROC."""
    from src.models.baseline_single_modality import SingleModalityBaseline
    from src.data.feature_registry import COGNITIVE
    baseline = SingleModalityBaseline()
    baseline.fit(splits["train"], [f for f in COGNITIVE if f in splits["train"].columns])
    base_probs = baseline.predict_proba(splits["test"])

    from sklearn.metrics import roc_auc_score
    o2_auroc = roc_auc_score(splits["test"]["dementia_risk"], base_probs)

    test_df = splits["test"]
    probs   = trained_model.predict_proba(test_df, method="isotonic")
    result  = auditor.evaluate_subgroup_fairness(test_df, probs, "sex_label")
    worst   = result.get("worst_subgroup_auroc", 0)
    assert worst >= 0.95 * o2_auroc, \
        f"Worst subgroup AUROC {worst:.4f} < 95% × O2 {o2_auroc:.4f}"
