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


def test_rates_and_undefined_groups(auditor):
    import pandas as pd
    frame = pd.DataFrame({"group": ["A", "A", "B", "B", None], "dementia_risk": [1, 0, 1, 0, 0]})
    p = np.array([0.5, 0, 0, 1, 0])
    audit = auditor.evaluate_subgroup_fairness(frame, p, "group")
    assert audit["tpr_gap"] == audit["fpr_gap"] == 1
    assert audit["equalized_odds_gap"] == 2 and audit["missing_labels"] == 1
    assert audit["subgroups"]["A"]["small_group"]
    single = auditor.evaluate_subgroup_fairness(frame.iloc[:1], p[:1], "group")
    assert single["subgroups"]["A"]["fpr"] is None and single["equalized_odds_gap"] is None
    missing = auditor.evaluate_subgroup_fairness(frame, p, "sex_label")
    assert missing["absent_groups"] == ["Female", "Male"] and missing["missing_labels"] == 5


def test_audit_age_boundaries_and_missing_labels():
    from src.data.dataset_loader import MHASDatasetLoader
    loader = MHASDatasetLoader()
    sample = loader.load_raw_data().iloc[:5].copy()
    sample["edad"] = [59, 60, 70, 80, np.nan]
    sample.loc[sample.index[-1], ["sexo", "educacion"]] = np.nan
    processed = loader.preprocess_data(sample)
    assert list(processed["age_subgroup"].iloc[:4]) == ["<60", "60-69", "70-79", "80+"]
    assert processed.iloc[-1][["age_subgroup", "sex_label", "edu_subgroup"]].isna().all()


def test_ablation_auditors_match(auditor):
    from src.evaluation.ablation_expanded import _eq_odds
    from src.evaluation.ablation_study import _eq_odds_gap
    frame = pd.DataFrame({"sex_label": ["Male", "Male", "Female", "Female"], "dementia_risk": [1,0,1,0]})
    p = np.array([1, 0, 0, 1])
    assert _eq_odds(frame, p) == _eq_odds_gap(frame, p)["equalized_odds_gap"] == 2
    assert _eq_odds(frame.iloc[:2], p[:2]) is None
