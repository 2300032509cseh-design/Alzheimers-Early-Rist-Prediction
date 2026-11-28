"""Integration test: end-to-end pipeline from data load to KPI acceptance."""
import pytest
from sklearn.metrics import roc_auc_score
from src.models.calibration_layer import ProbabilityCalibrator


def test_full_pipeline_auroc_kpi(splits, trained_model):
    """KPI-1: AUROC >= 0.85 on held-out test set."""
    y    = splits["test"]["dementia_risk"].values
    probs = trained_model.predict_proba(splits["test"], method="isotonic")
    auroc = roc_auc_score(y, probs)
    assert auroc >= 0.85, f"KPI-1 FAIL: AUROC {auroc:.4f} < 0.85"


def test_full_pipeline_ece_kpi(splits, trained_model):
    """KPI-2: ECE ≤ 0.05 on held-out test set."""
    y    = splits["test"]["dementia_risk"].values
    probs = trained_model.predict_proba(splits["test"], method="isotonic")
    ece  = ProbabilityCalibrator.calculate_ece(y, probs)
    assert ece <= 0.05, f"KPI-2 FAIL: ECE {ece:.4f} > 0.05"


def test_multimodal_beats_baseline_auroc(splits, trained_model):
    """KPI-1 delta: O3 AUROC >= O2 + 0.02."""
    from src.models.baseline_single_modality import SingleModalityBaseline
    from src.data.feature_registry import COGNITIVE
    baseline = SingleModalityBaseline()
    baseline.fit(splits["train"], [f for f in COGNITIVE if f in splits["train"].columns])
    o2_probs = baseline.predict_proba(splits["test"])
    o2_auroc = roc_auc_score(splits["test"]["dementia_risk"], o2_probs)

    o3_probs = trained_model.predict_proba(splits["test"], method="isotonic")
    o3_auroc = roc_auc_score(splits["test"]["dementia_risk"], o3_probs)

    assert o3_auroc >= o2_auroc + 0.02, \
        f"O3 AUROC {o3_auroc:.4f} not >= O2 {o2_auroc:.4f} + 0.02"


def test_inference_latency(splits, trained_model):
    """KPI-6: p95 inference latency ≤ 50 ms per 100 patients (30 trials)."""
    import time, numpy as np
    test_df = splits["test"].iloc[:100]
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        trained_model.predict_proba(test_df, method="isotonic")
        times.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(times, 95))
    assert p95 <= 50.0, f"KPI-6 FAIL: p95 latency {p95:.1f} ms > 50 ms"


def test_negative_test_campaign_all_pass(splits, trained_model):
    """All NT-1..NT-6 must return status=PASS."""
    from src.data.dataset_loader import MHASDatasetLoader
    from src.evaluation.negative_tests import MandatoryNegativeTestCampaign
    loader   = MHASDatasetLoader()
    campaign = MandatoryNegativeTestCampaign(trained_model, loader)
    results  = campaign.run_all_negative_tests(splits["test"])
    for k, v in results.items():
        assert v["status"] == "PASS", f"{k} failed: {v.get('safe_behavior')}"
