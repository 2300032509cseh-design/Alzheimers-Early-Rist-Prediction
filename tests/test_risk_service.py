"""Unit + integration tests: RiskService — predict, batch, abstention, NT-6."""
import pytest
import pandas as pd
import numpy as np


def test_single_prediction_returns_keys(risk_service):
    row = {
        "recuerdo1": 4.0, "recuerdo2": 3.0, "visualscan": 25.0,
        "orientacion": 2.0, "serial7": 3.0, "edad": 72.0,
        "educacion": 6.0, "sexo": 1, "urbano": 1,
    }
    result = risk_service.predict(row)
    assert "risk_calibrated" in result
    assert "risk_band"       in result
    assert "sentences"       in result
    assert "latency_ms"      in result


def test_risk_calibrated_in_unit_interval(risk_service):
    row = {"recuerdo1":4,"recuerdo2":3,"visualscan":25,"orientacion":2,"serial7":3,"edad":72}
    r = risk_service.predict(row)
    if not r.get("abstain") and not r.get("error"):
        assert 0.0 <= r["risk_calibrated"] <= 1.0


def test_abstention_on_no_cognitive_features(risk_service):
    """No cognitive features → abstention."""
    row = {"edad": 75.0, "educacion": 6.0, "sexo": 1}
    result = risk_service.predict(row)
    assert result.get("abstain") is True
    assert "cognitive" in result["reason"].lower()


def test_nt6_invalid_ptau_zero(risk_service):
    """ptau181 = 0 → error, never a silent prediction."""
    row = {
        "recuerdo1":4,"recuerdo2":3,"visualscan":25,"orientacion":2,"serial7":3,
        "edad":72, "ptau181_pg_ml": 0.0
    }
    result = risk_service.predict(row)
    assert result.get("error") is True


def test_nt6_invalid_ptau_huge(risk_service):
    """ptau181 = 5000 → error."""
    row = {
        "recuerdo1":4,"recuerdo2":3,"visualscan":25,"orientacion":2,"serial7":3,
        "edad":72, "ptau181_pg_ml": 5000.0
    }
    result = risk_service.predict(row)
    assert result.get("error") is True


def test_batch_equals_single(risk_service):
    """Batch prediction must equal single prediction for same row (same RiskService)."""
    row = {
        "recuerdo1":4,"recuerdo2":3,"visualscan":25,"orientacion":2,"serial7":3,
        "edad":72,"educacion":6,"sexo":1,"urbano":1,
        "hipertension":0,"diabetes":0,"embolia":0,"n_sint_depr":1,"n_abvd":0,
    }
    single = risk_service.predict(row)
    if single.get("abstain") or single.get("error"):
        pytest.skip("abstain/error path — skip batch equality check")

    df = pd.DataFrame([row])
    batch = risk_service.predict_batch(df)
    single_p = round(single["risk_calibrated"], 3)
    batch_p  = round(float(batch["risk_calibrated"].iloc[0]), 3)
    assert abs(single_p - batch_p) < 0.005, \
        f"Single={single_p} vs Batch={batch_p} differ by > 0.005"


def test_validate_batch_flags_bad_biomarker(risk_service):
    df = pd.DataFrame([{
        "recuerdo1":4,"recuerdo2":3,"edad":72,"ptau181_pg_ml": -99.0
    }])
    _, problems = risk_service.validate_batch(df)
    assert len(problems) > 0
    assert any("ptau181" in p["message"] for p in problems)


def test_narrative_sentences_non_empty(risk_service):
    row = {
        "recuerdo1":2,"recuerdo2":1,"visualscan":10,"orientacion":1,"serial7":1,
        "edad":82,"educacion":3,"sexo":0,"hipertension":1,"diabetes":1,"embolia":1,
    }
    result = risk_service.predict(row)
    if not result.get("abstain") and not result.get("error"):
        assert len(result["sentences"]) > 0


def test_unknown_features_disclosed(risk_service):
    """Features not in row should appear in unknown_features list."""
    row = {"recuerdo1":4,"recuerdo2":3,"visualscan":25,"orientacion":2,"serial7":3,"edad":72}
    result = risk_service.predict(row)
    if not result.get("abstain") and not result.get("error"):
        # sexo was not provided — should appear as unknown
        assert "sexo" in result.get("unknown_features", [])

@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf"), None, "bad", object()])
def test_invalid_cognitive_values_abstain(risk_service, bad_value):
    row = {"recuerdo1": bad_value, "recuerdo2": 3, "visualscan": 25,
           "orientacion": 2, "serial7": 3}
    result = risk_service.predict(row)
    assert result["abstain"] is True
    assert "risk_calibrated" not in result
    assert "recuerdo1" in result["reason"]


def test_missing_cognitive_fields_abstain(risk_service):
    result = risk_service.predict({"recuerdo1": 4, "recuerdo2": 3, "edad": 72})
    assert result["abstain"] is True
    assert "At least 4 valid cognitive scores" in result["reason"]


def test_three_valid_cognitive_fields_abstain(risk_service):
    result = risk_service.predict({"recuerdo1": 4, "recuerdo2": 3, "visualscan": 25})
    assert result["abstain"] is True
    assert "Received 3" in result["reason"]


def test_four_valid_cognitive_fields_predict(risk_service):
    row = {"recuerdo1": 4, "recuerdo2": 3, "visualscan": 25, "orientacion": 2}
    result = risk_service.predict(row)
    assert "abstain" not in result
    assert "risk_calibrated" in result


def test_out_of_range_cognitive_value_abstains(risk_service):
    result = risk_service.predict({"recuerdo1": 9, "recuerdo2": 3, "visualscan": 25,
                                   "orientacion": 2, "serial7": 3})
    assert result["abstain"] is True
    assert "between 0 and 8" in result["reason"]


def test_dashboard_displays_abstention_without_risk(review_dashboard):
    message, shap_panel, narrative = review_dashboard.update_patient_view(
        1, None, None, None, None, None, None, "xai-waterfall"
    )
    assert message.children == "Prediction withheld. visualscan must be between 0 and 60."
    assert "%" not in message.children
    assert shap_panel is None and narrative is None
