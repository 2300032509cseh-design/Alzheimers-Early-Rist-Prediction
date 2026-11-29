"""Isolated review checks. No cohort loader or clinician database is used."""
import json
import sqlite3

import numpy as np
import pytest
from plotly.utils import PlotlyJSONEncoder

def test_synthetic_dashboard(review_dashboard):
    ui = review_dashboard
    client = ui.app.server.test_client()
    for route in ["/", "/_dash-layout", "/_dash-dependencies"]:
        assert client.get(route).status_code == 200
    assert b"Synthetic inputs and model" in client.get("/_dash-layout").data
    for tab in ["patient-calculator", "calibration-tab", "fairness-tab",
                "negative-tests-tab", "population-tab"]:
        response = client.post("/_dash-update-component", json={
            "output": "tab-content.children", "outputs": {"id": "tab-content", "property": "children"},
            "inputs": [{"id": "main-tabs", "property": "value", "value": tab}],
            "state": [], "changedPropIds": ["main-tabs.value"],
        })
        assert response.status_code == 200
    report = ui.evaluation_report()
    assert report["schema_version"] == 2
    chart = json.dumps(ui.render_calibration_inspector(), cls=PlotlyJSONEncoder)
    assert ui.metric_text(report["multimodal_calibrated"]["isotonic"]["brier_score"]) in chart
    row = ui.test_df.iloc[0]
    expected = ui.svc.predict(row.to_dict())
    cards, graph, narrative = ui.update_patient_view(0, *([None] * 6), "xai-waterfall")
    assert f"{expected['risk_calibrated'] * 100:.1f}%" in json.dumps(cards, cls=PlotlyJSONEncoder)
    trace = graph.figure.data[0]
    assert trace.type == "waterfall" and len(trace.x) == len(expected["shap"]) + 2
    raw = expected["risk_raw"]
    assert trace.x[-1] == pytest.approx(np.log(raw / (1 - raw)))
    assert narrative == expected["summary"]
    invalid, panel, narrative = ui.update_patient_view(1, *([None] * 6), "xai-waterfall")
    assert "Prediction withheld" in invalid.children and panel is None and narrative is None


def test_temporary_clinician_workflow(monkeypatch, tmp_path, load_module):
    # Redirect even the schema initialization that runs at module import.
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda path: connect(tmp_path / "review.sqlite"))
    db = load_module("review_auth", "src/auth/db.py")
    assert db.validate_login("dr_sharma", "wrong") is None
    clinician = db.validate_login("dr_sharma", "password123")
    doctor_id = clinician["id"]
    record_id = db.save_assessment(doctor_id, "Synthetic workflow example", 65, "Synthetic",
                                   25.0, "Moderate", "Example", "Synthetic record", {}, {})
    db.update_notes(record_id, doctor_id, "Synthetic review note")
    history = db.get_doctor_assessments(doctor_id)
    assert history[0]["id"] == record_id and history[0]["notes"] == "Synthetic review note"
    assert {"LOGIN", "SAVE_ASSESSMENT"} <= {r["action"] for r in db.get_audit_log(doctor_id)}
