"""Isolated review checks. No cohort loader or clinician database is used."""
import json
import re
import sqlite3

import numpy as np
import pytest
from plotly.utils import PlotlyJSONEncoder

_SQLITE_CONNECT = sqlite3.connect


def _authenticated_client(ui, tmp_path, monkeypatch):
    database = tmp_path / "review-login.sqlite"

    def connect_temporary_database():
        connection = _SQLITE_CONNECT(database)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(ui.auth_db, "DB_PATH", str(database))
    monkeypatch.setattr(ui.auth_db, "_connect", connect_temporary_database)
    ui.auth_db.init_db()
    assert ui.auth_db.create_account("review_test", "review-test-password", "Review Test")["success"]
    client = ui.app.server.test_client()
    login_page = client.get("/login")
    token = re.search(rb'name="csrf_token" value="([^"]+)"', login_page.data).group(1).decode()
    response = client.post("/login", data={
        "csrf_token": token, "username": "review_test", "password": "review-test-password"
    })
    assert response.status_code == 302
    return client

def test_synthetic_dashboard(review_dashboard, tmp_path, monkeypatch):
    ui = review_dashboard
    client = _authenticated_client(ui, tmp_path, monkeypatch)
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


def test_review_demo_profile_contract(review_dashboard, load_module):
    ui = review_dashboard
    loader = ui.svc.loader
    splits = loader.get_multimodal_splits()
    assert len(splits["test"]) == 2
    assert len(splits["demo_patients"]) == 50
    assert len(splits["validation_examples"]) == 1
    assert splits["test"].iloc[0]["visualscan"] >= 0
    assert splits["test"].iloc[1]["visualscan"] == -1
    assert splits["validation_examples"].iloc[0]["visualscan"] == -1

    second = loader.get_multimodal_splits()
    import pandas as pd
    pd.testing.assert_frame_equal(splits["demo_patients"], second["demo_patients"])
    profiles = splits["demo_patients"]
    fields = ["recuerdo1", "recuerdo2", "orientacion", "serial7", "visualscan",
              "edad", "educacion", "n_sint_depr"]
    assert profiles[fields].drop_duplicates().shape[0] == 50
    bounds = {"recuerdo1": (0, 8), "recuerdo2": (0, 8), "orientacion": (0, 3),
              "serial7": (0, 5), "visualscan": (0, 60), "edad": (50, 90),
              "educacion": (0, 20), "n_sint_depr": (0, 9)}
    for field, (low, high) in bounds.items():
        assert profiles[field].between(low, high).all()

    options = ui.pat_opts
    assert len(options) == 50
    assert len({option["label"] for option in options}) == 50
    for index, (_, profile) in enumerate(profiles.iterrows()):
        sliders = ui.sliders_for_patient(index)
        values = {child.children[0].children[0].children: child.children[1].value
                  for child in sliders}
        for field, label, *_ in ui.SLIDER_FEATURES:
            assert values[label] == profile[field]
        reset = ui.reset_overrides(1, index)
        assert list(reset) == [profile[field] for field, *_ in ui.SLIDER_FEATURES]

    manual = ui.select_calculator_mode("manual")
    assert all(getattr(node, "value", None) is None for node in manual._traverse()
               if isinstance(node, ui.dcc.Input))


def test_manual_patient_submission(review_dashboard, monkeypatch, tmp_path):
    ui = review_dashboard
    client = _authenticated_client(ui, tmp_path, monkeypatch)
    deps = client.get("/_dash-dependencies").get_json()
    callback = next(dep for dep in deps if dep["output"] == "manual-result.children")
    assert callback["inputs"] == [{"id": "manual-submit", "property": "n_clicks"}]
    assert callback["prevent_initial_call"]
    keys = ["recuerdo1", "recuerdo2", "orientacion", "serial7", "visualscan",
            "edad", "educacion", "n_sint_depr"]
    assert callback["state"] == [{"id": f"manual-{key}", "property": "value"} for key in keys]

    calls = []
    predict = ui.svc.predict

    def record(row):
        result = predict(row)
        calls.append((row.copy(), result))
        return result

    monkeypatch.setattr(ui.svc, "predict", record)
    assert "Manual Patient Entry" in str(ui.render_patient_calculator())
    assert "patient-selector" in str(ui.select_calculator_mode("examples"))
    form = ui.select_calculator_mode("manual")
    inputs = [node for node in form._traverse() if isinstance(node, ui.dcc.Input)]
    assert [node.id for node in inputs] == [f"manual-{key}" for key in keys]
    assert all(getattr(node, "value", None) is None and node.type == "text" for node in inputs)
    assert ui.analyse_manual_patient(0, *(["0"] * 8)) is None
    assert not calls

    def submit(clicks, values):
        response = client.post("/_dash-update-component", json={
            "output": callback["output"], "outputs": {"id": "manual-result", "property": "children"},
            "inputs": [dict(callback["inputs"][0], value=clicks)],
            "state": [dict(dep, value=value) for dep, value in zip(callback["state"], values, strict=True)],
            "changedPropIds": ["manual-submit.n_clicks"],
        })
        assert response.status_code == 200
        return response.get_json()["response"]["manual-result"]["children"]

    values = ["0", "4.50", "2", "3", "", "70", "0", None]
    rendered = submit(1, values)
    assert len(calls) == 1
    row, expected = calls[0]
    assert row == {"recuerdo1": 0, "recuerdo2": 4.5, "orientacion": 2,
                   "serial7": 3, "edad": 70, "educacion": 0}
    assert set(expected["unknown_features"]) == {"visualscan", "n_sint_depr"}
    patient = ui.pd.DataFrame([{key: row.get(key, ui.svc.training_medians[key]) for key in keys}])
    raw_probability = ui.svc.model.predict_uncalibrated(patient)
    calibrated = ui.svc.model.isotonic_calibrator.calibrate(raw_probability)[0]
    assert expected["risk_raw"] == pytest.approx(raw_probability[0])
    assert expected["risk_calibrated"] == pytest.approx(calibrated)
    children = rendered["props"]["children"]
    table = next(node for node in children if node["type"] == "Table")
    rows = table["props"]["children"]["props"]["children"]
    assert [tr["props"]["children"][1]["props"]["children"] for tr in rows] == [
        "0", "4.50", "2", "3", "Not provided", "70", "0", "Not provided"]
    text = json.dumps(rendered)
    assert f"{100 * expected['risk_calibrated']:.1f}%" in text and expected["risk_band"] in text
    assert "Synthetic research demonstration" in text and "no diagnostic use" in text
    trace = next(node for node in children if node["type"] == "Graph")["props"]["figure"]["data"][0]
    assert trace["type"] == "waterfall"
    assert trace["x"][0] == pytest.approx(expected["technical"]["base_value"])
    assert trace["x"][1:-1] == pytest.approx([item["shap"] for item in expected["shap"]])
    assert sum(trace["x"][:-1]) == pytest.approx(trace["x"][-1])
    raw = expected["risk_raw"]
    assert trace["x"][-1] == pytest.approx(np.log(raw / (1 - raw)))
    for direction, sign in [("increase", 1), ("decrease", -1)]:
        item = max(expected["shap"], key=lambda i: sign * i["shap"])
        assert sign * item["shap"] > 0
        source = " (imputed)" if item["is_unknown"] else ""
        sentence = f"Largest {direction}: {item['label']}{source} ({item['shap']:+.4f} log-odds)."
        assert sentence in [node["props"]["children"] for node in children if node["type"] == "P"]

    for key, invalid in [("edad", "91"), ("educacion", "1.5"), ("recuerdo1", "bad"),
                         ("recuerdo1", "NaN"), ("orientacion", "-1")]:
        changed = values.copy()
        changed[keys.index(key)] = invalid
        replacement = json.dumps(submit(2, changed))
        assert "Largest increase" not in replacement and "Largest decrease" not in replacement
        assert "Prediction withheld" in replacement
        assert "Graph" not in replacement and "Calibrated synthetic estimate" not in replacement
    assert len(calls) == 1
    insufficient = json.dumps(submit(3, ["0", "4", "2", "", "", "", "", ""]))
    assert "Received 3" in insufficient and "Prediction withheld" in insufficient
    assert "Graph" not in insufficient and "Calibrated synthetic estimate" not in insufficient
    assert "Largest increase" not in insufficient and "Largest decrease" not in insufficient
    assert len(calls) == 2
    assert "Graph" in json.dumps(submit(4, values))
    fresh_form = ui.select_calculator_mode("manual")
    assert all(getattr(node, "value", None) is None for node in fresh_form._traverse()
               if isinstance(node, ui.dcc.Input))
    assert len(calls) == 3


def test_temporary_clinician_workflow(monkeypatch, tmp_path, load_module):
    database = tmp_path / "review.sqlite"
    db = load_module("review_auth", "src/auth/db.py", db_path=database)
    db.init_db()
    created = db.create_account("dr_sharma", "test-password", "Dr. Test User")
    assert created["success"]
    assert db.validate_login("dr_sharma", "wrong") is None
    clinician = db.validate_login("dr_sharma", "test-password")
    doctor_id = clinician["id"]
    record_id = db.save_assessment(doctor_id, "Synthetic workflow example", 65, "Synthetic",
                                   25.0, "Moderate", "Example", "Synthetic record", {}, {})
    db.update_notes(record_id, doctor_id, "Synthetic review note")
    history = db.get_doctor_assessments(doctor_id)
    assert history[0]["id"] == record_id and history[0]["notes"] == "Synthetic review note"
    assert {"LOGIN", "SAVE_ASSESSMENT"} <= {r["action"] for r in db.get_audit_log(doctor_id)}
