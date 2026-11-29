"""Focused Flask session and Dash access-control checks in review mode."""
import re
import sqlite3
from datetime import timedelta

import pytest

import src.auth.db as auth_db

_SQLITE_CONNECT = sqlite3.connect


def test_session_configuration_fails_closed(review_dashboard, monkeypatch, load_module):
    resolve_session_settings = review_dashboard.resolve_session_settings

    monkeypatch.delenv("FLASK_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        load_module("dashboard_missing_session_secret", "src/dashboard/app.py")
    monkeypatch.setenv("FLASK_SECRET_KEY", "too-short")
    with pytest.raises(RuntimeError, match="32 bytes"):
        load_module("dashboard_weak_session_secret", "src/dashboard/app.py")

    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        resolve_session_settings({})
    with pytest.raises(RuntimeError, match="32 bytes"):
        resolve_session_settings({"FLASK_SECRET_KEY": "weak"})
    assert resolve_session_settings({"FLASK_SECRET_KEY": "s" * 32}) == ("s" * 32, True)
    assert resolve_session_settings({
        "FLASK_SECRET_KEY": "s" * 32, "FLASK_LOCAL_HTTP": "true"
    }) == ("s" * 32, False)


@pytest.fixture
def login_app(review_dashboard, monkeypatch, tmp_path):
    """Use the actual review Dash app and an isolated clinician SQLite file."""
    database = tmp_path / "login-clinicians.sqlite"

    def connect_temporary_database():
        connection = _SQLITE_CONNECT(database)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(auth_db, "DB_PATH", str(database))
    monkeypatch.setattr(auth_db, "_connect", connect_temporary_database)
    auth_db.init_db()
    created = auth_db.create_account(
        "review_clinician", "test-only-password-548", "Review Clinician"
    )
    assert created["success"]
    return review_dashboard, review_dashboard.app.server.test_client()


def _csrf_token(response):
    match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
    assert match, "Login form should include a CSRF token"
    return match.group(1).decode("ascii")


def _login(client, password="test-only-password-548"):
    page = client.get("/login")
    return client.post("/login", data={
        "csrf_token": _csrf_token(page),
        "username": "review_clinician",
        "password": password,
    })


def test_login_page_and_full_authenticated_dashboard_lifecycle(login_app):
    module, client = login_app
    assert module.app.server.config["SESSION_COOKIE_HTTPONLY"] is True
    assert module.app.server.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert module.app.server.config["SESSION_COOKIE_SECURE"] is False
    assert module.app.server.permanent_session_lifetime == timedelta(minutes=30)

    login_page = client.get("/login")
    assert login_page.status_code == 200
    assert b"Explainable Early-Risk Prediction for Alzheimer's and Related Dementias" in login_page.data
    assert b'name="username"' in login_page.data
    assert b'name="password"' in login_page.data
    assert b"password-toggle" in login_page.data
    assert b"Research demonstration only" in login_page.data

    assert client.get("/").status_code == 302
    assert client.get("/_dash-layout").status_code == 401
    assert client.get("/_dash-dependencies").status_code == 401
    callback_payload = {
        "output": "tab-content.children",
        "outputs": {"id": "tab-content", "property": "children"},
        "changedPropIds": ["main-tabs.value"],
        "inputs": [{"id": "main-tabs", "property": "value", "value": "patient-calculator"}],
        "state": [],
    }
    assert client.post("/_dash-update-component", json=callback_payload).status_code == 401

    rejected = _login(client, password="wrong-password")
    assert rejected.status_code == 401
    assert b"Invalid username or password" in rejected.data
    assert b"test-only-password-548" not in rejected.data
    assert b"$argon2id$" not in rejected.data

    accepted = _login(client)
    assert accepted.status_code == 302
    assert accepted.headers["Location"].endswith("/")
    with client.session_transaction() as stored_session:
        assert stored_session.get("clinician_id") is not None
        assert "username" not in stored_session
        assert "password" not in stored_session
        assert "password_hash" not in stored_session
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200
    assert b"password_hash" not in layout.data
    assert b"test-only-password-548" not in layout.data
    assert b"Log out" in layout.data
    for tab in (b"Patient Calculator", b"Calibration Inspector", b"Fairness Auditor",
                b"Negative Tests", b"Population Analytics"):
        assert tab in layout.data
    assert client.get("/").status_code == 200  # Refresh retains the signed session.

    callback_response = client.post("/_dash-update-component", json=callback_payload)
    assert callback_response.status_code == 200
    selector_payload = {
        "output": "calculator-body.children",
        "outputs": {"id": "calculator-body", "property": "children"},
        "changedPropIds": ["calculator-mode.value"],
        "inputs": [{"id": "calculator-mode", "property": "value", "value": "examples"}],
        "state": [],
    }
    selector_response = client.post("/_dash-update-component", json=selector_payload)
    assert selector_response.status_code == 200
    assert b"Demo Patient #01" in selector_response.data
    assert b"Demo Patient #50" in selector_response.data
    assert len(module.demo_patients) == 50
    assert len(module.app.callback_map) >= 1

    assert client.get("/logout").status_code == 302
    assert client.get("/_dash-layout").status_code == 401
    assert client.get("/").status_code == 302

    assert _login(client).status_code == 302
    module.app.server.config["PERMANENT_SESSION_LIFETIME"] = timedelta(seconds=-1)
    assert client.get("/_dash-layout").status_code == 401
