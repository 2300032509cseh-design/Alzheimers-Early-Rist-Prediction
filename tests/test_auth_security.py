"""Focused authentication migration checks against isolated SQLite databases."""
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from argon2 import PasswordHasher


@pytest.fixture
def auth_db(tmp_path, load_module):
    database = tmp_path / "clinicians.sqlite"
    module = load_module("isolated_auth_db", "src/auth/db.py", db_path=database)
    module.init_db()
    return module, database


def test_import_has_no_database_side_effect_and_explicit_init_uses_temp_path(
    monkeypatch, tmp_path, load_module
):
    database = tmp_path / "not-created-on-import.sqlite"

    def forbidden_connect(*args, **kwargs):
        pytest.fail("Importing auth.db attempted to connect to SQLite")

    monkeypatch.setattr(sqlite3, "connect", forbidden_connect)
    module = load_module("side_effect_free_auth_db", "src/auth/db.py", db_path=database)
    assert not database.exists()

    monkeypatch.undo()
    module.init_db()
    assert database.is_file()
    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert {"doctors", "patient_assessments", "audit_log"} <= tables


def insert_legacy(module, database, password="legacy secret"):
    connection = sqlite3.connect(database)
    cursor = connection.execute(
        "INSERT INTO doctors (username, password_hash, full_name) VALUES (?, ?, ?)",
        ("legacy_user", hashlib.sha256(password.encode()).hexdigest(), "Legacy User"),
    )
    connection.commit()
    doctor_id = cursor.lastrowid
    connection.close()
    return doctor_id


def stored_hash(database, doctor_id):
    with sqlite3.connect(database) as connection:
        return connection.execute(
            "SELECT password_hash FROM doctors WHERE id=?", (doctor_id,)
        ).fetchone()[0]


def test_legacy_login_upgrades_hash_and_audits(auth_db):
    module, database = auth_db
    doctor_id = insert_legacy(module, database)
    doctor = module.validate_login(" LEGACY_USER ", "legacy secret")
    encoded = stored_hash(database, doctor_id)
    assert encoded.startswith("$argon2id$")
    assert PasswordHasher().verify(encoded, "legacy secret")
    assert "password_hash" not in doctor
    assert module.get_doctor(doctor_id) == doctor
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT action FROM audit_log WHERE doctor_id=?", (doctor_id,)
        ).fetchone()[0] == "LOGIN"


def test_invalid_legacy_login_preserves_hash(auth_db):
    module, database = auth_db
    doctor_id = insert_legacy(module, database)
    before = stored_hash(database, doctor_id)
    assert module.validate_login("legacy_user", "incorrect") is None
    assert stored_hash(database, doctor_id) == before


def test_argon2_login_and_new_account_hash(auth_db):
    module, database = auth_db
    created = module.create_account("new_user", "new secure password", "New User")
    assert created["success"]
    doctor = created["doctor"]
    encoded = stored_hash(database, doctor["id"])
    assert encoded.startswith("$argon2id$")
    assert "password_hash" not in doctor
    assert module.validate_login("new_user", "new secure password")["id"] == doctor["id"]


def test_concurrent_legacy_logins_upgrade_once_safely(auth_db):
    module, database = auth_db
    doctor_id = insert_legacy(module, database)

    def login(_):
        return module.validate_login("legacy_user", "legacy secret")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(login, range(2)))
    assert all(result and result["id"] == doctor_id for result in results)
    encoded = stored_hash(database, doctor_id)
    assert encoded.startswith("$argon2id$")
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM audit_log WHERE doctor_id=? AND action='LOGIN'",
            (doctor_id,),
        ).fetchone()[0] == 2
