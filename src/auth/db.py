"""
Database Layer — SQLite for Multi-Doctor Dashboard
====================================================
Tables:
  doctors             — credentials + profile
  patient_assessments — saved risk predictions per doctor
  audit_log           — HIPAA-style action log

Seeded with 3 demo doctors on first run.
"""
import sqlite3
import hashlib
import hmac
import os
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "db", "clinicians.db")


# ── Helpers ──────────────────────────────────────────────────────────────────

_PASSWORD_HASHER = PasswordHasher()


def _legacy_hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _hash(password: str) -> str:
    """Hash a newly set password with Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def _public_doctor(row) -> Dict[str, Any]:
    return {key: row[key] for key in
            ("id", "username", "full_name", "hospital", "specialty", "created_at")}

def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Schema + Seed ─────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS doctors (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    full_name     TEXT    NOT NULL,
    hospital      TEXT    DEFAULT 'General Hospital',
    specialty     TEXT    DEFAULT 'Neurology',
    created_at    TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS patient_assessments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id     INTEGER NOT NULL,
    patient_label TEXT    DEFAULT 'Unnamed Patient',
    age           REAL,
    sex           TEXT,
    risk_pct      REAL,
    risk_band     TEXT,
    top_driver    TEXT,
    narrative     TEXT,
    feature_json  TEXT,
    result_json   TEXT,
    saved_at      TEXT    DEFAULT (datetime('now')),
    notes         TEXT    DEFAULT '',
    FOREIGN KEY (doctor_id) REFERENCES doctors(id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doctor_id  INTEGER,
    username   TEXT,
    action     TEXT,
    detail     TEXT    DEFAULT '',
    ts         TEXT    DEFAULT (datetime('now'))
);
"""

def init_db():
    """Create database tables without provisioning accounts or changing hashes."""
    conn = _connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


# ── Auth ──────────────────────────────────────────────────────────────────────

def validate_login(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Returns doctor dict on success, None on failure.
    Also writes an audit log entry.
    """
    normalized_username = (username or "").strip().lower()
    conn = _connect()
    try:
        row = conn.execute(
            """SELECT id, username, password_hash, full_name, hospital, specialty, created_at
               FROM doctors WHERE username = ?""",
            (normalized_username,),
        ).fetchone()
        valid = False
        legacy = False
        if row:
            stored_hash = row["password_hash"]
            legacy = not stored_hash.startswith("$argon2id$")
            if legacy:
                valid = hmac.compare_digest(stored_hash, _legacy_hash(password))
            else:
                try:
                    valid = _PASSWORD_HASHER.verify(stored_hash, password)
                except (VerifyMismatchError, VerificationError, InvalidHashError):
                    valid = False

        if not valid:
            conn.execute(
                "INSERT INTO audit_log (doctor_id, username, action, detail) VALUES (?,?,?,?)",
                (None, username or "", "LOGIN_FAIL", "Invalid credentials"),
            )
            conn.commit()
            return None

        if legacy:
            replacement = _hash(password)
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                "UPDATE doctors SET password_hash=? WHERE id=? AND password_hash=?",
                (replacement, row["id"], stored_hash),
            )
            if cursor.rowcount != 1:
                current = conn.execute(
                    "SELECT password_hash FROM doctors WHERE id=?", (row["id"],)
                ).fetchone()
                try:
                    if current is None or not _PASSWORD_HASHER.verify(current[0], password):
                        conn.rollback()
                        return None
                except (VerifyMismatchError, VerificationError, InvalidHashError):
                    conn.rollback()
                    return None

        conn.execute(
            "INSERT INTO audit_log (doctor_id, username, action, detail) VALUES (?,?,?,?)",
            (row["id"], normalized_username, "LOGIN", "Successful authentication"),
        )
        conn.commit()
        return _public_doctor(row)
    finally:
        conn.close()


def create_account(
    username: str,
    password: str,
    full_name: str,
    hospital: str = "General Hospital",
    specialty: str = "Neurology",
) -> Dict[str, Any]:
    """
    Create a new doctor account.
    Returns {'success': True, 'doctor': {...}} or {'success': False, 'error': str}.
    """
    username = username.strip().lower()
    if not username or not password or not full_name:
        return {"success": False, "error": "Please fill in all required fields."}

    conn = _connect()
    existing = conn.execute(
        "SELECT id FROM doctors WHERE username = ?", (username,)
    ).fetchone()
    if existing:
        conn.close()
        return {"success": False, "error": "Username already taken. Please choose another."}

    cur = conn.execute(
        "INSERT INTO doctors (username, password_hash, full_name, hospital, specialty) "
        "VALUES (?, ?, ?, ?, ?)",
        (username, _hash(password), full_name, hospital, specialty),
    )
    new_id = cur.lastrowid
    conn.execute(
        "INSERT INTO audit_log (doctor_id, username, action, detail) VALUES (?, ?, ?, ?)",
        (new_id, username, "ACCOUNT_CREATED", "New account registered"),
    )
    conn.commit()
    conn.close()

    doc = get_doctor(new_id)
    return {"success": True, "doctor": doc}


def get_doctor(doctor_id: int) -> Optional[Dict[str, Any]]:
    conn = _connect()
    row = conn.execute(
        "SELECT id, username, full_name, hospital, specialty, created_at "
        "FROM doctors WHERE id = ?", (doctor_id,)
    ).fetchone()
    conn.close()
    return _public_doctor(row) if row else None


# ── Patient assessments ───────────────────────────────────────────────────────

def save_assessment(
    doctor_id: int,
    patient_label: str,
    age: float,
    sex: str,
    risk_pct: float,
    risk_band: str,
    top_driver: str,
    narrative: str,
    feature_dict: dict,
    result_dict: dict,
    notes: str = "",
) -> int:
    """Save a risk assessment to the doctor's history. Returns new row id."""
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO patient_assessments
           (doctor_id, patient_label, age, sex, risk_pct, risk_band,
            top_driver, narrative, feature_json, result_json, notes)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (doctor_id, patient_label, age, sex, risk_pct, risk_band,
         top_driver, narrative,
         json.dumps(feature_dict), json.dumps(result_dict), notes)
    )
    new_id = cur.lastrowid
    conn.execute(
        "INSERT INTO audit_log (doctor_id, username, action, detail) VALUES (?,?,?,?)",
        (doctor_id, "", "SAVE_ASSESSMENT",
         f"Patient: {patient_label} | Risk: {risk_pct:.1f}% {risk_band}")
    )
    conn.commit()
    conn.close()
    return new_id


def get_doctor_assessments(doctor_id: int) -> List[Dict[str, Any]]:
    """Return all saved assessments for this doctor, newest first."""
    conn = _connect()
    rows = conn.execute(
        """SELECT id, patient_label, age, sex, risk_pct, risk_band,
                  top_driver, narrative, notes, saved_at
           FROM patient_assessments
           WHERE doctor_id = ?
           ORDER BY saved_at DESC""",
        (doctor_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_assessment(assessment_id: int, doctor_id: int) -> bool:
    """Delete an assessment (only if it belongs to this doctor)."""
    conn = _connect()
    cur = conn.execute(
        "DELETE FROM patient_assessments WHERE id = ? AND doctor_id = ?",
        (assessment_id, doctor_id)
    )
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def update_notes(assessment_id: int, doctor_id: int, notes: str):
    conn = _connect()
    conn.execute(
        "UPDATE patient_assessments SET notes = ? WHERE id = ? AND doctor_id = ?",
        (notes, assessment_id, doctor_id)
    )
    conn.commit()
    conn.close()


def get_audit_log(doctor_id: int, limit: int = 50) -> List[Dict[str, Any]]:
    conn = _connect()
    rows = conn.execute(
        "SELECT action, detail, ts FROM audit_log WHERE doctor_id = ? ORDER BY ts DESC LIMIT ?",
        (doctor_id, limit)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_stats() -> Dict[str, Any]:
    """Admin-only: aggregate stats across all doctors."""
    conn = _connect()
    total_docs = conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0]
    total_pats = conn.execute("SELECT COUNT(*) FROM patient_assessments").fetchone()[0]
    high_risk  = conn.execute(
        "SELECT COUNT(*) FROM patient_assessments WHERE risk_band IN ('High','Very High')"
    ).fetchone()[0]
    per_doctor = conn.execute(
        """SELECT d.full_name, COUNT(a.id) as n
           FROM doctors d LEFT JOIN patient_assessments a ON d.id = a.doctor_id
           GROUP BY d.id"""
    ).fetchall()
    conn.close()
    return {
        "total_doctors":     total_docs,
        "total_assessments": total_pats,
        "high_risk_count":   high_risk,
        "per_doctor":        [dict(r) for r in per_doctor],
    }
