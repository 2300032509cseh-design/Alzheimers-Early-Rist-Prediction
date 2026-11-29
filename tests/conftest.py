"""Shared pytest fixtures for the capstone test suite."""
import importlib.util
import json
import sqlite3
from pathlib import Path
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import pandas as pd
import numpy as np


@pytest.fixture(scope="session")
def splits():
    from src.data.dataset_loader import MHASDatasetLoader
    loader = MHASDatasetLoader()
    return loader.get_multimodal_splits()


@pytest.fixture(scope="session")
def trained_model(splits):
    from src.models.multimodal_model import MultimodalCalibratedModel
    m = MultimodalCalibratedModel.from_config()
    m.fit(splits["train"], splits["calib"], splits["all_features"])
    return m


@pytest.fixture(scope="session")
def risk_service():
    from src.models.risk_service import RiskService
    return RiskService()


@pytest.fixture
def small_batch():
    """Minimal valid batch DataFrame for unit tests (no real model needed)."""
    return pd.DataFrame([
        {"recuerdo1": 2.0, "recuerdo2": 1.0, "visualscan": 10.0,
         "orientacion": 1.0, "serial7": 1.0, "edad": 80.0,
         "educacion": 3.0, "sexo": 0, "urbano": 1,
         "hipertension": 1, "diabetes": 1, "embolia": 0,
         "n_sint_depr": 5, "n_abvd": 2},
        {"recuerdo1": 7.0, "recuerdo2": 6.0, "visualscan": 50.0,
         "orientacion": 3.0, "serial7": 4.0, "edad": 55.0,
         "educacion": 12.0, "sexo": 1, "urbano": 1,
         "hipertension": 0, "diabetes": 0, "embolia": 0,
         "n_sint_depr": 0, "n_abvd": 0},
    ])

@pytest.fixture
def load_module():
    """Execute a fresh module and configure isolated auth DB paths before use."""
    def load(name, path, *, db_path=None):
        source = Path(__file__).resolve().parents[1] / path
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Auth modules must be imported without database side effects. Set the
        # per-test path before the caller explicitly invokes init_db().
        if db_path is not None and hasattr(module, "DB_PATH"):
            module.DB_PATH = str(db_path)
        return module
    return load


@pytest.fixture
def review_report():
    # Schema-v2 test data. The six gaps mirror the historical aggregate report.
    return {
        "schema_version": 2, "test_rows": 4,
        "multimodal_calibrated": {
            "isotonic": {"auroc": .81, "ece": .032, "brier_score": .12},
            "platt": {"auroc": .82, "ece": .054, "brier_score": .14},
        },
        "reliability_bins": {
            "isotonic": [{"predicted": .1, "observed": 0., "count": 2},
                         {"predicted": .7, "observed": .5, "count": 2}],
            "platt": [{"predicted": .2, "observed": 0., "count": 1},
                      {"predicted": .8, "observed": 1 / 3, "count": 3}],
        },
        "fairness": {
            dim: {"baseline": {"equalized_odds_gap": baseline},
                  "isotonic": {"equalized_odds_gap": isotonic}}
            for dim, baseline, isotonic in (
                ("sex_label", .060044966598792576, .008924731182795798),
                ("age_subgroup", .16818539446391534, .1402597402597403),
                ("edu_subgroup", .17883885658933366, .14794056308654846),
            )
        },
    }


@pytest.fixture
def review_dashboard(monkeypatch, tmp_path, load_module, review_report):
    from src.data.dataset_loader import MHASDatasetLoader
    from src.evaluation import evaluate_all

    def forbidden(*args, **kwargs):
        pytest.fail("Isolated dashboard test entered a cohort, evaluation or SQLite path")

    monkeypatch.setattr(MHASDatasetLoader, "load_raw_data", forbidden)
    monkeypatch.setattr(MHASDatasetLoader, "get_multimodal_splits", forbidden)
    monkeypatch.setattr(evaluate_all, "evaluate_complete_system", forbidden)
    monkeypatch.setattr(evaluate_all.MultimodalCalibratedModel, "evaluate", forbidden)
    monkeypatch.setattr(evaluate_all.SingleModalityBaseline, "evaluate", forbidden)
    monkeypatch.setattr(evaluate_all.MandatoryNegativeTestCampaign, "run_all_negative_tests", forbidden)
    monkeypatch.setattr(evaluate_all.SubgroupFairnessAuditor, "evaluate_subgroup_fairness", forbidden)
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(evaluate_all, "REPORT_PATH", tmp_path / "evaluation_report.json")
    monkeypatch.setattr(evaluate_all, "CALIBRATION_SELECTION_PATH", tmp_path / "calibration_selection.json")
    evaluate_all.REPORT_PATH.write_text(json.dumps(review_report), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLASK_SECRET_KEY", "test-only-secret-key-32-bytes-minimum")
    monkeypatch.setenv("FLASK_LOCAL_HTTP", "1")
    monkeypatch.setattr(sys, "argv", ["app", "--review"])
    return load_module("review_dashboard", "src/dashboard/app.py")
