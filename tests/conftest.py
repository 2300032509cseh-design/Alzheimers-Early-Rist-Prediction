"""Shared pytest fixtures for the capstone test suite."""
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
    m = MultimodalCalibratedModel()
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
