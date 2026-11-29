import pandas as pd
import pytest

from src.data.dataset_loader import MHASDatasetLoader
from src.evaluation.memory_only_pathway import classify_memory_pathway


def test_exclusive_pathways_match_synthetic_loader_target(monkeypatch):
    # Inputs are synthetic label-side scores, including values on both cutoffs.
    cases = [
        # score, IADL, ADL, memory, expected pathway
        (0.1, 0, 0, "5. pOoR", "memory_only"),
        (-0.85001, 0, 0, "Good", "cognitive_functional"),
        (-0.6, 0, 1, "Poor", "cognitive_functional"),
        (0.1, 1, 0, "Good", "negative"),
        (-0.85, 0, 0, None, "negative"),
        (-0.85, 1, 0, None, "cognitive_functional"),
        (-0.4, 1, 0, "Good", "negative"),
        (-0.40001, None, 1, "Good", "cognitive_functional"),
        (-0.6, None, None, "Good", "negative"),
        (-0.9, None, None, pd.NA, "cognitive_functional"),
        (None, 1, 1, "Poor", "memory_only"),
        (None, 1, 1, pd.NA, "negative"),
    ]
    frame = pd.DataFrame(cases, columns=["label_score", "n_aivd", "n_abvd", "memoria", "expected"],
                         index=range(20, 20 + len(cases)))
    pathways = classify_memory_pathway(frame)
    pd.testing.assert_series_equal(pathways, frame.expected.rename("proxy_pathway"))
    membership = pd.get_dummies(pathways)
    assert membership.sum(axis=1).eq(1).all()

    # Exercise the real target expression on fabricated rows. Stub only score
    # construction to avoid estimating reference statistics and to force exact cutoffs.
    def synthetic_scores(data, reference, columns):
        if reference is data:
            return {}, frame.label_score
        return {}, pd.Series(2.0, index=data.index)

    monkeypatch.setattr(MHASDatasetLoader, "_cognitive_features", staticmethod(synthetic_scores))
    inputs = frame.drop(columns=["expected", "label_score"]).assign(edad=65, educacion=6, sexo=1, urbano=1)
    prepared = MHASDatasetLoader().preprocess_data(inputs, training_positions=[0, 1])
    union = membership["memory_only"] | membership["cognitive_functional"]
    pd.testing.assert_series_equal(union.astype(int).rename("dementia_risk"), prepared.dementia_risk)


def test_predictor_score_cannot_substitute_for_missing_label_score():
    frame = pd.DataFrame({"composite_cog_score": [-1.0], "n_aivd": [0], "n_abvd": [0], "memoria": ["Good"]})
    with pytest.raises(KeyError, match="label_score"):
        classify_memory_pathway(frame)