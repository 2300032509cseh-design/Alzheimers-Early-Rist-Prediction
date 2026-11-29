"""Attribute a prepared proxy outcome to an exclusive pathway for evaluation."""

import pandas as pd


def classify_memory_pathway(records: pd.DataFrame) -> pd.Series:
    """Use the loader's label-side score, functional counts and memory response.

    label_score must be the score used for the target after cognitive imputation.
    An absent column raises KeyError. A residual missing score satisfies neither
    numeric comparison. Missing memory cannot match "Poor". Missing or invalid
    functional counts contribute zero individually, as in the loader.

    Categories describe how the proxy rule evaluates, including its treatment
    of missing data. They do not establish clinical status.
    """
    score = pd.to_numeric(records["label_score"], errors="raise")
    iadl = pd.to_numeric(records["n_aivd"], errors="coerce").fillna(0)
    adl = pd.to_numeric(records["n_abvd"], errors="coerce").fillna(0)
    functional_limitations = (iadl + adl) > 0

    cognitive_functional = ((score < -0.85) | ((score < -0.4) & functional_limitations)).fillna(False)
    poor_memory = records["memoria"].astype(str).str.contains("Poor", case=False, na=False)

    pathway = pd.Series("negative", index=records.index, name="proxy_pathway", dtype=object)
    pathway.loc[poor_memory & ~cognitive_functional] = "memory_only"
    pathway.loc[cognitive_functional] = "cognitive_functional"
    return pathway