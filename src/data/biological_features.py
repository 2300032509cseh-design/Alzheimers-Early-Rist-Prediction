"""
Simulated Biological Feature Generator
=======================================
Adds plausible but clearly-tagged synthetic biomarkers to any MHAS DataFrame.

Design principles
-----------------
* Biomarker values are correlated with age and baseline cognition so they
  behave realistically in SHAP / feature-importance plots.
* Every row is tagged biomarker_source='simulated' — this string must
  survive all downstream merges so it is never confused with real data.
* Log-normal distributions match published reference ranges:
    pTau-181 (plasma): 2-20 pg/mL  → log(mu)≈2.9
    NfL (plasma):      5-40 pg/mL  → log(mu)≈2.2
    GFAP (plasma):    30-300 pg/mL → log(mu)≈3.1
    Aβ42/40 ratio:     0.06-0.16   → clipped linear model

Citation note for your write-up
---------------------------------
Simulated values are generated purely for modality-ablation purposes and
MUST NOT be reported in primary accuracy or calibration claims.
Label all such results with the prefix "(biological block: simulated)".
"""

import numpy as np
import pandas as pd


def add_simulated_biological_block(
    df: pd.DataFrame,
    seed: int = 42,
    cog_col: str = "composite_cog_score",
    age_col: str = "edad",
    reference: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Adds 5 simulated plasma-biomarker columns + a lineage tag to *df* (in-place copy).

    Parameters
    ----------
    df       : Preprocessed MHAS DataFrame (must contain cog_col and age_col).
    seed     : NumPy random seed for reproducibility.
    cog_col  : Composite cognitive score column (z-score weighted, higher = better).
    age_col  : Age column (years).

    Returns
    -------
    DataFrame with additional columns:
        apoe_e4_dosage   int    0 / 1 / 2
        ptau181_pg_ml    float  plasma p-Tau 181
        ab42_ab40_ratio  float  Aβ42 / Aβ40
        nfl_pg_ml        float  neurofilament light chain
        gfap_pg_ml       float  glial fibrillary acidic protein
        biomarker_source str    always 'simulated'
    """
    df = df.copy()
    rng = np.random.default_rng(seed)
    n = len(df)

    # ── Standardised drivers ────────────────────────────────────────────────
    reference = df if reference is None else reference
    age_ref = pd.to_numeric(reference[age_col], errors="coerce")
    age_fill = age_ref.median() if reference[age_col].dtype != object else 70.0
    age_ref = age_ref.fillna(age_fill)
    cog_ref = pd.to_numeric(reference[cog_col], errors="coerce").fillna(0.0)
    age_vals = pd.to_numeric(df[age_col], errors="coerce").fillna(age_fill)
    cog_vals = pd.to_numeric(df[cog_col], errors="coerce").fillna(0.0)
    age_z = (age_vals - age_ref.mean()) / (age_ref.std() + 1e-8)
    cog_z = (cog_vals - cog_ref.mean()) / (cog_ref.std() + 1e-8)

    # Latent "pathology" factor: higher with older age, lower with better cognition
    pathology = 0.6 * age_z.values - 0.4 * cog_z.values + rng.normal(0, 1, n)

    # ── APOE ε4 dosage (0/1/2 copies) ──────────────────────────────────────
    # Population frequencies ≈ 60% non-carrier, 32% one copy, 8% two copies
    df["apoe_e4_dosage"] = rng.choice([0, 1, 2], p=[0.60, 0.32, 0.08], size=n).astype(float)

    # Add APOE effect to pathology (each ε4 copy raises pathology ~0.4 SD)
    apoe_effect = 0.4 * df["apoe_e4_dosage"].values
    net_path = pathology + apoe_effect

    # ── Plasma p-Tau 181 (pg/mL) ────────────────────────────────────────────
    # Increases with pathology; log-normal with mu≈2.9, sigma≈0.3
    df["ptau181_pg_ml"] = np.exp(
        2.9 + 0.35 * net_path + rng.normal(0, 0.30, n)
    ).round(3)

    # ── Aβ42/Aβ40 ratio ─────────────────────────────────────────────────────
    # Decreases with pathology (amyloid deposition); clipped to physiological range
    df["ab42_ab40_ratio"] = np.clip(
        0.10 - 0.020 * net_path + rng.normal(0, 0.015, n),
        0.04, 0.20
    ).round(4)

    # ── Plasma NfL (pg/mL) ──────────────────────────────────────────────────
    df["nfl_pg_ml"] = np.exp(
        2.2 + 0.30 * net_path + rng.normal(0, 0.35, n)
    ).round(3)

    # ── Plasma GFAP (pg/mL) ─────────────────────────────────────────────────
    df["gfap_pg_ml"] = np.exp(
        3.1 + 0.25 * net_path + rng.normal(0, 0.35, n)
    ).round(3)

    # ── Lineage tag (CRITICAL — must not be dropped) ─────────────────────────
    df["biomarker_source"] = "simulated"

    return df


def log_transform_biomarkers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Log-transforms skewed biomarker columns before model training.
    Returns a copy; original df is unchanged.
    """
    df = df.copy()
    for col in ["ptau181_pg_ml", "nfl_pg_ml", "gfap_pg_ml"]:
        if col in df.columns:
            df[col] = np.log1p(df[col])
    return df


def biomarker_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a descriptive stats table for the biological block columns.
    Useful for the model card / supplementary appendix.
    """
    bio_cols = ["apoe_e4_dosage", "ptau181_pg_ml", "ab42_ab40_ratio",
                "nfl_pg_ml", "gfap_pg_ml"]
    present = [c for c in bio_cols if c in df.columns]
    summary = df[present].describe().T.round(4)
    summary["source"] = df.get("biomarker_source", pd.Series(["unknown"] * len(present))).iloc[0]
    return summary


if __name__ == "__main__":
    # Quick smoke-test
    dummy = pd.DataFrame({
        "composite_cog_score": np.random.normal(0, 1, 500),
        "edad": np.random.randint(55, 90, 500).astype(float),
    })
    result = add_simulated_biological_block(dummy)
    print("Biomarker columns added:", [c for c in result.columns if c not in dummy.columns])
    print(biomarker_summary(result))
