"""
Feature Expansion Module — Tier-1 Real MHAS Features
======================================================
Extracts every available signal from simpleMHAS.dta beyond the original 33-feature set.

New feature groups (all from real MHAS data, no simulation):
  A. CES-D individual items  (9 binary symptoms → richer than 1 total)
  B. Motor / functional detail (fine motor, gross motor, large-muscle index)
  C. Healthcare utilisation   (doctor visits, hospitalisation, illness count)
  D. SES composite            (net worth log, working hours, employment status)
  E. Extended behavioural     (TV watching, purchases, crafts, caregiving, courses)
  F. Trajectory proxy         (participation-pattern flag for multi-wave subjects)
  G. Interaction features     (age×education, age×depression, cognitive×ADL)

Leakage rule: none of these features come from the 2021 wave (future outcome).
All are baseline or time-invariant.
"""
import pandas as pd
import numpy as np
from typing import List


# ── A. CES-D individual symptom items ────────────────────────────────────────
# Original pipeline uses only n_sint_depr (count 0-9).
# Individual items add directional signal: loneliness, fatigue, restless sleep differ.
CESD_ITEMS = [
    "deprimido",    # felt depressed
    "esfuerzo",     # everything was an effort
    "intranquilo",  # restless sleep
    "feliz",        # felt happy  (REVERSE-CODED protective)
    "solo",         # felt lonely
    "disf_vida",    # enjoyed life (REVERSE protective)
    "triste",       # felt sad
    "cansado",      # felt tired
    "energia",      # had energy  (REVERSE protective)
]
CESD_PROTECTIVE = {"feliz", "disf_vida", "energia"}  # these are already 0=bad in MHAS


# ── B. Motor / functional detail ──────────────────────────────────────────────
MOTOR_COLS = [
    "motoras_gruesas",   # gross motor limitations (0–5)
    "motoras_finas",     # fine motor limitations  (0–3)
    "n_img",             # large-muscle index (0–4)
    "n_abvd_wh",         # Wallace-Herzog ADL index (0–3)
]


# ── C. Health services / morbidity ───────────────────────────────────────────
HEALTH_SERVICE_COLS = [
    "n_enf",             # total chronic illness count (0–7)
    "visita_medica",     # visited doctor past 12 months (0/1)
    "hospitalizacion",   # hospitalised past 12 months (0/1)
    "salud_glob",        # self-rated global health (1–5) if available
]


# ── D. SES / economic proxies ─────────────────────────────────────────────────
SES_COLS = [
    "imp_neto_log",      # log(net_worth + offset) — derived
    "horas_trabajadas",  # hours worked / week (0 if not working)
    "currently_working", # 1 if employed/self-employed — derived from ocupacion
]


# ── E. Extended behavioural activities ───────────────────────────────────────
EXTENDED_BEHAV_COLS = [
    "ve_tv",            # watches TV
    "compras",          # makes purchases (community engagement)
    "act_mant",         # household maintenance
    "cose",             # sewing / handicrafts
    "asiste_cursos",    # attends training / classes
    "cuida_adulto",     # cares for a sick adult
    "cuida_menor",      # cares for children
    "med_farm",         # visits doctor / pharmacy
]


# ── F. Trajectory / multi-wave proxy ─────────────────────────────────────────
TRAJECTORY_COLS = [
    "multi_wave_subject",   # 1 if person appeared in ≥3 waves — derived
    "age_at_first_obs",     # edad at earliest wave — proxy for cohort entry age
]


# ── G. Engineered interaction features ───────────────────────────────────────
INTERACTION_COLS = [
    "age_x_education",      # edad × educacion / 100
    "age_x_depression",     # edad × n_sint_depr / 100
    "cog_x_adl",            # composite_cog_score × n_abvd  (cognitive-functional)
    "depression_x_social",  # n_sint_depr × (asiste_club + voluntario + lee)
    "multimorbidity",       # n_enf ≥ 2 (binary high-burden flag)
]


# ── Full expanded feature list (excluding original registry) ─────────────────
EXPANDED_FEATURES = (
    CESD_ITEMS
    + MOTOR_COLS
    + HEALTH_SERVICE_COLS
    + SES_COLS
    + EXTENDED_BEHAV_COLS
    + TRAJECTORY_COLS
    + INTERACTION_COLS
)


# ════════════════════════════════════════════════════════════════════════════
# Main expansion function
# ════════════════════════════════════════════════════════════════════════════

def expand_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all Tier-1 expanded features to a preprocessed MHAS DataFrame.

    Parameters
    ----------
    df : preprocessed DataFrame (output of MHASDatasetLoader.preprocess_data)

    Returns
    -------
    DataFrame with additional columns (original columns preserved).
    """
    df = df.copy()

    # ── A. CES-D individual items ─────────────────────────────────────────
    for col in CESD_ITEMS:
        if col in df.columns:
            # Convert categorical "0.No" / "1.Yes" → 0/1 float
            if df[col].dtype.name == "category" or df[col].dtype == object:
                df[col] = df[col].astype(str).str.extract(r"(\d)").astype(float)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(0.0)

    # ── B. Motor / functional detail ──────────────────────────────────────
    for col in MOTOR_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # ── C. Health services ────────────────────────────────────────────────
    if "n_enf" in df.columns:
        df["n_enf"] = pd.to_numeric(df["n_enf"], errors="coerce").fillna(0.0)
    for col in ["visita_medica", "hospitalizacion"]:
        if col in df.columns:
            if df[col].dtype.name == "category" or df[col].dtype == object:
                df[col] = df[col].astype(str).str.extract(r"(\d)").astype(float)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(0.0)
    if "salud_glob" in df.columns:
        df["salud_glob"] = pd.to_numeric(df["salud_glob"], errors="coerce").fillna(3.0)

    # ── D. SES composite ──────────────────────────────────────────────────
    if "imp_neto" in df.columns:
        net_worth = pd.to_numeric(df["imp_neto"], errors="coerce").fillna(0.0)
        # Log-transform with offset to handle negatives / zeros
        df["imp_neto_log"] = np.log1p(np.maximum(net_worth, 0))
    else:
        df["imp_neto_log"] = 0.0

    if "horas_trabajadas" in df.columns:
        df["horas_trabajadas"] = pd.to_numeric(df["horas_trabajadas"], errors="coerce").fillna(0.0)
    else:
        df["horas_trabajadas"] = 0.0

    # Employment: ocupacion encoded as category, extract numeric
    if "ocupacion" in df.columns:
        ocu_str = df["ocupacion"].astype(str).str.lower()
        df["currently_working"] = ocu_str.str.contains(r"trabaj|emplead|autoem", regex=True).astype(float)
    elif "autoem" in df.columns:
        df["currently_working"] = pd.to_numeric(df["autoem"], errors="coerce").fillna(0.0)
    else:
        df["currently_working"] = 0.0

    # ── E. Extended behavioural ───────────────────────────────────────────
    for col in EXTENDED_BEHAV_COLS:
        if col in df.columns:
            if df[col].dtype.name == "category" or df[col].dtype == object:
                df[col] = df[col].astype(str).str.extract(r"(\d)").astype(float)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(0.0)
        else:
            df[col] = 0.0

    # ── F. Trajectory proxy ───────────────────────────────────────────────
    if "ron_pat" in df.columns:
        # Count number of "1" chars in participation pattern string
        pat_str = df["ron_pat"].astype(str)
        n_waves = pat_str.apply(lambda s: s.count("1") + s.count("2") + s.count("5"))
        df["multi_wave_subject"] = (n_waves >= 3).astype(float)
    else:
        df["multi_wave_subject"] = 0.0

    # Age at first observation (use current age as proxy if only one wave)
    df["age_at_first_obs"] = pd.to_numeric(df["edad"], errors="coerce").fillna(70.0)

    # ── G. Interaction features ───────────────────────────────────────────
    edad   = pd.to_numeric(df["edad"],        errors="coerce").fillna(70.0)
    educ   = pd.to_numeric(df["educacion"],   errors="coerce").fillna(4.0)
    depr   = pd.to_numeric(df["n_sint_depr"], errors="coerce").fillna(0.0)
    cog    = df.get("composite_cog_score", pd.Series(0.0, index=df.index))
    adl    = pd.to_numeric(df["n_abvd"], errors="coerce").fillna(0.0)
    social = (
        pd.to_numeric(df.get("asiste_club",  pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0) +
        pd.to_numeric(df.get("voluntario",   pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0) +
        pd.to_numeric(df.get("lee",          pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    )
    n_enf  = pd.to_numeric(df.get("n_enf",   pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)

    df["age_x_education"]     = (edad * educ) / 100.0
    df["age_x_depression"]    = (edad * depr) / 100.0
    df["cog_x_adl"]           = cog * adl
    df["depression_x_social"] = depr * social
    df["multimorbidity"]      = (n_enf >= 2).astype(float)

    return df


def get_expanded_feature_list(df: pd.DataFrame, base_features: list) -> list:
    """
    Returns the full feature list = base_features + all expanded features present in df.
    Deduplicates; always puts base features first.
    """
    new_feats = [f for f in EXPANDED_FEATURES if f in df.columns and f not in base_features]
    return base_features + new_feats


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.data.dataset_loader import MHASDatasetLoader
    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    train  = expand_features(splits["train"])
    base   = splits["all_features"]
    full   = get_expanded_feature_list(train, base)
    print(f"Base features:     {len(base)}")
    print(f"Expanded features: {len(full)}")
    print(f"New additions:     {len(full) - len(base)}")
    print("New feature groups added:")
    for grp, cols in [("CES-D items", CESD_ITEMS), ("Motor detail", MOTOR_COLS),
                       ("Health services", HEALTH_SERVICE_COLS), ("SES", SES_COLS),
                       ("Extended behav", EXTENDED_BEHAV_COLS), ("Trajectory", TRAJECTORY_COLS),
                       ("Interactions", INTERACTION_COLS)]:
        present = [c for c in cols if c in train.columns]
        print(f"  {grp}: {len(present)}/{len(cols)} present")
