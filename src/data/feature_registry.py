"""
Feature Registry: Canonical 5-block feature specification for the
Alzheimer's Early-Risk Prediction Pipeline (MHAS / NIA PREPARE).

MHAS column names are used throughout. The biological block uses
simulated values (clearly tagged with biomarker_source='simulated').

Block layout follows the causal order: demographic → clinical →
behavioral → cognitive → biological.
"""

# ── Block 1: Demographic (non-modifiable, always-available) ─────────────────
# MHAS column → meaning
DEMOGRAPHIC = [
    "edad",          # age in years
    "sexo",          # 0=Female, 1=Male
    "educacion",     # years of schooling
    "urbano",        # 1=urban locality, 0=rural
    "edo_civil",     # marital status (coded 1-6 in MHAS)
]

# ── Block 2: Traditional clinical (modifiable risk factors) ─────────────────
CLINICAL = [
    "hipertension",   # self-reported hypertension dx
    "diabetes",       # self-reported diabetes dx
    "embolia",        # stroke history
    "infarto",        # heart disease / myocardial infarction
    "bmi_imp",        # BMI (imputed)
    "n_sint_depr",    # depression symptom count (CES-D proxy)
    "n_abvd",         # ADL impairment count
    "n_aivd",         # IADL impairment count
    "n_mov",          # mobility limitation count
    "salud",          # self-rated health (1=excellent … 5=poor)
    "cancer",         # cancer history
    "artritis",       # arthritis
    "enf_pulm",       # chronic lung disease
]

# ── Block 3: Lifestyle / behavioral ─────────────────────────────────────────
BEHAVIORAL = [
    "tabaco",          # current smoking (1=yes)
    "alcohol",         # alcohol consumption (1=yes)
    "ejer_3_por_sem",  # physical activity ≥3×/wk
    "asiste_club",     # attends club / social group
    "voluntario",      # volunteer work
    "cruci_rompe",     # crosswords / puzzles
    "juegos_mesa",     # board games
    "lee",             # reads newspapers / books
    "comu_telef_comp", # uses phone / computer
]

# ── Block 4: Cognitive (core O2 modality — MHAS subtests) ───────────────────
COGNITIVE = [
    "recuerdo1",      # immediate verbal learning (0-8)
    "recuerdo2",      # delayed verbal recall (0-8)
    "copiafiguras1",  # figure copy 1 (visuospatial)
    "copiafiguras2",  # figure copy 2
    "visualscan",     # visual scanning speed (0-60)
    "orientacion",    # temporal/spatial orientation
    "serial7",        # serial 7 subtractions (executive)
    "composite_cog_score",  # engineered composite (z-score weighted sum)
]

# ── Block 5: Biological / genetic (NOT in MHAS — simulated, clearly tagged) ─
# These are added by src/data/biological_features.add_simulated_biological_block().
# All rows will have biomarker_source='simulated'.
# NEVER mix these into AUROC / ECE / fairness claims made on MHAS alone.
BIOLOGICAL = [
    "apoe_e4_dosage",   # 0 / 1 / 2 copies — population-frequency sampled
    "ptau181_pg_ml",    # log-normal, correlated with age + baseline cognition
    "ab42_ab40_ratio",  # inversely correlated with pathology
    "nfl_pg_ml",        # neurofilament light chain
    "gfap_pg_ml",       # glial fibrillary acidic protein
    # Note: 'biomarker_source' column kept for lineage tracking but excluded
    # from model feature matrix (it is always 'simulated' on MHAS).
]

# ── Aggregated registry dict ─────────────────────────────────────────────────
FEATURE_REGISTRY = {
    "demographic": DEMOGRAPHIC,
    "clinical":    CLINICAL,
    "behavioral":  BEHAVIORAL,
    "cognitive":   COGNITIVE,
    "biological":  BIOLOGICAL,
}

# ── Ablation modality sets ───────────────────────────────────────────────────
# Ordered from simplest to richest for the ablation study sweep.
MODALITY_SETS = {
    "cognitive_only":          COGNITIVE,
    "cog+demo":                COGNITIVE + DEMOGRAPHIC,
    "cog+demo+clinical":       COGNITIVE + DEMOGRAPHIC + CLINICAL,
    "cog+demo+clin+behav":     COGNITIVE + DEMOGRAPHIC + CLINICAL + BEHAVIORAL,
    "all(+biological)":        COGNITIVE + DEMOGRAPHIC + CLINICAL + BEHAVIORAL + BIOLOGICAL,
}

# ── Target variable ──────────────────────────────────────────────────────────
TARGET = "dementia_risk"   # 1 = high-risk / impaired; 0 = normal / low-risk
                           # Operationalised from composite_cog_score + IADL/ADL
                           # threshold in dataset_loader.preprocess_data()

# ── Metadata for reporting ───────────────────────────────────────────────────
BLOCK_META = {
    "demographic":  {"label": "Demographic",          "color": "#6366f1", "icon": "👤"},
    "clinical":     {"label": "Clinical",             "color": "#ef4444", "icon": "🏥"},
    "behavioral":   {"label": "Behavioral/Lifestyle", "color": "#f59e0b", "icon": "🏃"},
    "cognitive":    {"label": "Cognitive",            "color": "#10b981", "icon": "🧠"},
    "biological":   {"label": "Biological (Sim.)",    "color": "#a78bfa", "icon": "🧬"},
}
