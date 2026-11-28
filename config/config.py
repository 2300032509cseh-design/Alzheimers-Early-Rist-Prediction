# =============================================================================
# Capstone Project — Central Configuration
# All hyperparameters, thresholds, and paths live here.
# Import with: from config.config import CFG
# =============================================================================

CFG = {
    # ── Data ─────────────────────────────────────────────────────────────────
    "data": {
        "raw_path":        "simpleMHAS.dta",
        "processed_path":  "data/processed/mhas_processed.parquet",
        "random_seed":     42,
        "train_frac":      0.70,
        "calib_frac":      0.15,
        # test_frac = 1 - train_frac - calib_frac = 0.15
        "target_col":      "dementia_risk",
        "cog_threshold_sd": -0.85,   # composite_cog_score threshold for dementia_risk=1
        "cog_iadl_threshold_sd": -0.40,  # secondary compound criterion
    },

    # ── Model ─────────────────────────────────────────────────────────────────
    "lgbm": {
        "n_estimators":    150,
        "learning_rate":   0.03,
        "max_depth":       6,
        "num_leaves":      45,
        "subsample":       0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "random_state":    42,
        "verbose":         -1,
    },

    # ── Calibration ───────────────────────────────────────────────────────────
    "calibration": {
        "n_bins_ece":     10,
        "default_method": "isotonic",  # "platt" | "isotonic"
    },

    # ── KPIs (acceptance thresholds) ──────────────────────────────────────────
    "kpi": {
        "auroc_min":           0.85,
        "auroc_vs_o2_delta":   0.02,
        "ece_max":             0.05,
        "fairness_gap_max":    0.05,   # absolute TPR/FPR gap tolerance
        "fairness_rel_improv": 0.05,   # 5% relative improvement over O2
        "shap_fidelity_min":   0.90,
        "worst_subgroup_frac": 0.95,   # worst subgroup AUROC >= 0.95 * O2
        "latency_p95_ms":      50.0,   # p95 latency budget (ms per 100 patients)
    },

    # ── Risk bands ────────────────────────────────────────────────────────────
    "risk_bands": {
        "low":       (0.00, 0.20),
        "moderate":  (0.20, 0.50),
        "high":      (0.50, 0.80),
        "very_high": (0.80, 1.00),
    },

    # ── Abstention ────────────────────────────────────────────────────────────
    "abstention": {
        "min_cognitive_features": 4,   # require at least 4 of the 8 cognitive cols
        "cognitive_features": [
            "recuerdo1", "recuerdo2", "copiafiguras1", "copiafiguras2",
            "visualscan", "orientacion", "serial7", "composite_cog_score",
        ],
    },

    # ── NT-6 biomarker validity ranges ────────────────────────────────────────
    "biomarker_ranges": {
        "ptau181_pg_ml":    (0.1,  1999.0),
        "ab42_ab40_ratio":  (0.01, 0.35),
        "nfl_pg_ml":        (0.1,  999.0),
        "gfap_pg_ml":       (0.1,  9999.0),
        "apoe_e4_dosage":   (0,    2),
    },

    # ── Narrative SHAP ────────────────────────────────────────────────────────
    "narrative": {
        "shap_adverb_thresholds": {
            "strongly":   1.5,   # |shap| > 1.5 × 90th-pct spread
            "moderately": 0.75,
            "slightly":   0.30,
            # < 0.30 → omit from narrative
        },
        "top_n_sentences": 6,    # max feature sentences shown
    },

    # ── Dashboard ─────────────────────────────────────────────────────────────
    "dashboard": {
        "host": "127.0.0.1",
        "port": 8050,
        "debug": False,
        "n_sample_patients": 15,
    },
}
