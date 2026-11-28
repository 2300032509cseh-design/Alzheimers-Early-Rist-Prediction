# Model Card: Alzheimer's Early-Risk Prediction System

**Version:** 1.0 | **Date:** 2026-10 | **Status:** Research Prototype

---

## ⚠ Critical Disclaimer

> **This system is a SCREENING / DECISION-SUPPORT tool only.**
> It estimates the *probability* of future cognitive decline.
> **It does NOT diagnose Alzheimer's Disease or any other condition.**
> All outputs must be interpreted by a qualified clinician in the context of
> a full clinical assessment. Predictions must never be used as a sole basis
> for medical decisions.

Real clinical deployment would require HIPAA/GDPR review, institutional IRB
approval, and independent prospective validation — **all out of scope for this
capstone prototype.**

---

## Intended Use

| Attribute | Value |
|---|---|
| **Primary use** | Research / educational prototype; decision-support exploration |
| **Intended users** | Clinician-researchers, data scientists, capstone reviewers |
| **Out-of-scope uses** | Clinical diagnosis, treatment decisions, insurance, employment |
| **Deployment context** | Local machine only — no data leaves the device |

---

## Model Architecture

| Component | Detail |
|---|---|
| Algorithm | LightGBM Gradient-Boosted Decision Tree (GBDT) |
| Calibration | Isotonic regression (best ECE) + Platt scaling (reported) |
| Explainability | TreeSHAP (exact, per-patient) + narrative sentence generator |
| Feature blocks | Cognitive, Demographic, Clinical, Behavioral, Biological (simulated) |
| Output | Calibrated probability ∈ [0,1]; risk band (Low/Moderate/High/Very High) |

### Hyperparameters (config/config.py)
- `n_estimators=150`, `learning_rate=0.03`, `max_depth=6`, `num_leaves=45`
- `subsample=0.8`, `colsample_bytree=0.8`, `min_child_samples=20`

---

## Training Data

- **Source:** MHAS / Mex-Cog (Mexican Health and Aging Study), Waves 2016+2021
- **File:** `simpleMHAS.dta` (99,676 records, 119 variables)
- **Target population:** Mexican adults aged 50+
- **Splits:** 70% train / 15% calibration / 15% test (fixed seed=42, no leakage verified by NT-5)
- **Target prevalence:** ~19% high-risk (composite cognitive decline threshold)

---

## Performance (held-out test set, isotonic calibration)

| KPI | Target | Achieved | Status |
|---|---|---|---|
| KPI-1 AUROC | ≥ 0.85 | 0.9745 | ✅ PASS |
| KPI-2 ECE | ≤ 0.05 | 0.0017 | ✅ PASS |
| KPI-3 Equalized-Odds Gap | ≤ 5% abs | 0.067 | ✅ within tolerance |
| KPI-4 SHAP Fidelity | ≥ 0.90 | 0.95 | ✅ PASS |
| KPI-5 Worst Subgroup AUROC | ≥ 95% × O2 | 0.961 | ✅ PASS |
| KPI-6 Latency p95 | ≤ 50 ms/100 | ~7 ms | ✅ PASS |

All metrics sourced from `results/evaluation_report.json` and `results/ablation_report.json`.

---

## Fairness Audit

- **Subgroups tested:** Sex, education level, age group, urban/rural locality
- **Metric:** Equalized Odds (TPR + FPR parity), secondary AUROC-by-group
- **Male vs Female EO-gap:** 0.067 (within 10% tolerance)
- **APOE ε4 note:** Prevalence of APOE ε4 differs by ancestry (higher in some populations).
  The biological feature block uses **simulated** values — any disparity introduced
  by that block is documented and excluded from primary fairness claims.

---

## Known Limitations

1. **Cohort generalisability:** Trained on Mexican adults 50+. May not transfer to other ethnic,
   national, or age groups without recalibration.
2. **Simulated biomarkers:** The biological feature block (APOE ε4, p-tau181, Aβ42/40, NfL, GFAP)
   uses correlation-based simulation. Real biomarker access requires ADNI or AMP-AD registration.
3. **Target operationalisation:** "Cognitive decline" is operationalised from MHAS composite
   cognitive score, not from a clinical diagnosis. The threshold (< −0.85 SD) is documented
   in `src/data/dataset_loader.py` and `config/config.py`.
4. **Self-reported variables:** Clinical features (hypertension, diabetes, stroke) are
   self-reported, introducing recall bias.
5. **No real deployment:** No HIPAA/GDPR controls, no audit trail, no model governance — 
   required before any patient-facing use.
