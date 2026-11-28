# Data Card: MHAS / Mex-Cog Dataset

**Dataset:** Mexican Health and Aging Study (MHAS), Waves 2016 + 2021
**Custodian:** University of Texas Medical Branch (UTMB) / INSP Mexico
**Access:** Free academic registration at https://www.MHASweb.org/
**Local file:** `simpleMHAS.dta` (28 MB Stata format, 99,676 records, 119 variables)

---

## Dataset Provenance

| Attribute | Value |
|---|---|
| Population | Community-dwelling Mexican adults aged 50+ |
| Waves used | 2016 (baseline cognitive assessment) + 2021 (follow-up) |
| Sample size | 26,839 unique participants (99,676 with repeated measures) |
| Geographic scope | National probability sample, Mexico |
| Ethical approval | IRB-approved longitudinal study; public use file |

---

## Key Variable Groups Used

| Block | MHAS Columns | Notes |
|---|---|---|
| Cognitive | recuerdo1/2, copiafiguras1/2, visualscan, orientacion, serial7 | HCAP-linked subtests |
| Demographic | edad, sexo, educacion, urbano, edo_civil | Standard sociodemographic |
| Clinical | hipertension, diabetes, embolia, infarto, bmi_imp, n_sint_depr, n_abvd/aivd | Self-reported diagnoses |
| Behavioral | tabaco, alcohol, ejer_3_por_sem, asiste_club, cruci_rompe, comu_telef_comp | Lifestyle items |
| Biological | **SIMULATED** — not in MHAS | See below |

---

## Target Variable

```
dementia_risk = 1  iff  composite_cog_score < -0.85 SD
                    OR  (composite_cog_score < -0.40 SD AND IADL+ADL impairment > 0)
                    OR  self-rated memory = "Poor"

composite_cog_score = weighted z-score:
  (z_recuerdo1 + 1.5×z_recuerdo2 + 1.2×z_orientacion + 0.8×z_visualscan) / 4.5
```

Threshold: −0.85 SD (approximately 1 SD below mean, roughly 19% prevalence).
This is an **operationalised proxy** — not a clinical diagnosis.

---

## Simulated Biological Block

MHAS does not contain genetic or plasma biomarker data.
The biological feature block is **generated synthetically** using:

```python
pathology = 0.6 × age_z − 0.4 × cog_z + noise
ptau181   = exp(2.9 + 0.35 × pathology + noise)   # log-normal, pg/mL
nfl_pg_ml = exp(2.2 + 0.30 × pathology + noise)
gfap_pg_ml= exp(3.1 + 0.25 × pathology + noise)
ab42_ab40 = clip(0.10 − 0.02 × pathology + noise, 0.04, 0.20)
apoe_e4   = choice([0,1,2], p=[0.60, 0.32, 0.08])
```

Every simulated row is tagged `biomarker_source = 'simulated'`.

**Rules:**
- Simulated biomarkers must NEVER appear in primary AUROC / ECE / fairness claims.
- All metrics with the biological block are labelled "(biological block: simulated)".
- For real biomarker data, register at https://adni.loni.usc.edu/ (ADNI).

---

## Splits

| Split | N | % | Purpose |
|---|---|---|---|
| Train | 69,773 | 70% | Model training |
| Calibration | 14,951 | 15% | Platt + isotonic calibration fit |
| Test | 14,952 | 15% | Independent evaluation (held-out) |

Splits use fixed `seed=42` with `np.random.permutation`. No stratification by target
(prevalence is balanced at ~19% across all splits, verified by NT-5).
