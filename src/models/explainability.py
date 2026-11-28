"""
Narrative SHAP Explanation Engine
==================================
Converts raw SHAP values into clinician-readable sentences.

Design
------
* Per-feature template strings with {val}, {adverb}, {direction} slots.
* Adverb (strongly / moderately / slightly) calibrated relative to the
  90th-percentile of |SHAP| magnitudes across the training set.
* Unknown feature disclosure: "assumed population average".
* Overall summary paragraph naming top 2–3 drivers.
* ``explain_patient()`` returns both narrative and the classic SHAP dict
  so the dashboard can offer a "Show technical view" toggle.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import shap
from typing import Any, Dict, List, Optional, Tuple

# ── Human-readable clinical labels ──────────────────────────────────────────
FEATURE_CLINICAL_LABELS: Dict[str, str] = {
    # Cognitive
    "recuerdo1":         "Immediate Verbal Learning (0–8)",
    "recuerdo2":         "Delayed Verbal Recall (0–8)",
    "copiafiguras1":     "Figure Copy Score (0–2)",
    "copiafiguras2":     "Figure Copy Recall (0–2)",
    "visualscan":        "Visual Scanning Speed (0–60)",
    "orientacion":       "Temporal/Spatial Orientation (0–3)",
    "serial7":           "Serial-7 Subtraction (0–5)",
    "composite_cog_score": "Composite Cognitive Index",
    # Demographic
    "edad":              "Age (years)",
    "sexo":              "Biological Sex (1=Male)",
    "educacion":         "Years of Education",
    "urbano":            "Urban Residence",
    "edo_civil":         "Marital Status",
    "n_res":             "Household Size",
    "n_hijos_vivos":     "Living Children",
    # Clinical
    "hipertension":      "Hypertension",
    "diabetes":          "Diabetes",
    "embolia":           "Stroke History",
    "infarto":           "Heart Disease",
    "bmi_imp":           "Body Mass Index (BMI)",
    "n_sint_depr":       "Depressive Symptoms (CES-D, 0–9)",
    "n_abvd":            "ADL Limitations (0–5)",
    "n_aivd":            "IADL Limitations (0–4)",
    "n_mov":             "Mobility Limitations (0–5)",
    "salud":             "Self-Rated Health (1=Excellent–5=Poor)",
    "cancer":            "Cancer History",
    "artritis":          "Arthritis",
    "enf_pulm":          "Chronic Lung Disease",
    # Behavioral
    "tabaco":            "Current Smoker",
    "alcohol":           "Alcohol Consumption",
    "ejer_3_por_sem":    "Physical Exercise ≥3×/week",
    "asiste_club":       "Social Club Attendance",
    "voluntario":        "Volunteer Work",
    "cruci_rompe":       "Crosswords / Puzzles",
    "juegos_mesa":       "Board Games",
    "lee":               "Reading (books / newspapers)",
    "comu_telef_comp":   "Technology Use (phone/computer)",
    # Biological (simulated)
    "apoe_e4_dosage":    "APOE ε4 Copies (0/1/2)",
    "ptau181_pg_ml":     "Plasma p-Tau 181 (pg/mL)",
    "ab42_ab40_ratio":   "Aβ42/Aβ40 Ratio",
    "nfl_pg_ml":         "Neurofilament Light Chain (pg/mL)",
    "gfap_pg_ml":        "GFAP (pg/mL)",
}

# ── Per-feature narrative templates ─────────────────────────────────────────
# Slots: {val} patient value  |  {adverb}  |  {direction} increases/decreases
FEATURE_TEMPLATES: Dict[str, str] = {
    "edad": (
        "Age {val:.0f} — {adverb} {direction} risk. "
        "Risk rises steeply after 65."
    ),
    "recuerdo1": (
        "Immediate verbal learning score {val:.1f}/8 — {adverb} {direction} risk. "
        "Lower recall is an early cognitive marker."
    ),
    "recuerdo2": (
        "Delayed verbal recall score {val:.1f}/8 — {adverb} {direction} risk. "
        "Delayed recall is one of the strongest predictors of future decline."
    ),
    "copiafiguras1": (
        "Figure copy score {val:.1f}/2 — {adverb} {direction} risk "
        "(visuospatial ability)."
    ),
    "copiafiguras2": (
        "Figure copy recall {val:.1f}/2 — {adverb} {direction} risk "
        "(visuospatial memory)."
    ),
    "visualscan": (
        "Visual scanning speed {val:.0f}/60 — {adverb} {direction} risk "
        "(processing speed)."
    ),
    "orientacion": (
        "Orientation score {val:.0f}/3 — {adverb} {direction} risk. "
        "Disorientation in time and place is a hallmark of early dementia."
    ),
    "serial7": (
        "Serial-7 subtraction score {val:.0f}/5 — {adverb} {direction} risk "
        "(executive / working memory)."
    ),
    "composite_cog_score": (
        "Composite cognitive index {val:+.2f} SD — {adverb} {direction} risk. "
        "Scores below −0.85 SD indicate significant impairment."
    ),
    "educacion": (
        "Education {val:.0f} years — {adverb} {direction} risk. "
        "Higher education is associated with greater cognitive reserve."
    ),
    "hipertension": (
        "Hypertension {'present' if val else 'absent'} — {adverb} {direction} risk. "
        "Vascular risk factors accelerate neurodegeneration."
    ),
    "diabetes": (
        "Diabetes {'present' if val else 'absent'} — {adverb} {direction} risk. "
        "Type-2 diabetes is linked to increased dementia risk."
    ),
    "embolia": (
        "Stroke history {'present' if val else 'absent'} — {adverb} {direction} risk. "
        "Vascular events directly damage cognitive networks."
    ),
    "infarto": (
        "Heart disease {'present' if val else 'absent'} — {adverb} {direction} risk. "
        "Cardiac disease shares vascular pathways with brain health."
    ),
    "bmi_imp": (
        "BMI {val:.1f} — {adverb} {direction} risk."
    ),
    "n_sint_depr": (
        "Depressive symptoms {val:.0f}/9 (CES-D) — {adverb} {direction} risk. "
        "Depression is both a risk factor and an early symptom of AD."
    ),
    "n_abvd": (
        "ADL limitations {val:.0f}/5 — {adverb} {direction} risk "
        "(activities of daily living)."
    ),
    "n_aivd": (
        "IADL limitations {val:.0f}/4 — {adverb} {direction} risk "
        "(instrumental activities)."
    ),
    "n_mov": (
        "Mobility limitations {val:.0f}/5 — {adverb} {direction} risk."
    ),
    "salud": (
        "Self-rated health {val:.0f}/5 — {adverb} {direction} risk. "
        "(1=Excellent, 5=Poor)"
    ),
    "ejer_3_por_sem": (
        "Physical exercise ≥3×/week {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Regular exercise is one of the strongest modifiable protective factors."
    ),
    "asiste_club": (
        "Social club attendance {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Social engagement is neuroprotective."
    ),
    "voluntario": (
        "Volunteer work {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Purpose-driven social activity maintains cognitive reserve."
    ),
    "cruci_rompe": (
        "Crosswords / puzzles {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Cognitive leisure activities preserve processing speed."
    ),
    "lee": (
        "Regular reading {'yes' if val else 'no'} — {adverb} {direction} risk."
    ),
    "comu_telef_comp": (
        "Technology use {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Digital engagement is associated with maintained executive function."
    ),
    "tabaco": (
        "Current smoker {'yes' if val else 'no'} — {adverb} {direction} risk. "
        "Smoking accelerates vascular and neurodegenerative pathways."
    ),
    "alcohol": (
        "Alcohol consumption {'yes' if val else 'no'} — {adverb} {direction} risk."
    ),
    "apoe_e4_dosage": (
        "APOE ε4: {val:.0f} {'copy' if val==1 else 'copies'} — {adverb} {direction} risk. "
        "Each ε4 allele roughly doubles AD risk. [⚠ Simulated value]"
    ),
    "ptau181_pg_ml": (
        "p-Tau 181 = {val:.1f} pg/mL — {adverb} {direction} risk. "
        "Elevated tau suggests Alzheimer-type pathology. [⚠ Simulated value]"
    ),
    "ab42_ab40_ratio": (
        "Aβ42/Aβ40 ratio = {val:.3f} — {adverb} {direction} risk. "
        "Lower ratio indicates amyloid deposition. [⚠ Simulated value]"
    ),
    "nfl_pg_ml": (
        "NfL = {val:.1f} pg/mL — {adverb} {direction} risk. "
        "Elevated NfL reflects neuronal injury. [⚠ Simulated value]"
    ),
    "gfap_pg_ml": (
        "GFAP = {val:.1f} pg/mL — {adverb} {direction} risk. "
        "Elevated GFAP indicates astrocyte reactivity. [⚠ Simulated value]"
    ),
}

# Fallback template for any feature not in the dict above
_DEFAULT_TEMPLATE = "{label} = {val} — {adverb} {direction} risk."


def _adverb(abs_shap: float, spread_90: float) -> Optional[str]:
    """Return adverb string based on |SHAP| / 90th-pct spread, or None if too small."""
    if spread_90 < 1e-9:
        return "minimally"
    ratio = abs_shap / spread_90
    if ratio >= 1.5:
        return "strongly"
    elif ratio >= 0.75:
        return "moderately"
    elif ratio >= 0.30:
        return "slightly"
    return None  # omit from narrative


def _render_sentence(
    feat: str,
    val: Any,
    shap_val: float,
    spread_90: float,
    is_unknown: bool,
) -> Optional[str]:
    """Render one clinical sentence for a feature, or None if below threshold."""
    adv = _adverb(abs(shap_val), spread_90)
    if adv is None:
        return None

    direction = "increases" if shap_val > 0 else "decreases"
    label = FEATURE_CLINICAL_LABELS.get(feat, feat)

    template = FEATURE_TEMPLATES.get(feat, _DEFAULT_TEMPLATE)
    try:
        sentence = template.format(
            val=val, adverb=adv, direction=direction, label=label
        )
    except Exception:
        sentence = _DEFAULT_TEMPLATE.format(
            val=val, adverb=adv, direction=direction, label=label
        )

    if is_unknown:
        sentence += " (assumed population average — value unknown)"

    return sentence


# ── Main explainer class ─────────────────────────────────────────────────────

LEGACY_CLINICAL_LABELS = {
    "recuerdo1":        "Verbal Learning Score (0–8)",
    "recuerdo2":        "Delayed Verbal Recall (0–8)",
    "copiafiguras1":    "Constructional Praxis (0–2)",
    "copiafiguras2":    "Constructional Praxis Recall (0–2)",
    "visualscan":       "Visual Scanning Speed (0–60)",
    "orientacion":      "Orientation Score (0–3)",
    "serial7":          "Serial-7 Subtraction (0–5)",
    "edad":             "Patient Age (years)",
    "sexo":             "Biological Sex (1=Male, 0=Female)",
    "educacion":        "Education (years completed)",
    "urbano":           "Urban Residence (1=Urban)",
    "n_res":            "Household Size",
    "n_hijos_vivos":    "No. of Living Children",
    "cruci_rompe":      "Crosswords / Puzzles",
    "lee":              "Reads Books / Periodicals",
    "juegos_mesa":      "Plays Board Games",
    "comu_telef_comp":  "Uses Computer / Mobile Tech",
    "voluntario":       "Volunteer Work",
    "asiste_club":      "Attends Social Club",
    "ejer_3_por_sem":   "Physical Exercise 3×/Week",
    "tabaco":           "Currently Smokes",
    "alcohol":          "Consumes Alcohol",
    "hipertension":     "History of Hypertension",
    "diabetes":         "History of Diabetes",
    "enf_pulm":         "Respiratory Disease",
    "artritis":         "Arthritis Diagnosis",
    "infarto":          "History of Heart Attack",
    "embolia":          "History of Stroke",
    "cancer":           "Cancer Diagnosis",
    "n_sint_depr":      "CES-D Depressive Symptoms (0–9)",
    "n_abvd":           "ADL Limitations (0–5)",
    "n_aivd":           "IADL Limitations (0–4)",
    "n_mov":            "Mobility Limitations (0–5)",
    "bmi_imp":          "Body Mass Index (BMI)",
}

# Normal reference ranges for missing/imputed detection & clinical context
FEATURE_REFERENCE = {
    "recuerdo1":     {"normal_min": 4,    "normal_max": 8,    "unit": "/8",   "type": "continuous"},
    "recuerdo2":     {"normal_min": 3,    "normal_max": 8,    "unit": "/8",   "type": "continuous"},
    "visualscan":    {"normal_min": 15,   "normal_max": 60,   "unit": "/60",  "type": "continuous"},
    "orientacion":   {"normal_min": 2,    "normal_max": 3,    "unit": "/3",   "type": "continuous"},
    "serial7":       {"normal_min": 3,    "normal_max": 5,    "unit": "/5",   "type": "continuous"},
    "edad":          {"normal_min": 60,   "normal_max": 80,   "unit": " yrs", "type": "continuous"},
    "educacion":     {"normal_min": 6,    "normal_max": 20,   "unit": " yrs", "type": "continuous"},
    "bmi_imp":       {"normal_min": 18.5, "normal_max": 29.9, "unit": "",     "type": "continuous"},
    "n_sint_depr":   {"normal_min": 0,    "normal_max": 2,    "unit": "",     "type": "continuous"},
    "n_abvd":        {"normal_min": 0,    "normal_max": 1,    "unit": "",     "type": "continuous"},
    "n_aivd":        {"normal_min": 0,    "normal_max": 1,    "unit": "",     "type": "continuous"},
    "n_mov":         {"normal_min": 0,    "normal_max": 2,    "unit": "",     "type": "continuous"},
    # Binary flags — no range, just domain reference
    "sexo":          {"type": "binary"},
    "cruci_rompe":   {"type": "binary", "positive_label": "Yes", "negative_label": "No"},
    "ejer_3_por_sem":{"type": "binary", "positive_label": "Yes", "negative_label": "No"},
    "embolia":       {"type": "binary", "positive_label": "Yes (risk factor)", "negative_label": "No"},
    "diabetes":      {"type": "binary", "positive_label": "Yes (risk factor)", "negative_label": "No"},
    "hipertension":  {"type": "binary", "positive_label": "Yes", "negative_label": "No"},
}

# Imputation sentinels — values the loader fills in when data is missing
IMPUTATION_DEFAULTS = {
    "recuerdo1":    None,   # median-by-age imputed
    "recuerdo2":    None,   # median-by-age imputed
    "visualscan":   None,   # median-by-age imputed
    "orientacion":  None,   # median-by-age imputed
    "serial7":      None,   # median-by-age imputed
    "edad":         64.0,
    "educacion":    4.0,
    "n_res":        3.0,
    # clinical binary cols default to 0 on imputation
    "hipertension": 0.0,
    "diabetes":     0.0,
    "enf_pulm":     0.0,
    "artritis":     0.0,
    "infarto":      0.0,
    "embolia":      0.0,
    "cancer":       0.0,
    "n_sint_depr":  0.0,
    "n_abvd":       0.0,
    "n_aivd":       0.0,
    "n_mov":        0.0,
    "bmi_imp":      0.0,
}

# Natural-language explanations for the top features
FEATURE_NARRATIVES = {
    "recuerdo2":    ("Low delayed recall score", "is the strongest memory marker for dementia risk. "
                     "Scores below 3/8 strongly predict early cognitive decline."),
    "recuerdo1":    ("Low verbal learning score", "reflects reduced encoding capacity, an early dementia indicator."),
    "visualscan":   ("Slow visual scanning", "indicates processing speed decline, often preceding memory loss."),
    "orientacion":  ("Poor orientation", "reflects disorientation to time/place — a hallmark of dementia."),
    "serial7":      ("Low serial-7 score", "reflects working memory and executive function deficits."),
    "edad":         ("Advanced age", "is the primary non-modifiable risk factor for Alzheimer's disease."),
    "educacion":    ("Lower education", "reduces cognitive reserve, increasing vulnerability to dementia."),
    "n_sint_depr":  ("High depressive symptoms", "are associated with up to 2× increased dementia risk."),
    "n_abvd":       ("ADL limitations", "indicate functional decline that often co-occurs with cognitive impairment."),
    "n_aivd":       ("IADL limitations", "reflect reduced independence in complex daily tasks."),
    "embolia":      ("History of stroke", "is a significant vascular risk factor for vascular dementia."),
    "diabetes":     ("Diabetes", "is associated with accelerated cognitive decline and Alzheimer's risk."),
    "hipertension": ("Hypertension", "if uncontrolled, increases risk of cerebrovascular damage."),
    "ejer_3_por_sem": ("Regular exercise", "is protective — it reduces dementia risk by ~30%."),
    "cruci_rompe":  ("Cognitive stimulation (puzzles)", "builds cognitive reserve against dementia."),
    "comu_telef_comp": ("Technology use", "is associated with higher cognitive engagement and reserve."),
    "bmi_imp":      ("BMI", "— both obesity and underweight are associated with elevated dementia risk."),
}



class NarrativeSHAPEngine:
    """
    Computes per-patient TreeSHAP values and converts them to
    clinician-readable narrative sentences + an optional technical waterfall.

    Parameters
    ----------
    model        : Trained LightGBM classifier (or any tree model).
    feature_names: Ordered list of feature column names.
    train_df     : Training split (used to compute training medians and
                   90th-pct SHAP spread for adverb calibration).
    """

    def __init__(self, model, feature_names: List[str], train_df: pd.DataFrame):
        self.model = model
        self.feature_names = feature_names

        # Build TreeSHAP explainer (cached at startup — milliseconds per patient)
        self.explainer = shap.TreeExplainer(model)
        ev = self.explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            self.base_value = float(ev[1]) if len(ev) > 1 else float(ev[0])
        else:
            self.base_value = float(ev)

        # Training medians for unknown imputation
        X_tr = train_df[[f for f in feature_names if f in train_df.columns]]
        self.training_medians: Dict[str, float] = X_tr.median().to_dict()

        # 90th-percentile SHAP spread (calibrate adverbs once)
        sample = train_df.sample(min(500, len(train_df)), random_state=42)
        X_samp = sample[[f for f in feature_names if f in sample.columns]]
        sv = self._raw_shap(X_samp)
        self.spread_90 = float(np.percentile(np.abs(sv), 90)) if sv.size else 0.01

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _raw_shap(self, X: pd.DataFrame) -> np.ndarray:
        """Return SHAP values as 2-D array (n_samples, n_features) for class-1."""
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):
            arr = np.array(sv[1]) if len(sv) > 1 else np.array(sv[0])
        else:
            arr = np.array(sv)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        return arr  # shape (n_samples, n_features)

    def _build_feature_row(
        self, patient_dict: Dict[str, Any], known_mask: Dict[str, bool]
    ) -> pd.DataFrame:
        """Fill a single-row DataFrame, imputing unknowns with training median."""
        row = {}
        for f in self.feature_names:
            if f in patient_dict and patient_dict[f] is not None:
                row[f] = patient_dict[f]
            else:
                row[f] = self.training_medians.get(f, 0.0)
        return pd.DataFrame([row])[self.feature_names]

    # ── Public API ───────────────────────────────────────────────────────────

    def explain_patient(
        self,
        patient_df: pd.DataFrame,
        known_mask: Optional[Dict[str, bool]] = None,
        top_n: int = 6,
    ) -> Dict[str, Any]:
        """
        Compute SHAP + narrative for one patient.

        Parameters
        ----------
        patient_df  : Single-row DataFrame with feature values.
        known_mask  : Dict[feature_name -> bool] marking which values were
                      actually supplied (True) vs imputed (False).
                      If None, all features are assumed known.
        top_n       : Max number of narrative sentences to produce.

        Returns
        -------
        {
          base_value, risk_log_odds,
          shap_items: [{feature, label, value, shap, direction, is_unknown}],
          sentences:  [str],          # narrative lines (top_n)
          summary:    str,            # closing paragraph
          technical:  {waterfall data for "show technical view"}
        }
        """
        if known_mask is None:
            known_mask = {f: True for f in self.feature_names}

        X = patient_df[[f for f in self.feature_names if f in patient_df.columns]]
        sv = self._raw_shap(X)[0]  # 1-D, one per feature

        risk_log_odds = self.base_value + float(sv.sum())

        items = []
        for f, s in zip(self.feature_names, sv):
            val = float(X.iloc[0][f]) if f in X.columns else self.training_medians.get(f, 0.0)
            items.append({
                "feature":    f,
                "label":      FEATURE_CLINICAL_LABELS.get(f, f),
                "value":      val,
                "shap":       float(s),
                "direction":  "increases" if s > 0 else "decreases",
                "is_unknown": not known_mask.get(f, True),
                "abs_shap":   abs(float(s)),
            })

        # Sort by |SHAP| descending
        items.sort(key=lambda x: x["abs_shap"], reverse=True)

        # Build narrative sentences
        sentences: List[str] = []
        for item in items:
            if len(sentences) >= top_n:
                break
            sent = _render_sentence(
                item["feature"], item["value"], item["shap"],
                self.spread_90, item["is_unknown"]
            )
            if sent:
                sentences.append(sent)

        # Summary paragraph
        risk_items   = [i for i in items[:5] if i["shap"] > 0]
        protect_items = [i for i in items[:5] if i["shap"] < 0]
        top_risk     = [i["label"] for i in risk_items[:2]]
        top_protect  = [i["label"] for i in protect_items[:1]]
        summary = _build_summary(top_risk, top_protect, risk_log_odds)

        return {
            "base_value":    self.base_value,
            "risk_log_odds": risk_log_odds,
            "shap_items":    items,
            "sentences":     sentences,
            "summary":       summary,
            "technical": {
                "feature_names": self.feature_names,
                "shap_values":   sv.tolist(),
                "base_value":    self.base_value,
            },
        }

    def explain_patient_df(self, patient_df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Convenience wrapper accepting a DataFrame row directly."""
        return self.explain_patient(patient_df, **kwargs)


def _build_summary(
    top_risk: List[str],
    top_protect: List[str],
    risk_log_odds: float,
) -> str:
    dominance = "risk" if risk_log_odds > 0 else "protective"
    risk_str    = " and ".join(top_risk)    if top_risk    else "no dominant risk factor"
    protect_str = " and ".join(top_protect) if top_protect else "no prominent protective factor"
    return (
        f"Overall, {dominance} factors dominate. "
        f"Key risk drivers: {risk_str}. "
        f"Key protective factor: {protect_str}. "
        "This is a screening estimate — it does not constitute a diagnosis."
    )


# ── Backwards-compatible alias ───────────────────────────────────────────────
# Existing code that imports ClinicianSHAPExplainer still works.
class ClinicianSHAPExplainer(NarrativeSHAPEngine):
    """Legacy alias for NarrativeSHAPEngine (backwards compatible)."""
    def __init__(self, model, feature_names, train_df=None):
        if train_df is None:
            # Minimal init for legacy call sites that don't pass train_df
            import lightgbm as lgb
            self.model = model
            self.feature_names = feature_names
            self.explainer = shap.TreeExplainer(model)
            ev = self.explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                self.base_value = float(ev[1]) if len(ev) > 1 else float(ev[0])
            else:
                self.base_value = float(ev)
            self.training_medians = {}
            self.spread_90 = 0.05
        else:
            super().__init__(model, feature_names, train_df)

    @property
    def expected_value(self):
        return self.base_value

    def _flag_imputed(self, feature_code: str, value: float,
                      original_df: Optional[pd.DataFrame] = None) -> bool:
        """
        Returns True if this value looks like a dataset-imputed default.
        Checks against known imputation sentinels.
        """
        sentinel = IMPUTATION_DEFAULTS.get(feature_code)
        if sentinel is not None and abs(value - sentinel) < 1e-6:
            return True
        # Median-imputed cognitive features (None sentinel) — flag if integer/whole
        if sentinel is None and feature_code in IMPUTATION_DEFAULTS:
            return float(value) == round(float(value))
        return False

    def _clinical_range_note(self, feature_code: str, value: float) -> str:
        """Return a short note about whether value is in normal range."""
        ref = FEATURE_REFERENCE.get(feature_code, {})
        if ref.get("type") == "binary":
            return ""
        lo = ref.get("normal_min")
        hi = ref.get("normal_max")
        unit = ref.get("unit", "")
        if lo is None or hi is None:
            return ""
        if value < lo:
            return f"⚠ Below normal (ref: {lo}–{hi}{unit})"
        if value > hi:
            return f"⚠ Above normal (ref: {lo}–{hi}{unit})"
        return f"✓ Within normal range ({lo}–{hi}{unit})"

    def _format_value(self, feature_code: str, value: float) -> str:
        """Format a feature value for display."""
        ref = FEATURE_REFERENCE.get(feature_code, {})
        unit = ref.get("unit", "")
        if ref.get("type") == "binary":
            pos = ref.get("positive_label", "Yes")
            neg = ref.get("negative_label", "No")
            return pos if value >= 0.5 else neg
        if unit in ("/8", "/3", "/5", "/2", "/60", "/4"):
            return f"{value:.1f}{unit}"
        if unit == " yrs":
            return f"{int(value)} yrs"
        return f"{value:.2f}"

    def explain_patient(self, patient_df, known_mask=None, top_n=6, *, previous_patient_df=None):
        """Return narrative and clinical views of the same TreeSHAP contributions.

        A DataFrame in the second position is the legacy previous-patient argument.
        An explicit known mask takes precedence over legacy imputation heuristics.
        """
        if isinstance(known_mask, pd.DataFrame):
            if previous_patient_df is not None:
                raise TypeError("Previous patient supplied twice")
            previous_patient_df, known_mask = known_mask, None
        result = super().explain_patient(patient_df, known_mask, top_n)
        explanations = []
        for item in result["shap_items"]:
            f, val = item["feature"], item["value"]
            flagged = item["is_unknown"] if known_mask is not None else self._flag_imputed(f, val)
            explanations.append({
                "feature_code": f,
                "clinical_label": item["label"],
                "legacy_clinical_label": LEGACY_CLINICAL_LABELS.get(f, item["label"]),
                "patient_val": val,
                "display_val": self._format_value(f, val),
                "shap_impact": item["shap"],
                "abs_impact": item["abs_shap"],
                "direction": item["direction"],
                "clinical_direction": "Risk-Increasing" if item["shap"] > 0 else
                                      "Protective" if item["shap"] < 0 else "Neutral",
                "is_imputed": flagged,
                "range_note": self._clinical_range_note(f, val),
                "narrative": _render_sentence(f, val, item["shap"], self.spread_90, flagged) or "",
            })

        # Top-5 splits
        top5_risk       = [e for e in explanations if e["shap_impact"] > 0][:5]
        top5_protective = [e for e in explanations if e["shap_impact"] < 0][:5]
        imputed         = [e for e in explanations if e["is_imputed"]]

        wf_items = sorted(explanations[:12], key=lambda x: x["shap_impact"])

        # Delta analysis vs previous patient
        delta = []
        if previous_patient_df is not None:
            X_prev = previous_patient_df[self.feature_names]
            sv_prev = self._raw_shap(X_prev)[0]
            prev_dict = {f: float(sv_prev[i]) for i, f in enumerate(self.feature_names)}
            for e in explanations[:10]:
                f = e["feature_code"]
                old_shap = prev_dict.get(f, 0.0)
                new_shap = e["shap_impact"]
                diff = new_shap - old_shap
                if abs(diff) > 0.005:
                    delta.append({
                        "feature_code":   f,
                        "clinical_label": e["clinical_label"],
                        "old_shap":       old_shap,
                        "new_shap":       new_shap,
                        "delta":          diff,
                        "direction":      "increased risk" if diff > 0 else "decreased risk",
                    })
            delta.sort(key=lambda x: abs(x["delta"]), reverse=True)

        # Plain-English narrative
        top3 = explanations[:3]
        risk_drivers = [e for e in top3 if e["shap_impact"] > 0]
        protectors   = [e for e in top3 if e["shap_impact"] < 0]

        lines = []
        if risk_drivers:
            names = ", ".join(f"**{e['clinical_label']}**" for e in risk_drivers)
            lines.append(f"The primary risk-elevating factors are {names}.")
        if protectors:
            names = ", ".join(f"**{e['clinical_label']}**" for e in protectors)
            lines.append(f"Protective factors include {names}.")
        if imputed:
            names = ", ".join(e["clinical_label"] for e in imputed[:3])
            lines.append(f"⚠ Note: {len(imputed)} feature(s) are flagged for possible imputation ({names}). "
                         "Treat these SHAP contributions with caution.")
        narrative_summary = " ".join(lines) if lines else "No strong individual drivers identified."

        result.update({
            "base_value":        self.expected_value,
            "final_log_odds":    result["risk_log_odds"],
            "patient_features":  patient_df[self.feature_names].iloc[0].to_dict(),
            "top_explanations":  explanations,
            "top5_risk":         top5_risk,
            "top5_protective":   top5_protective,
            "waterfall_data":    wf_items,
            "delta_analysis":    delta,
            "imputed_features":  imputed,
            "narrative_summary": narrative_summary,
        })
        return result


if __name__ == "__main__":
    from src.data.dataset_loader import MHASDatasetLoader
    from src.models.multimodal_model import MultimodalCalibratedModel

    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    mm_model = MultimodalCalibratedModel()
    mm_model.fit(splits["train"], splits["calib"], splits["all_features"])

    exp_engine = ClinicianSHAPExplainer(mm_model.model, splits["all_features"])
    result = exp_engine.explain_patient(splits["test"].iloc[[0]])

    print(f"Base log-odds:  {result['base_value']:.4f}")
    print(f"Final log-odds: {result['final_log_odds']:.4f}")
    print(f"\nTop-5 Risk Drivers:")
    for e in result["top5_risk"]:
        flag = " [IMPUTED]" if e["is_imputed"] else ""
        print(f"  {e['clinical_label']:40s}  val={e['display_val']:8s}  SHAP={e['shap_impact']:+.4f}{flag}")
    print(f"\nTop-5 Protective Factors:")
    for e in result["top5_protective"]:
        print(f"  {e['clinical_label']:40s}  val={e['display_val']:8s}  SHAP={e['shap_impact']:+.4f}")
    print(f"\nImputed features ({len(result['imputed_features'])}):", [e["feature_code"] for e in result["imputed_features"]])
    print(f"\nNarrative: {result['narrative_summary']}")
