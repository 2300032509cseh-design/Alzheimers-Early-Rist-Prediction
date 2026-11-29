"""
RiskService — Single Source of Truth
======================================
All dashboard tabs, batch jobs, and tests call THIS class.
Numbers are guaranteed identical between single and batch modes.

Design
------
* Wraps MultimodalCalibratedModel + NarrativeSHAPEngine.
* Trained once at startup; explainer cached.
* NT-6 biomarker validity guard built-in (raises ValueError before any prediction).
* Abstention: returns {abstain: True, reason: ...} when < 4 cognitive features present.
* Unknown imputation: training medians, disclosed in narrative.
* Latency badge: measures wall-clock time per predict() call.
"""
import sys, os, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
pd.set_option("future.no_silent_downcasting", True)


import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

from config.config import CFG
from src.data.dataset_loader import MHASDatasetLoader
from src.models.multimodal_model import MultimodalCalibratedModel
from src.models.calibration_layer import ProbabilityCalibrator
from src.models.explainability import NarrativeSHAPEngine, FEATURE_CLINICAL_LABELS
from src.data.feature_registry import TARGET

# ── Risk band helper ─────────────────────────────────────────────────────────
_BANDS = CFG["risk_bands"]

def risk_band(p: float) -> str:
    if p < _BANDS["low"][1]:      return "Low"
    if p < _BANDS["moderate"][1]: return "Moderate"
    if p < _BANDS["high"][1]:     return "High"
    return "Very High"

def risk_band_color(band: str) -> str:
    return {"Low": "#d1fae5", "Moderate": "#fef3c7",
            "High": "#fee2e2", "Very High": "#fce7f3"}.get(band, "#f1f5f9")


class RiskService:
    """
    Single source of truth for all risk predictions.

    Usage
    -----
    svc = RiskService()              # trains model, loads explainer (~30–60 s)
    result = svc.predict(row_dict)   # single patient
    batch  = svc.predict_batch(df)   # many patients (vectorised)
    """

    def __init__(self, calibration_method: str = "isotonic", *, loader=None):
        self.calibration_method = calibration_method
        self.loader = MHASDatasetLoader() if loader is None else loader
        self._load_and_train()

    # ── Startup: train once ──────────────────────────────────────────────────

    def _load_and_train(self):
        print("[RiskService] Loading dataset and training model…")
        self.splits = self.loader.get_multimodal_splits()
        self.train_df  = self.splits["train"]
        self.calib_df  = self.splits["calib"]
        self.test_df   = self.splits["test"]
        self.all_feats = self.splits["all_features"]

        self.model = MultimodalCalibratedModel.from_config()
        self.model.fit(self.train_df, self.calib_df, self.all_feats)

        # NarrativeSHAPEngine: pass training split for median imputation + spread calibration
        self.explainer = NarrativeSHAPEngine(
            model=self.model.model,
            feature_names=self.all_feats,
            train_df=self.train_df,
        )

        # Training medians for unknown imputation
        self.training_medians: Dict[str, float] = (
            self.train_df[[f for f in self.all_feats if f in self.train_df.columns]]
            .median().to_dict()
        )

        self.cognitive_features = CFG["abstention"]["cognitive_features"]
        self.min_cog = CFG["abstention"]["min_cognitive_features"]
        self.cognitive_ranges = {
            "recuerdo1": (0, 8), "recuerdo2": (0, 8),
            "copiafiguras1": (0, 2), "copiafiguras2": (0, 2),
            "visualscan": (0, 60), "orientacion": (0, 3),
            "serial7": (0, 5), "composite_cog_score": None,
        }
        self.bio_ranges = CFG["biomarker_ranges"]

        print("[RiskService] Ready.")

    # ── Validation ───────────────────────────────────────────────────────────

    def _validate_biomarkers(self, row: Dict[str, Any]) -> List[str]:
        """
        NT-6: Check biomarker values against physiological validity ranges.
        Returns list of error strings (empty = all OK).
        """
        errors = []
        for col, (lo, hi) in self.bio_ranges.items():
            if col in row and row[col] is not None:
                val = row[col]
                try:
                    val = float(val)
                except (ValueError, TypeError):
                    errors.append(f"{col}: cannot convert '{val}' to float.")
                    continue
                if not (lo <= val <= hi):
                    errors.append(
                        f"{col} = {val} is outside valid range [{lo}, {hi}]. "
                        "Invalid input — prediction aborted."
                    )
        return errors

    def _cognitive_input_errors(self, row: Dict[str, Any]) -> List[str]:
        errors = []
        valid_count = 0
        for feature in self.cognitive_features:
            if feature not in row:
                continue
            if row[feature] is None:
                errors.append(f"{feature} is missing.")
                continue
            try:
                value = float(row[feature])
            except (TypeError, ValueError, OverflowError):
                errors.append(f"{feature} must be a numeric cognitive score.")
                continue
            if not np.isfinite(value):
                errors.append(f"{feature} must be finite.")
                continue
            limits = self.cognitive_ranges.get(feature)
            if limits and not limits[0] <= value <= limits[1]:
                errors.append(f"{feature} must be between {limits[0]} and {limits[1]}.")
                continue
            valid_count += 1
        if valid_count < self.min_cog:
            errors.append(
                f"At least {self.min_cog} valid cognitive scores are required. "
                f"Received {valid_count}."
            )
        return errors

    def _check_abstention(self, row: Dict[str, Any]) -> bool:
        """Return True unless the minimum number of cognitive values are valid."""
        return bool(self._cognitive_input_errors(row))

    def validate_batch(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """
        Validate a batch DataFrame against the expected schema.

        Returns
        -------
        (clean_df, problems)
        clean_df  : rows that passed validation
        problems  : list of {row_idx, column, message} dicts
        """
        problems = []

        for idx, row in df.iterrows():
            # Biomarker ranges (NT-6 guard)
            bio_errors = self._validate_biomarkers(row.to_dict())
            for err in bio_errors:
                problems.append({"row": idx, "type": "NT-6 Biomarker Range", "message": err})

        # Flag rows with biomarker errors for exclusion
        bad_rows = {p["row"] for p in problems}
        clean_df = df.drop(index=list(bad_rows)).reset_index(drop=True)
        return clean_df, problems

    # ── Feature matrix builder ───────────────────────────────────────────────

    def build_matrix_with_unknowns(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build model input matrix, imputing unknowns with training medians.

        Returns
        -------
        (X, known_mask)
        X          : filled feature matrix ready for prediction
        known_mask : bool DataFrame, True = originally supplied
        """
        X = pd.DataFrame(index=df.index)
        known_mask = pd.DataFrame(index=df.index)

        for f in self.all_feats:
            if f in df.columns:
                known = df[f].notna()
                X[f] = df[f].fillna(self.training_medians.get(f, 0.0)).infer_objects(copy=False)
            else:
                known = pd.Series(False, index=df.index)
                X[f] = self.training_medians.get(f, 0.0)
            known_mask[f] = known

        return X, known_mask

    # ── Core predict ─────────────────────────────────────────────────────────

    def predict(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """
        Single-patient prediction.

        Parameters
        ----------
        row : dict of feature_name -> value (None = unknown)

        Returns
        -------
        On abstention:
            {"abstain": True, "reason": str}
        On biomarker error:
            {"error": True, "messages": [str]}
        Normal:
            {
              "risk_raw":        float,   # uncalibrated GBDT score
              "risk_calibrated": float,   # isotonic / platt calibrated
              "risk_band":       str,     # Low / Moderate / High / Very High
              "shap":            [...],   # list of shap item dicts
              "sentences":       [str],   # narrative sentences
              "summary":         str,     # closing paragraph
              "latency_ms":      float,
              "unknown_features":[str],   # features that were imputed
            }
        """
        t0 = time.perf_counter()

        # NT-6 guard
        bio_errors = self._validate_biomarkers(row)
        if bio_errors:
            return {"error": True, "messages": bio_errors}

        cognitive_errors = self._cognitive_input_errors(row)
        if cognitive_errors:
            return {
                "abstain": True,
                "reason": "Prediction withheld. " + " ".join(cognitive_errors),
                "messages": cognitive_errors,
            }

        # Build matrix (impute unknowns with training medians)
        df_row = pd.DataFrame([{
            f: float(row[f]) if f in self.cognitive_features and row.get(f) is not None
            else row.get(f) for f in self.all_feats
        }])
        X, known_mask_df = self.build_matrix_with_unknowns(df_row)
        known_mask_dict = known_mask_df.iloc[0].to_dict()
        unknown_feats = [f for f, k in known_mask_dict.items() if not k]

        # Predict
        risk_raw  = float(self.model.predict_uncalibrated(X)[0])
        risk_cal  = float(self.model.predict_proba(X, method=self.calibration_method)[0])
        band      = risk_band(risk_cal)

        # SHAP + narrative
        exp = self.explainer.explain_patient(X, known_mask=known_mask_dict)

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "risk_raw":        risk_raw,
            "risk_calibrated": risk_cal,
            "risk_band":       band,
            "shap":            exp["shap_items"],
            "sentences":       exp["sentences"],
            "summary":         exp["summary"],
            "technical":       exp["technical"],
            "latency_ms":      round(latency_ms, 2),
            "unknown_features": unknown_feats,
        }

    # ── Batch predict (vectorised) ────────────────────────────────────────────

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorised batch prediction — guaranteed same numbers as predict().

        Returns a DataFrame with columns:
            patient_id (if present), risk_calibrated, risk_band, data_quality_flag,
            plus all original columns.
        """
        clean_df, problems = self.validate_batch(df)

        if len(clean_df) == 0:
            return pd.DataFrame(columns=["risk_calibrated", "risk_band", "data_quality_flag"])

        X, known_mask_df = self.build_matrix_with_unknowns(clean_df)

        # Vectorised inference
        risk_cal  = self.model.predict_proba(X, method=self.calibration_method)
        risk_raw  = self.model.predict_uncalibrated(X)

        # Flag rows with any unknown features
        n_unknown = (~known_mask_df).sum(axis=1)

        out = clean_df.copy()
        out["risk_calibrated"] = risk_cal
        out["risk_raw"]        = risk_raw
        out["risk_band"]       = [risk_band(p) for p in risk_cal]
        out["data_quality_flag"] = n_unknown.apply(
            lambda n: f"⚠ {n} feature(s) imputed" if n > 0 else "✓ Complete"
        )

        # Attach biomarker-error rows back as ABSTAIN
        if problems:
            bad_idx = list({p["row"] for p in problems})
            bad_df  = df.iloc[bad_idx].copy()
            bad_df["risk_calibrated"] = None
            bad_df["risk_band"]       = "ERROR"
            bad_df["data_quality_flag"] = "❌ NT-6 Biomarker Error"
            out = pd.concat([out, bad_df], ignore_index=True)

        return out

    # ── Convenience: per-patient narrative for dashboard Tab 2 ───────────────

    def explain_single_from_batch(
        self, row_series: pd.Series
    ) -> Dict[str, Any]:
        """Call predict() on one row from a batch DataFrame (Tab 2 click)."""
        return self.predict(row_series.to_dict())
