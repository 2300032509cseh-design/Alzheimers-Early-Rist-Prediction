import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List

# Import canonical feature lists from the registry so that dataset_loader
# and all downstream modules always share the same column names.
from src.data.feature_registry import (
    COGNITIVE, DEMOGRAPHIC, BEHAVIORAL, CLINICAL, BIOLOGICAL,
    FEATURE_REGISTRY, TARGET,
)
from src.data.feature_expansion import expand_features, get_expanded_feature_list

class MHASDatasetLoader:
    """
    Data Ingestion and Harmonization Pipeline for MHAS / NIA PREPARE Challenge Data.
    Processes 99,676 records across 119 variables into multimodal feature domains
    and leakage-resistant partitions.
    """
    def __init__(self, data_path: str = "simpleMHAS.dta"):
        self.data_path = data_path
        # Use canonical lists from feature_registry; biological block added separately
        self.feature_domains = FEATURE_REGISTRY.copy()
        self.feature_domains.pop("biological", None)  # excluded from base splits
        
    def load_raw_data(self) -> pd.DataFrame:
        target_path = self.data_path
        if not os.path.exists(target_path):
            repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", self.data_path))
            if os.path.exists(repo_path):
                target_path = repo_path
            else:
                raise FileNotFoundError(f"Dataset file not found at: {self.data_path} or {repo_path}")
        df = pd.read_stata(target_path)
        return df

    @staticmethod
    def _cognitive_features(data, reference, columns):
        """Fit imputation and score references on reference rows, then transform data."""
        fitted = {}
        for col in columns:
            if col not in data:
                continue
            medians = reference.groupby("age_group", observed=False)[col].median()
            def age_fill(frame):
                return frame[col].where(frame["age_group"].notna()).fillna(
                    frame["age_group"].map(medians).astype(float)
                )
            train_values = age_fill(reference)
            fallback = train_values.median()
            values = age_fill(data).fillna(fallback)
            fitted[col] = (values, train_values.fillna(fallback))
        weights = {"recuerdo1": 1.0, "recuerdo2": 1.5, "orientacion": 1.2, "visualscan": 0.8}
        score = 0.0
        for col, weight in weights.items():
            values, train = fitted[col]
            score += weight * ((values - train.mean()) / (train.std() + 1e-6))
        return {col: values for col, (values, _) in fitted.items()}, score / 4.5

    def preprocess_data(self, df: pd.DataFrame, *, training_positions=None) -> pd.DataFrame:
        """For a standalone cohort, use it as reference. Split callers supply training positions."""
        data = df.copy()

        # Clean binary / categorical variables
        binary_cols = [
            "sexo", "urbano", "cruci_rompe", "lee", "juegos_mesa", "comu_telef_comp",
            "voluntario", "asiste_club", "ejer_3_por_sem", "tabaco", "alcohol",
            "hipertension", "diabetes", "enf_pulm", "artritis", "infarto", "embolia", "cancer"
        ]
        
        for col in binary_cols:
            if col in data.columns:
                if data[col].dtype == 'category' or data[col].dtype == 'object':
                    data[col] = data[col].astype(str).str.extract(r'(\d+)').astype(float)
                    data[col] = (data[col] == 1).astype(float)
                else:
                    data[col] = (data[col] == 1).astype(float)

        # Numeric conversions for cognitive scores
        cog_cols = self.feature_domains["cognitive"]
        for col in cog_cols:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

        # Demographics
        data["edad"] = pd.to_numeric(data["edad"], errors='coerce').fillna(64.0)
        data["educacion"] = pd.to_numeric(data["educacion"], errors='coerce').fillna(4.0)
        if "n_res" in data.columns:
            data["n_res"] = pd.to_numeric(data["n_res"], errors='coerce').fillna(3.0)
        # edo_civil (marital status) and salud (self-rated health) — in registry
        for col in ["edo_civil", "salud"]:
            if col in data.columns:
                values = pd.to_numeric(data[col], errors="coerce")
                reference = values if training_positions is None else values.iloc[training_positions]
                data[col] = values.fillna(3.0 if data[col].dtype == object else reference.median())

        # Impute missing cognitive features with median by age group
        data["age_group"] = pd.cut(data["edad"], bins=[0, 60, 70, 80, 120], labels=["<60", "60-69", "70-79", "80+"])
        reference = data if training_positions is None else data.iloc[training_positions]
        imputed, predictor_score = self._cognitive_features(data, reference, cog_cols)
        # The original research outcome uses a cohort-relative composite. Its separate
        # reference is used only to create labels, never to populate model features.
        if training_positions is None:
            label_score = predictor_score
        else:
            _, label_score = self._cognitive_features(
                data, data, ["recuerdo1", "recuerdo2", "orientacion", "visualscan"]
            )
        for col, values in imputed.items():
            data[col] = values

        # Impute clinical features
        for col in self.feature_domains["clinical"]:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

        data["composite_cog_score"] = predictor_score

        # Target variable: Dementia Risk (1 = High Risk / Impaired, 0 = Normal / Low Risk)
        iadl_abvd = data["n_aivd"] + data["n_abvd"]
        memoria_poor = data["memoria"].astype(str).str.contains("Poor", case=False, na=False)
        
        dementia_risk = (label_score < -0.85) | ((label_score < -0.4) & (iadl_abvd > 0)) | memoria_poor
        data["dementia_risk"] = dementia_risk.astype(int)

        # Subgroup labels for fairness auditing
        data["sex_label"] = np.where(data["sexo"] == 1, "Male", "Female")
        audit_age = pd.to_numeric(df["edad"], errors="coerce")
        data["age_subgroup"] = pd.cut(audit_age.where(audit_age.between(1, 120)),
                                      [0, 60, 70, 80, np.inf], right=False,
                                      labels=["<60", "60-69", "70-79", "80+"])
        data["edu_subgroup"] = np.where(data["educacion"] < 6, "Low Educ (<6 yrs)", "High Educ (>=6 yrs)")
        data.loc[df["sexo"].isna(), "sex_label"] = None
        data.loc[pd.to_numeric(df["educacion"], errors="coerce").isna(), "edu_subgroup"] = None
        data["locality_subgroup"] = np.where(data["urbano"] == 1, "Urban", "Rural")

        return data

    def get_multimodal_splits(
        self,
        seed: int = 42,
        include_biological: bool = False,
        include_expanded: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Returns the original seeded 70/15/15 row split with training-referenced predictors.

        Parameters
        ----------
        seed               : Random seed (fixed at 42 for reproducibility).
        include_biological : If True, add the simulated biological block
                             (apoe_e4_dosage, ptau181, etc.) to all splits.
                             Metrics computed on these splits are tagged
                             as '(biological block: simulated)'.
        """
        df = self.load_raw_data()
        n_total = len(df)
        shuffled_indices = np.random.RandomState(seed).permutation(n_total)
        n_train = int(0.70 * n_total)
        n_calib = int(0.15 * n_total)

        train_idx = shuffled_indices[:n_train]
        calib_idx = shuffled_indices[n_train:n_train + n_calib]
        test_idx  = shuffled_indices[n_train + n_calib:]

        processed_df = self.preprocess_data(df, training_positions=train_idx)
        train_df = processed_df.iloc[train_idx].copy().reset_index(drop=True)
        calib_df = processed_df.iloc[calib_idx].copy().reset_index(drop=True)
        test_df  = processed_df.iloc[test_idx].copy().reset_index(drop=True)

        # Optionally attach simulated biological block
        if include_biological:
            from src.data.biological_features import (
                add_simulated_biological_block, log_transform_biomarkers
            )
            bio_reference = train_df
            train_df = log_transform_biomarkers(add_simulated_biological_block(train_df, seed=42, reference=bio_reference))
            calib_df = log_transform_biomarkers(add_simulated_biological_block(calib_df, seed=43, reference=bio_reference))
            test_df  = log_transform_biomarkers(add_simulated_biological_block(test_df,  seed=44, reference=bio_reference))

        # Optionally apply Tier-1 feature expansion (all real MHAS columns)
        if include_expanded:
            train_df = expand_features(train_df)
            calib_df = expand_features(calib_df)
            test_df  = expand_features(test_df)

        # Build feature list from registry, keeping only columns present in data
        domains_used = ["cognitive", "demographic", "behavioral", "clinical"]
        all_features = []
        for domain in domains_used:
            all_features += [f for f in self.feature_domains.get(domain, []) if f in train_df.columns]

        if include_biological:
            all_features += [f for f in BIOLOGICAL if f in train_df.columns]

        # Add expanded features (deduplicated)
        if include_expanded:
            all_features = get_expanded_feature_list(train_df, all_features)

        return {
            "source_positions": {"train": train_idx, "calib": calib_idx, "test": test_idx},
            "train":          train_df,
            "calib":          calib_df,
            "test":           test_df,
            "feature_domains": self.feature_domains,
            "all_features":   all_features,
            "target":         TARGET,
            "biological_simulated": include_biological,
            "expanded":       include_expanded,
        }

if __name__ == "__main__":
    loader = MHASDatasetLoader()
    splits = loader.get_multimodal_splits()
    print("Dataset loaded successfully!")
    print(f"Train size: {len(splits['train'])}, Calib size: {len(splits['calib'])}, Test size: {len(splits['test'])}")
    print(f"Target prevalence: Train={splits['train']['dementia_risk'].mean():.3f}, Test={splits['test']['dementia_risk'].mean():.3f}")
