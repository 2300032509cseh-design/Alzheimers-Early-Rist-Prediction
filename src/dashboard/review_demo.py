"""Deterministic fabricated inputs for exercising the dashboard UI."""

import numpy as np
import pandas as pd


class SyntheticReviewLoader:
    def get_multimodal_splits(self):
        rng = np.random.default_rng(42)
        limits = {"recuerdo1": 8, "recuerdo2": 8, "orientacion": 3, "serial7": 5,
                  "visualscan": 60, "edad": 40, "educacion": 20, "n_sint_depr": 9}
        cognitive = list(limits)[:5]

        def sample(n):
            frame = pd.DataFrame({key: rng.integers(0, hi + 1, n) for key, hi in limits.items()})
            frame["edad"] += 50
            # Artificial training signal for UI testing only.
            frame["dementia_risk"] = (frame.recuerdo2 + rng.normal(0, 2, n) < 4).astype(int)
            return frame

        train, calibration, examples = sample(320), sample(120), sample(2)
        examples.loc[1, "visualscan"] = -1  # deliberate abstention case
        return {"train": train, "calib": calibration, "test": examples,
                "all_features": list(limits), "feature_domains": {"cognitive": cognitive}}
