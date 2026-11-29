# Phase 6B recovery status

**Closed 2026-11-29.** The historical fitted O3 model could not be recovered from the inspected local evidence. The saved reports support the historical aggregate results. They contain insufficient information to reproduce an individual prediction.

## Evidence retained

| Local artifact | Evidence |
|---|---|
| [Calibration selection](../results/calibration_selection.json) | Isotonic had the lowest mean validation Brier score. |
| [Controlled comparison](../results/controlled_model_comparison_v1.json) | O3 configuration and 51-feature count. |
| [Evaluation report](../results/evaluation_report.json) | Historical aggregate metrics and reliability summaries. |
| Downloaded project ZIP | Contains an older evaluation report matching the extracted copy. Its directory lists no fitted model export. |

## Missing inference artifacts

- The fitted 51-feature LightGBM booster and the fitted isotonic calibrator or its threshold arrays.
- Training-derived cognitive age-bin medians, fallback medians, composite reference means and standard deviations, and processed-feature medians.
- A historical ordered feature manifest tied to the fitted booster, historical SHAP reference statistics (including `spread_90`), and a model export manifest.

## Search scope

The read-only search covered hidden and ignored project files, local Git history and objects (including the stash and unreachable objects), artifact-generation scripts, and accessible local backups and alternate copies. Disconnected storage, other machines and cloud version history remain unverified. No retraining was performed.
