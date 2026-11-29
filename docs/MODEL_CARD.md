# Model card · Explainable early-risk research prototype

The engineering objective is calibrated, explainable classification of a same-record cognitive and functional proxy. The historical research model estimated agreement with this operational label. The review calculator displays a percentage for a fabricated outcome. The project has no prospective Alzheimer's endpoint, clinical diagnosis validation or established clinical deployment role. Use the system for research and education only.

## Model and calibration

O2 uses cognitive features. O3 adds demographic, clinical, behavioral and expanded predictors. Phase 2 used a shared LightGBM configuration across both feature sets. Isotonic calibration maps the tree score to a calibrated score. TreeSHAP explains contributions to the underlying model's log-odds. The calibrated percentage is a separate output.

Phase 1 compares raw scores, Platt scaling and isotonic calibration with five stratified training folds, seed 42. Within each development fold, 15% of rows fit the calibrators. The selection criterion is the lowest mean Brier score on separate validation folds. The saved selection report identifies isotonic as the winner. It records validation scores and the method choice. Reapplying that calibration to an individual prediction requires the fitted threshold arrays, which were not recovered. [Calibration selection report](../results/calibration_selection.json)

## Model-artifact availability and individual prediction reproducibility

Historical evaluation metrics remain available in the saved reports. The local recovery search found no verified copy of the fitted 51-feature O3 booster, its fitted calibrator or its training-derived preprocessing state. The available evidence cannot reproduce exact historical patient scores or SHAP explanations. Phase 6B performed no retraining and produced no replacement model. [Recovery status](PHASE_6B_RECOVERY_STATUS.md)

## Controlled training-fold results

| Feature set | Calibration | Mean AUROC | Mean ECE | Mean Brier |
|---|---|---:|---:|---:|
| O2 · 8 features | Raw | 0.83089 | 0.04129 | 0.10435 |
| O2 · 8 features | Isotonic | 0.82567 | 0.03364 | 0.10466 |
| O3 · 51 features | Raw | 0.84653 | 0.02535 | 0.07363 |
| O3 · 51 features | Isotonic | 0.84402 | 0.02248 | 0.07339 |

Each of five folds used 2,380 fitting, 420 calibration and 700 validation rows. The separate 750-row calibration partition was used for final calibrator fitting. O3 had lower mean Brier than O2 in both comparisons. Isotonic reduced mean ECE for both, while O2 Brier increased slightly. These are descriptive fold means. The source includes per-fold values and sample standard deviations. [Saved Phase 2 comparison](../results/controlled_model_comparison_v1.json)

## Historical held-out evaluation

The saved historical report gives isotonic AUROC 0.84757, ECE 0.00435 and Brier 0.07130. It records HOLD for the AUROC improvement, largest fairness gap and relative latency KPIs, PASS for ECE and worst sex-subgroup AUROC, and UNAVAILABLE for SHAP fidelity. The largest TPR or FPR gap across the audited groups was 0.14794 against a 0.05 tolerance. Historical NT-1 recorded a low/high education mean-score ratio of 1.34121, outside the inclusive 0.8–1.2 range. These figures come from a different evaluation than the controlled training-fold comparison. [Historical aggregate report](../results/evaluation_report.json)

### Phase 3 education disparity investigation

The empirical investigation is blocked because the repository lacks the original prepared
`dementia_risk` proxy labels for the training and calibration rows. The implementation
passed two synthetic tests. Empirical subgroup metrics and an NT-1 verdict remain unavailable.

The pending verdict refers to the new development-partition investigation. The historical HOLD remains on record. Neither a causal explanation nor a remediation has been established.

### Phase 4 memory-only pathway

A previous held-out investigation, as reported by the project team, detected **0 of 59** memory-only proxy positives. This is a historical subgroup finding with a specific denominator. Phase 4 did not rerun it or estimate a detection rate on another cohort. Its two synthetic tests cover 12 boundary and missing-input cases, agreement with the original proxy expression, and rejection of a predictor composite used in place of a missing label-side score. [Pathway classifier](../src/evaluation/memory_only_pathway.py)

## Interpretation limits

The label and several predictors share cognitive and functional inputs. The full cohort defines the label reference, and the split is by record. Clinical progression, participant-level independence and generalization beyond this extract remain unverified. The local Stata header and earlier project reports give different dimensions. Fairness and memory-only failures matter even when global calibration is close. Synthetic UI scores and explanations demonstrate software behavior only. [Data card](DATA_CARD.md)
