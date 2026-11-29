# Six-minute capstone review

Before presenting, launch the isolated review dashboard using the [README instructions](../README.md). Keep the model card and saved Phase 2 JSON open. The dashboard should display **Synthetic inputs and model**.

For both patient examples and Manual Patient Entry, describe the individual score and SHAP waterfall as demonstrations from the synthetic review model. Attribute historical O3 performance only to the saved evaluation reports. The original fitted booster, calibrator and preprocessing state were not recovered, so the dashboard cannot load historical O3 to score an individual patient.

| Time | Show | Explain |
|---|---|---|
| 0:00–0:45 | Project title and data card | The objective is to classify a same-record proxy built from cognition, functioning and self-rated memory. The local header says 5,000 × 35. Earlier project material describes 99,676 × 119. Their relationship is unverified. |
| 0:45–1:35 | Patient Calculator, synthetic case A | Move a recall slider. The model and inputs are synthetic. Read the calibrated score and band. The cognitive-only card is a separate baseline. A slider edit may leave an isotonic score on the same plateau. |
| 1:35–2:25 | Waterfall and case B | The waterfall starts at the model base log-odds. Contributions explain the tree output before isotonic calibration. Select the invalid visual scan case and show the withheld assessment. No score or explanation is displayed for it. |
| 2:25–3:35 | Calibration Inspector, then Phase 2 table in the model card | The dashboard curve and table read historical held-out aggregates. The Phase 2 table uses shared training folds. Compare isotonic Brier of 0.07339 for O3 with 0.10466 for O2. The saved Phase 1 selection report identifies isotonic as the winner by mean validation Brier score. |
| 3:35–4:40 | Negative Tests and Fairness Auditor | Historical NT-1 was HOLD at 1.34121. Show the unchanged band of 0.8–1.2. The development-data investigation is blocked pending prepared labels. Population Analytics stays unavailable in review mode because it requires cohort rows. |
| 4:40–5:20 | Memory-only section of the model card | Cite the previous held-out finding of 0/59. The two new tests verify the classifier's logic. They provide no new empirical performance estimate. |
| 5:20–6:00 | Temporary SQLite smoke-test result | The backend checks clinician login, assessment save, note editing, history and audit retrieval. The five-tab UI has no login, history, notes or audit controls. Close with the limits on clinical use and the need for original target provenance. |

## Likely panel questions

**Does this forecast Alzheimer's disease?** The measured outcome is a proxy on the current record. Future diagnosis or decline would require a prospective outcome and validation design.

**Which model result is strongest?** In the controlled comparison, O3 had lower mean Brier than O2 with raw and isotonic scores. In the historical evaluation, global ECE passed its KPI, while the fairness gap and AUROC improvement missed theirs. These results have different protocols.

**Why was the education gap observed?** The historical ratio shows a difference in group mean scores. Original prepared labels are missing, so the proposed subgroup analysis cannot establish how prevalence, cognition or functioning vary alongside it. Causal attribution is unsupported.

**What does 0/59 say about the system?** The prior held-out analysis reported missing all 59 positives defined only by poor self-rated memory. This highlights a pathway a global metric can obscure. The review neither repeats the analysis nor estimates performance on a new sample.

**Can we show the actual clinician records or regenerate the labels?** The review uses fabricated cases and temporary SQLite. Recomputing a cohort-relative target on fewer rows could change the outcome. Preserving original labels, label-side scores and row membership is a separate provenance decision.

**What has actually been verified live?** The review path uses the real inference, abstention and SHAP code on a synthetic model. The smoke test exercises Dash's HTTP layout and tab callbacks, calculator outputs and the SQLite backend. Browser appearance and clinical validity are separate from those checks.
