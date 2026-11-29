# HealthCare Data Analytics — Explainable Early-Risk Prediction for Alzheimer’s and Related Dementias

This research capstone asks how well cognitive and multimodal models reproduce a same-record dementia-risk proxy, how their scores calibrate, and where subgroup performance needs investigation. The proxy combines cognition, daily functioning and self-rated memory measured on the same record. Predicting future Alzheimer's disease would require longitudinal outcome validation. The prototype has no clinical diagnostic or treatment use.

## Run the isolated review dashboard

From the repository root on Windows with Python 3.10, use the existing project environment or create one with these PowerShell commands.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -X utf8 -m src.dashboard.app --review
```

Open http://127.0.0.1:8050/ and check the **Synthetic inputs and model** badge. Case A exercises assessment and explanation. Case B deliberately has an invalid visual scan. The calculator fits LightGBM and isotonic calibration on fabricated examples. Its patient scores and SHAP charts demonstrate that synthetic model. The historical O3 fit is unavailable for individual scoring. The calibration and negative-test tabs read historical aggregates from `results/evaluation_report.json`. Keep that file and `results/controlled_model_comparison_v1.json` available for the review. Git ignores the results directory. Stop the server with Ctrl+C.

The review command works without the Stata file. Ordinary dashboard startup initializes the cohort loader and runs negative tests. The default `run_all.py` pipeline also runs evaluation and writes reports. Use the explicit review command above for this walkthrough.

## Architecture

Python Dash serves the five-tab UI and routes callbacks. Plotly renders reliability curves and SHAP contributions. The calculator calls RiskService, which validates inputs, fits a LightGBM model and calibrators, and returns the calibrated score and a TreeSHAP explanation of the underlying tree model. A separate SQLite module supports clinician authentication, assessment history, notes and audit events. These database features can be demonstrated through the isolated test below. The current five-tab UI exposes the calculator and report views.

## Five-phase workflow

| Phase | Review evidence |
|---|---|
| 1. Calibration selection | Five stratified training folds compare raw, Platt and isotonic scores by mean validation Brier. The saved local selection report records isotonic as the winner. |
| 2. Controlled O2/O3 comparison | A saved report compares cognitive-only and multimodal models with the same configuration and folds. Isotonic O3 mean AUROC was 0.84402 and Brier was 0.07339. |
| 3. Education disparity | Implementation and synthetic tests are available. Original prepared training/calibration labels are unavailable, blocking empirical results. |
| 4. Memory-only pathway | Two synthetic tests cover exclusive grouping, boundaries and proxy agreement. The previously reported held-out finding was 0 detections among 59 memory-only positives. Phase 4 did not repeat that analysis. |
| 5. Review readiness | Synthetic dashboard, historical report display, temporary SQLite checks and a timed walkthrough. |

Use the [six-minute walkthrough](docs/REVIEW_WALKTHROUGH.md), [model card](docs/MODEL_CARD.md) and [data card](docs/DATA_CARD.md) for the presentation. The [original charter](docs/D1_Problem_Charter_and_Architecture.md) records the project title and design objectives.

## Focused review checks

```powershell
.\.venv\Scripts\python -X utf8 -B -m pytest -q -p no:cacheprovider tests/test_review_demo.py tests/test_education_disparity.py tests/test_memory_only_pathway.py tests/test_evaluation_report.py::test_latency_uses_empirical_percentile
```

This selection isolates the dashboard, uses a temporary SQLite file, and exercises the Phase 3 and 4 logic on synthetic records. Other repository tests include fixtures that invoke full-cohort preprocessing.
