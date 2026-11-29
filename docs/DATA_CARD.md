# Data card · MHAS capstone

## Which data are described?

The local `simpleMHAS.dta` header records **5,000 rows × 35 variables**. Earlier project reporting describes **99,676 rows × 119 variables**. The repository does not establish how the local extract maps to the larger reported dataset. Participant counts, wave coverage and prevalence from the larger description should not be attributed to this extract. The saved Phase 2 report records 3,500 training rows and 750 calibration rows.

The project identifies the source as the Mexican Health and Aging Study in the NIA PREPARE context. Inputs include cognitive subtests, age and schooling, functional limitations, clinical history and behavioral variables. The optional biological block is simulated and excluded from the controlled Phase 2 comparison.

## What does a positive label mean?

The proxy describes the same record. The label-side score combines standardized immediate recall, delayed recall, orientation and visual scan with weights 1, 1.5, 1.2 and 0.8, divided by 4.5. The target uses the cohort-relative cognitive reference. The split loader separately derives cognitive predictors with a training reference, so the predictor composite can differ from the label-side score.

A record is positive when any of these criteria holds:

- Label-side score below −0.85.
- Label-side score below −0.4 with a positive sum of IADL and ADL limitation counts.
- Self-rated memory text contains “Poor,” ignoring case.

The loader imputes cognitive inputs using age-group medians and a fallback median. Missing or invalid functional counts contribute zero individually. Missing memory does not trigger the text criterion. The memory-only category requires that neither cognitive/functional criterion holds. A record satisfying both routes belongs to the cognitive/functional group.

## Partition and provenance

The original split uses a NumPy RandomState permutation with seed 42, taking the first 70% for training, the next 15% for calibration, and the remainder for held-out evaluation. This is a row split. Participant-level separation is unverified. Predictors that also enter the proxy, self-report, and the full-cohort label reference limit interpretation of performance and generalization.

The repository inspection found no frozen training/calibration tables, original row-level target vector or persisted split indices. Split sizes and a seed cannot recover the original label-side score. Recomputing it on a subset could change subgroup membership. Phase 3 therefore has no empirical report. Phase 4 verified pathway logic with synthetic inputs. The review dashboard trains and scores on fabricated records and reads historical results only as aggregates.

Education is grouped as fewer than six years versus six or more. Missing education is tracked separately. Differences in proxy scores across education groups warrant investigation alongside age, cognitive scores and functional limitations. They do not establish causes or clinical differences.
