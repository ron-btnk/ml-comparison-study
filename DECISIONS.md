# Decisions log

The README holds the plan and its fixed rules. This file records every judgment
call made while building the study that the README does not settle, and every
change made after seeing a result, with the reason. Nothing here changes a
README rule.

## Choices the plan left open

| # | Decision | Why |
|---|----------|-----|
| 1 | "Same as yesterday" is reported as **n/a** on datasets with no time order (medical, spam, house prices, tic-tac-toe, ping pong). | A table of patients has no "yesterday". Using the previous row would measure how the file happens to be sorted, not anything real. |
| 2 | "Linear regression" is Ridge regression with the penalty strength tuned; the smallest value (1e-6) is ordinary least squares in practice. | Plain linear regression has nothing to tune, so it could not receive the same tuning budget as the others. |
| 3 | "Random guess" is a fair coin over the classes (classification) or a randomly drawn training value (regression). | The most literal reading of "random guess". |
| 4 | Features are scaled for KNN, SVM, logistic and linear regression; not for tree models. The SVM's regression target is also standardised. | Distances and penalties depend on units; tree splits do not. |
| 5 | House prices use a fixed random subset of 4,000 of the 20,640 rows (`max_rows` in config.yaml). | The SVM would need hours on the full table. Every model gets the same rows. |
| 6 | Bike share uses the walk-forward split, and models receive yesterday's and last week's count as features. | It is a forecasting task, so shuffling days would let models peek at neighbouring days. The lag features give the models the same information the "same as yesterday" baseline uses. |
| 7 | Gradient boosting is XGBoost. | The plan allowed XGBoost or LightGBM; XGBoost behaves better on the small medical tables. |

## Changes made after seeing a result

### 2026-11-11: medical tuning metric changed from ROC-AUC to F1

- **What was seen.** First full medical run (`results/medical_20261111_095603.csv`,
  kept). On heart disease, SVM recall was 0.329 +/- 0.450 and logistic regression
  0.579 +/- 0.376, although both had ROC-AUC above 0.9. In 3 of 5 seeds the SVM
  found **zero** sick patients.
- **Cause.** The search optimised ROC-AUC, which only measures how well patients
  are *ranked*. It picked extremely regularised settings (for example SVM C = 0.01)
  that rank well but put everyone on the "healthy" side of the decision line.
  This is a flaw in the tuning setup, not a property of the models.
- **Change.** `tune_on: f1` for the medical domain. F1 depends on the actual
  yes/no predictions, so such settings are no longer chosen. Reported metrics
  (recall, ROC-AUC) are unchanged, as are the models, grids, budget, seeds and splits.
- **Caveat.** This change was made after looking at test results, which is exactly
  what a pre-written plan is meant to limit. It is recorded here so a reader can
  judge it, and the original results file is kept for comparison.
