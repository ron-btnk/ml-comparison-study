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
| 8 | SVM training stops after 20,000 solver iterations (`limits.svm_max_iter`). | Measured on daily stock data: four fits with a linear kernel and large C took over 10 minutes; with the cap, about 1 second each, and the already-fast settings are unaffected. Decided before any market result existed. Applies to all domains, so earlier runs are repeated with it. |
| 9 | Long-term market data pools all six tickers per horizon (3, 6, 12 months). | One ticker gives only about 20 non-overlapping 12-month windows in 20 years, too few to train on. Rows are ordered by date and the walk-forward gap is one full period, so pooling adds no leakage (checked by `python run.py leakage`). |
| 10 | Market strategy for the after-cost metric: hold the asset when the model says "up", cash otherwise; a cost is paid on every change of position. | The simplest strategy that turns a direction forecast into a return. No short selling, no leverage, paper only. |
| 11 | Default tickers: AAPL, MSFT, JPM, EURUSD, GBPUSD, USDJPY, from 2004 to 2025. | Large, liquid, long histories. Note the survivorship bias: these stocks are known today to have done well, which makes "always up" a strong baseline for them. |
| 12 | Next-day market data starts in 2016 (long-term data in 2004). | Daily data is the slowest part of the study; ten years (about 2,500 rows per ticker) keeps the full run to a few hours on a laptop. Decided before any full market result existed. |
| 13 | Inside tuning, a hyperparameter setting that cannot run on a small fold (for example KNN with 31 neighbours on 21 rows) scores as failed and is never selected. | Otherwise one impossible setting would crash the whole run on the small long-term market tables. |
| 14 | The language model's input has a three-valued verdict (significant, not significant, baseline ahead) instead of a yes/no flag. | The study really does contain datasets where no model beats the baseline. With only yes/no, a report would have to say "the model beat the baseline, not significantly" even when it lost. |
| 15 | The language model's training scores are drawn from realistic ranges per domain and always agree with the verdict. | Random numbers produced examples such as a model "beating" a baseline with a worse score. The model does not interpret numbers, but its training text should not contradict itself. |
| 16 | A language-model report is shown only if it passes a fact-check of numbers, model and baseline names, and verdict wording; otherwise the template report is shown. | The plan required the number check. Names and verdict were added because a fluent report with the right numbers and the wrong verdict would be worse than no report. |
| 17 | Added a score out of 100 per method (`python run.py score`), next to the Friedman ranking, not instead of it. Per dataset: the share of the gap between the best baseline and a perfect score that the model closes (for errors: the share of the baseline's error it removes). Averaged per domain, then across domains with weights in config.yaml (all 1). | Ranks treat a 0.1% win and a 17% win the same. The score shows how big the wins are; the Friedman test still decides whether a difference is real. Added after some results existed, so it is recorded here. |
| 18 | Ping pong arena (`python run.py arena`) and a playable window (`python run.py play`). Each model plays with the settings it chose in the study, deciding every 40 ms from noisy readings. Ranked by Elo. | A visual second test of the same models. It is not part of the pre-registered results. Commentary comes from templates, because RonGPT was only trained to write result reports. |
| 19 | Practicals page (`python run.py practicals`, docs/practicals.html): the models are exported as numbers and re-run in the browser by docs/practicals/engine.js. Each is trained on a train part with its study settings (75/25 in time order for markets, 80/20 shuffled otherwise; ping pong on the arena's simulated moments). | A static page cannot run Python. `node tests/test_practicals.js` checks the browser's answers against Python's on 120 to 300 rows per model (classes exactly, numbers to 1e-6, or 1e-5 for XGBoost, which adds in 32-bit floats). The page's scoreboard is one split for illustration; it is not part of the pre-registered results. |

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

### 2026-11-23: ping pong bots ask the model once per decision (no effect on results)

- A bot used to call `predict_proba` (for the confidence bars) and then `predict`
  (for the move), so every model did its work twice. The 300-tree random forest
  needed ~94 ms per decision, far too slow for the live window (25 decisions a second).
- Now the move is the most likely class from the one `predict_proba` call. For
  every classifier here that is exactly what `predict` returns, so moves, arena
  matches and results are unchanged. Models without `predict_proba` (SVM) still use `predict`.
- The window also follows the real clock now (it ran at about one fifth of the
  intended speed). This changes only what is shown, not the game rules.
