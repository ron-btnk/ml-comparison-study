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
| 19 | Practicals page (`python run.py practicals`): the trained models also run in the browser. Each keeps its study settings and is trained once on a fixed train part. For markets, windows ending before a cut-off date (2019-06-06) are used for training and only later dates count as a test; the extra tickers there are not part of the study. | A static web page cannot run Python. `node tests/test_practicals.js` checks that the browser gives Python's answers. The page's scoreboards illustrate one split and are not part of the pre-registered results. |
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

### 2026-11-24: fact-check check 5, "who is ahead" (changes the fact-check pass rates)

- **What was seen.** A report written by the trained transformer said "the random
  baseline held off the decision tree model, 0.494 to 0.524" when the decision
  tree was ahead. It passed checks 1-4: right names, right numbers, right verdict
  phrase, but the wrong story.
- **Change.** `src/llm/check.py` check 5 rejects any sentence built from the wrong
  direction's comparison templates, a comparison with the two scores swapped,
  and a "best model" or "baseline" sentence carrying the other one's score.
  It accepts all 3,000 correct generator reports in the test (no false alarms).
- **Effect.** Fact-check pass rates from earlier `llm-eval` runs were measured with
  the weaker check and are too high. Re-run `python run.py llm-eval` for current figures.

## Additions outside the plan (exploratory)

### 2026-11-24: ping pong models that learn from their own games

- **Why.** The user asked for the interactive part to become part of the experiment,
  with the models training on their own games and improving over time.
- **Not pre-registered.** README.md does not mention this, and it is reported
  separately from the main comparison. Its results are exploratory.
- **Design (fixed before the first full run).** Labels come from hindsight: every
  decision moment is labelled with where the ball actually reached that player's
  edge (up/down/stay, with the expert's dead zone of 0.05). No expert labels are used.
  Generation 0 = 300 moments from random play. Each generation = 24 games (12 vs the
  Expert, 12 against itself), then retraining on its own experience,
  with the settings each model chose in the study. Test = 16 fixed games against
  the Expert, 20 s each, identical serves and sensor noise every time; the metric
  is the return rate (balls returned / balls that reached the model's edge).
  Matches the user plays in the window against a learning model are added to that
  model's experience (logged with source "you", not tested).
- **References**, measured with the same test: Random Rick, the Expert, and each
  model as trained in the study on 4,000 expert-labelled simulated moments.
- **Files.** Progress is in `models/learning/` (not in git). Each session writes
  `results/learning_<date>.csv` and a chart, never overwritten.
- **Change during the first full run (2026-11-24).** The first run kept the newest
  12,000 moments, but one generation records about 19,000, so every generation
  replaced the whole memory and a model only knew its latest games. Stopped after
  generation 1 and restarted from scratch with: a random 4,000 of each generation's
  moments are kept, memory 20,000 (about 5 generations). This fixes the memory, not
  a result; the stopped run's numbers were deleted with its folder, but are quoted here:
  generation 0 (300 random-play moments) returned more balls than the study's
  expert-taught models for logistic regression (42% vs 29%), KNN (75% vs 65%) and the
  decision tree (54% vs 36%). The study's simulated moments evidently differ from real
  game situations (distribution shift); this is worth a closer look.

### 2026-11-24: tic tac toe practical, and RonGPT chat as a real language model

- **Why.** The user asked for tic tac toe on the Practicals page, and for RonGPT to be "actually a
  small scale LLM" that understands words and gives a different answer every time. Until now the
  Ask RonGPT page returned the matching knowledge card word for word.
- **Not pre-registered.** Neither is in README.md; both are exploratory additions and change no result.
- **Tic tac toe.** Uses the study's own task and data: the models are trained (with the settings
  they chose in the study) on the train part of the UCI endgame boards, "has x won?". In the
  browser they also rate half-finished boards to choose a move, which they were never trained for;
  the page says so. Only finished boards are used to grade them.
- **RonGPT chat (src/llm/chat.py).** A second decoder-only transformer (same code as the report
  writer), trained from scratch on (question, card, answer) examples generated from the knowledge
  cards: many question phrasings (lower case, occasional typos), answers that open according to the
  kind of question, retell the card's sentences (sometimes a subset, sometimes with contractions)
  and copy every number digit by digit. Small talk and off-topic questions are included.
- **Facts stay outside the model.** The search (unchanged) chooses the card; the model reads it and
  writes. Rule kept from the project: every answer is fact-checked (no number or model/dataset name
  that is not on the card, and the answer must use the card), up to 3 attempts, otherwise the card
  itself is shown. The check is identical in Python and JavaScript (tests/test_chat.js, test_chat.py).
- **Known limit.** The model only saw the cards that existed when it was trained. After
  `python run.py knowledge` it should be retrained (`python run.py chat`); until then a new word on
  a card becomes <unk>, which fails the check and falls back to the card.

### 2026-11-25: live study page, Expert removed as a player, RonGPT chat retrained

- **Live study (docs/run.html, not pre-registered, exploratory).** The classification datasets are
  re-run in the browser with the study's grids, seeds, budget, folds and test share (read from
  config.yaml by `python run.py live`). The six methods are reimplemented from scratch in
  JavaScript (Newton's method for logistic regression, brute-force KNN, CART with cost-complexity
  pruning, bootstrap forests, second-order boosting on 64 value bins, SMO as in libsvm). Splits are
  stratified like Python's but drawn by another random generator, so results are comparable within
  the spread, not identical. Regression and market datasets are not included. Its numbers never
  replace the Python results.
- **Expert removed as a player** in the ping pong game (browser, window and demo) at the user's
  request. Its rule still defines "the right move" for decision accuracy, and the learning
  experiment still tests against it, because that test was fixed before its first full run.
- **RonGPT chat retrained.** The first model's vocabulary lacked the space-marked form of the first
  word of every answer, so every answer began with <unk> and failed the fact-check (18 of 60
  passed). Fixed in src/llm/chat.py; the model was made smaller (128 wide) so more training steps
  fit in the time limit on this laptop.

### 2026-11-25 (later): The Program, and a stricter RonGPT fact-check

- **The Program.** At the user's request the Expert is back as a player, shown everywhere as
  "The Program" (internal key still `expert`, so the learning experiment is unchanged). The
  Practicals pages explain that it is hand-written rules, not machine learning: the older way of
  making game AI, often better for games with exact rules, but perfect and so not much fun to play.
  In tic tac toe the perfect minimax player is renamed The Program as well.
- **RonGPT chat, code.** (1) No-repeat 3-gram blocking while sampling (Python and browser).
  (2) A fifth fact-check rule: at least 80% of an answer's three-piece phrases must come from the
  card or from RonGPT's fixed phrases (two "join" phrases per sentence allowed). The old rules let
  fluent-looking nonsense stitched from real fragments pass. All generated training answers pass it.
  (3) Training saves a resumable state (`python run.py chat --resume`).
- **RonGPT chat, model.** The retraining run was stopped by the system at low memory. The exported
  model is its best checkpoint (step 500 of 4,000, validation loss 0.57): small talk and short
  cards work, long cards often fall back to the card text. It needs a full run to improve.


## 2026-11-25 (evening): RonGPT learns basic English

- **What:** new `src/llm/english.py`: about 900 A2-level words (all get their own token), families of words that mean the same ("best" = "strongest" = "number one"), everyday wrappers ("sorry, quick question: ..."), everyday-life questions it must refuse, and more small talk (confused, "what can you do", "are you a robot", rude).
- **Why:** questions were built from ~40 templates, so everyday wordings reached the model as `<unk>`. A model only understands words it has seen used in context; this gives it that context.
- **Search page:** wrapper words are ignored and the plain-English families are read in `docs/rongpt.js`, so "how come you used seeds?" finds the same card as "why seeds?".
- **Cost:** about 15,000 training examples instead of ~9,000; the model must be retrained (`python run.py chat`) for the change to show on the page.

## 2026-11-29: Report-writing model removed; Start.bat and a Control panel

- **Removed (user's request):** the transformer that wrote the dashboard reports (`llm-data`, `llm-train`,
  `llm-eval`, `llm-sample`, `src/llm/generator|tokenizer|evaluate|check.py`, `docs/LLM.md`,
  `demos/rongpt_write.py`, the RonGPT tab in Practicals, the token-by-token section of How it works).
  Dashboard reports are the number-verified templates, which were already the fallback, so no reported
  number changes. RonGPT chat (Ask RonGPT) stays.
- **Added:** `Start.bat`, `app.py` and `docs/control.html`. The app serves the website on this computer
  only, and the Control panel runs a fixed list of `run.py` steps with buttons. Methodology unchanged.

## 2026-11-29 (later): One dark theme; Streamlit app dropped

- Every page now uses the dark "instrument console" look of the live run; charts and method pictures
  are redrawn dark. Presentation only.
- The Streamlit app was removed: it could not show the live, animated model views the website already
  has. The shareable version is the website in docs/ on GitHub Pages.

## 2026-11-29 (evening): Three looks, one per kind of page

- Reading pages (results, how it works, Ask RonGPT): a light "lab notebook", serif text, rules instead of
  boxes; charts and method pictures redrawn to match. Pages where something runs (control panel,
  practicals, live run): the dark console. The two game practicals: the console with a brighter scoreboard.
  Presentation only.

## 2026-11-30: Ask RonGPT answers only listed questions

- The free-text box is gone. The page lists every question RonGPT can answer (built from the knowledge
  cards, so each has a verified record), grouped by topic, and the visitor taps one. Twelve new cards
  describe how the project was built. The search engine stays (tests, demos) and was improved:
  typo correction, everyday words, two overview cards.
- Training data for RonGPT chat widened (more phrasings, texting style, 60 examples per card). The full
  retraining run was stopped by Windows at low memory; the previous model is still the one published.
