# ML Comparison Study

Which machine-learning method works best, and can the difference be trusted? Seven classical methods
(linear and logistic regression, KNN, SVM, decision tree, random forest, gradient boosting) compared under
one protocol that was fixed before any result existed.

**Live site:** https://ron-btnk-ml-study.netlify.app

## Findings so far

- The methods do differ: a Friedman test over the 6 finished datasets gives p = 0.011. SVM has the best
  average rank (1.83), the decision tree the worst (5.50).
- On all 6 datasets the best model beats the best simple baseline, and the win survives a corrected
  significance test.
- Medical and game results are complete. Day-to-day and market runs are pending (they take hours on a
  laptop); their protocol is already fixed.

## What is in it

| Part | What it shows |
|---|---|
| Study pipeline (`run.py`, `mlstudy/`) | Same tuning budget for every method (20 settings, 5-fold CV), 5 seeds, walk-forward splits for time series, trading costs, leakage checks, Friedman and Nemenyi tests |
| Practicals (`docs/practicals`) | The trained models exported from Python and re-run in the browser, tested to give identical answers |
| Live run (`docs/run`) | Six classifiers re-implemented from scratch in JavaScript, training in parallel Web Workers |
| RonGPT (`src/llm`) | A small transformer written and trained from scratch in PyTorch, answering fact-checked questions about the study |

Built with Python, scikit-learn, XGBoost, pandas, SciPy, PyTorch, JavaScript and pytest.
To run it: double-click `Start.bat` (Windows), or see the setup section further down.

---

## The original plan (unchanged)

Plan written 10.11.2026, before any code or results.

What this is

I’m testing which machine learning method works best for different kinds of problems. Seven methods are compared across medical diagnosis, markets (short and long term), everyday predictions, and games like tic tac toe and ping pong (both strategy and mechanics). A simple LLM will power a dashboard that writes plain-English reports on how each model is doing, and can generate a larger report on request.

Methods compared
Linear regression (predicts numbers only)
Logistic regression (predicts classes only)
K-nearest neighbours (KNN)
Support vector machine (SVM)
Decision tree
Random forest
Gradient boosting

Each method only takes part in the tasks it can handle.

Baselines

Every method is compared against simple baselines: always guess the majority class (or “up”), guess the same as yesterday, and a random guess. A model that can’t beat these hasn’t learned anything.

Domains
Domain	Tasks	Main metrics
Medical diagnosis	Heart disease, breast cancer, diabetes	Recall, ROC-AUC
Markets (short term)	Next-day direction, 3 stocks and 3 forex pairs	Accuracy vs baseline, after costs
Markets (long term)	3 to 12 month direction, same assets	Same, using non-overlapping windows
Day-to-day	House prices, bike demand, spam detection	RMSE, F1
Games	Tic tac toe, ping pong (strategy and mechanics)	Accuracy, prediction error
Rules (fixed before running anything)
Every method gets the same tuning budget, using cross-validation.
Results are repeated across several random seeds and reported with error bars.
Market data uses walk-forward splits only. No shuffling, so the future never leaks into the past.
Trading costs are included in all market results.
Differences between methods are only called real after a statistical test (Friedman test plus a post-hoc test).
Suspiciously good market results are checked for data leakage first.
If nothing beats the baselines in markets, that gets reported as the result.
Planned dashboard

A static website with a leaderboard per domain, baselines shown next to every result, and weekly reports written by a simple LLM. The LLM only receives statistics I’ve already calculated, never raw data, and the code checks that its output matches those numbers.

Status
 Plan written (10.11.2026)
 Project setup
 Medical datasets
 Day-to-day and games
 Markets
 Statistics and charts
 Dashboard
Disclaimer

This is a learning and research project. Nothing here is medical or financial advice, and no real money is involved.

---

Everything below was added while building the project. The plan above is unchanged.

## SETUP (Windows, PowerShell)

You need Python 3.11 or newer (`python --version`). Open PowerShell in the project folder, then:

```powershell
# 1. Create a private Python environment for this project (once)
python -m venv .venv

# 2. Activate it (every time you open a new PowerShell window)
.\.venv\Scripts\Activate.ps1

# 3. Install the libraries (once; takes a few minutes)
pip install -r requirements.txt

# 4. Check that everything works (under a minute)
pytest -q

# 5. Run a fast smoke test of one domain, then look at the result table
python run.py medical --quick
```

If step 2 says scripts are disabled, run this once in the same window and try again:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

The very first time Python loads the freshly installed libraries it can take several minutes
with no output (Windows scans the new files). Later runs start in seconds.

## Commands

| Command | What it does |
|---|---|
| `python run.py list` | Show the configured models, baselines, seeds and datasets |
| `python run.py medical` | Run one domain (`medical`, `daytoday`, `games`, `markets_short`, `markets_long`) |
| `python run.py all` | Run every domain. Takes hours; results are saved domain by domain |
| `python run.py <domain> --quick` | Small-budget smoke test. Never used for reporting |
| `python run.py leakage` | Data-leakage checks on the market datasets |
| `python run.py stats` | Friedman and post-hoc tests, saved as `results/stats_<time>.json` |
| `python run.py charts` | Charts with error bars in `docs/charts/` |
| `python run.py methods` | A picture of how each method works in `docs/methods/` |
| `python run.py dashboard` | Write the verified report and the website data in `docs/` |
| `python run.py finish` | `stats`, `charts`, `methods`, `leakage` and `dashboard` in one go |
| `pytest -q` | Quick tests |

Then open `docs/index.html` in a browser.

## Where things are

| Path | Contents |
|---|---|
| `config.yaml` | Every setting: datasets, tickers, models, metrics, seeds, tuning budget |
| `run.py` | The single entry point |
| `mlstudy/methods/` | One file per method: explanation, the `MODEL` definition, a `visualise()` picture |
| `mlstudy/loaders/` | One small loader per dataset, all returning the same `Dataset` format |
| `mlstudy/evaluate.py` | The shared evaluation loop used by every model on every dataset |
| `mlstudy/splits.py`, `baselines.py`, `metrics.py` | Train/test splitting, baselines, metrics |
| `mlstudy/leakage.py`, `stats.py`, `charts.py`, `report.py`, `dashboard.py` | Leakage checks, statistics, charts, verified report, website data |
| `src/llm/` | RonGPT, the chat model trained from scratch |
| `data/` | Downloaded datasets (not in git; re-created by the code) |
| `results/` | Timestamped result files. Old files are never overwritten |
| `docs/` | The static dashboard (GitHub Pages serves this folder) |
| `tests/` | Quick tests |
| `HOWTO.md` | The few steps only you can do, with exact commands |
| `DECISIONS.md` | Every judgment call the plan left open, and every change made after seeing a result |

No API keys, accounts or external AI services are used anywhere in this project.