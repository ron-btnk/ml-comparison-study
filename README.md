ML Comparison Study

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