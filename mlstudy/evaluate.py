"""The shared evaluation framework.

Every model on every dataset goes through `evaluate_dataset`:

    for each seed:
        for each train/test split:
            score every baseline on the test part
            for each model:
                tune on the TRAIN part (cross-validated random search)
                score the best setting once on the TEST part

The output is a list of plain rows (dicts), one per metric value, which
results.py saves as a CSV.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.model_selection import RandomizedSearchCV

from .baselines import display_name, get_baseline
from .dataset import Dataset
from .errors import StudyError
from .metrics import get_metric, tuning_scorer
from .models import ModelSpec
from .splits import inner_cv, outer_splits


def _scores_for_auc(fitted, X):
    """Confidence that each row is class 1 (needed by ROC-AUC only)."""
    if hasattr(fitted, "predict_proba"):
        proba = fitted.predict_proba(X)
        return proba[:, 1] if proba.shape[1] == 2 else None
    if hasattr(fitted, "decision_function"):
        # SVMs give a signed distance to the boundary instead of a probability.
        # ROC-AUC only needs the ranking, so that works just as well.
        score = fitted.decision_function(X)
        return score if np.ndim(score) == 1 else None
    return None


def _metric_rows(base: dict, metric_names, y_true, y_pred, y_score, extra) -> list[dict]:
    rows = []
    for name in metric_names:
        value = get_metric(name).fn(y_true, y_pred, y_score, extra)
        rows.append({**base, "metric": name, "value": float(value)})
    return rows


def check_metrics_fit_task(ds: Dataset, settings: dict) -> None:
    for name in list(settings["metrics"]) + [settings["tune_on"]]:
        if get_metric(name).task != ds.task:
            raise StudyError(
                f"Metric '{name}' is a {get_metric(name).task} metric, but '{ds.name}' is a {ds.task} task.",
                f"Fix the metrics of '{ds.name}' in config.yaml.",
            )


def evaluate_dataset(ds: Dataset, models: list[ModelSpec], cfg: dict, settings: dict, log=print) -> list[dict]:
    """Run all baselines and all applicable models on one dataset."""
    check_metrics_fit_task(ds, settings)
    metric_names = settings["metrics"]
    budget = cfg["tuning"]["n_candidates"]
    scorer = tuning_scorer(settings["tune_on"], ds.n_classes)
    playing = [m for m in models if m.supports(ds.task)]
    sitting_out = [m.name for m in models if not m.supports(ds.task)]
    if sitting_out:
        log(f"    (sitting out, cannot do {ds.task}: {', '.join(sitting_out)})")

    rows: list[dict] = []
    for seed in cfg["seeds"]:
        for fold, (tr, te) in enumerate(outer_splits(ds, seed, cfg)):
            X_tr, y_tr = ds.X.iloc[tr], ds.y.iloc[tr].to_numpy()
            X_te, y_te = ds.X.iloc[te], ds.y.iloc[te].to_numpy()
            extra_te = ds.extra.iloc[te] if ds.extra is not None else None
            common = {"dataset": ds.name, "task": ds.task, "seed": seed, "fold": fold,
                      "n_train": len(tr), "n_test": len(te)}

            # ---- baselines: no tuning, nothing learned beyond simple counts ----
            rng = np.random.default_rng(seed * 1000 + fold)
            y_prev_te = ds.y_prev.iloc[te].to_numpy() if ds.y_prev is not None else None
            for bname in cfg["baselines"]:
                out = get_baseline(bname)(y_tr, len(te), y_prev_te, rng, ds)
                base = {**common, "model": display_name(bname, ds), "kind": "baseline",
                        "best_params": "", "n_candidates": 0, "fit_seconds": 0.0}
                if out is None:  # baseline does not apply here -> n/a (stored as NaN)
                    rows += [{**base, "metric": m, "value": float("nan")} for m in metric_names]
                    continue
                pred, score = out
                rows += _metric_rows(base, metric_names, y_te, pred, score, extra_te)

            # ---- models: identical tuning procedure and budget for each ----
            for spec in playing:
                t0 = time.time()
                # Same budget for all. A model whose whole grid is smaller than
                # the budget simply tries every setting it has.
                n_iter = min(budget, spec.n_grid_points(ds.task))
                search = RandomizedSearchCV(
                    spec.pipeline(ds.task, seed),
                    spec.grid_for(ds.task),
                    n_iter=n_iter,
                    scoring=scorer,
                    cv=inner_cv(ds, seed, cfg, len(tr)),
                    random_state=seed,
                    n_jobs=cfg["tuning"]["n_jobs"],
                    refit=True,          # retrain the best setting on all training rows
                    # A setting that cannot run on a small fold (e.g. KNN asking for
                    # 31 neighbours when only 20 rows exist) scores NaN and is
                    # simply never chosen, instead of crashing the whole run.
                    error_score=np.nan,
                )
                with warnings.catch_warnings():
                    # Some sampled settings stop before fully converging (for the
                    # SVM, at limits.svm_max_iter). That is a fair part of the
                    # search, not something to print thousands of times.
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    warnings.simplefilter("ignore", FitFailedWarning)
                    warnings.filterwarnings("ignore", message="One or more of the test scores are non-finite")
                    warnings.filterwarnings("ignore", message="Scoring failed")
                    search.fit(X_tr, y_tr)
                if not np.isfinite(search.best_score_):
                    raise StudyError(
                        f"'{ds.name}': no setting of {spec.name} could be trained during tuning "
                        f"({len(tr)} training rows).",
                        "The dataset is too small for this many folds. Lower tuning.cv_folds or "
                        "splits.walk_forward.n_folds in config.yaml, or use more data.",
                    )
                best = search.best_estimator_
                pred = best.predict(X_te)
                score = _scores_for_auc(best, X_te) if ds.task == "classification" else None
                params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                base = {**common, "model": spec.name, "kind": "model",
                        "best_params": json.dumps(params, default=str),
                        "n_candidates": n_iter, "fit_seconds": round(time.time() - t0, 2)}
                new = _metric_rows(base, metric_names, y_te, pred, score, extra_te)
                rows += new
                shown = "  ".join(f"{r['metric']}={r['value']:.3f}" for r in new)
                log(f"    seed {seed} fold {fold}  {spec.name:<20} {shown}  ({base['fit_seconds']:.1f}s)")
    return rows
