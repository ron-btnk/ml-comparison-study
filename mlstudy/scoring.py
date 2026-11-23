"""A score out of 100 for every method, where the size of a win counts.

The Friedman test in stats.py only looks at ranks: winning by 0.1% and
winning by 17% both count as "1st place". That is the right tool for asking
"is the difference real?", but it says nothing about "by how much?".

This file answers "by how much?". For each dataset:

    skill = how much of the room for improvement the model used up

    0   = no better than the best baseline (or worse)
    100 = perfect

    Metrics that top out at 1 (accuracy, recall, F1, ROC-AUC):
        skill = (model - baseline) / (1 - baseline)
        e.g. baseline 0.60, model 0.90 -> it closed 75% of the gap -> 75
    Error metrics (RMSE, MAE), lower is better:
        skill = (baseline - model) / baseline
        e.g. baseline error 10, model error 4 -> it removed 60% of the error -> 60
    Returns (net_return), no natural ceiling:
        skill = (model - baseline) / |baseline|, capped at 1

Then:  dataset scores -> average per domain -> weighted average of domains.
Domain weights live in config.yaml under `scoring.domain_weights` (default:
every domain counts the same, so the five markets datasets don't drown out
the three medical ones).

So a model that edges out another by 0.1% on breast cancer but loses by 17%
on diabetes ends up clearly behind, which a plain ranking would hide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import get_metric
from .stats import load_all, primary_metric

BOUNDED = {"accuracy", "recall", "f1", "roc_auc"}


def skill(metric: str, model: float, baseline: float) -> float:
    """0..1: share of the possible improvement over the baseline achieved."""
    if not np.isfinite(model) or not np.isfinite(baseline):
        return np.nan
    if metric in BOUNDED:
        room = 1 - baseline
        s = (model - baseline) / room if room > 1e-9 else 0.0
    elif not get_metric(metric).higher_is_better:
        s = (baseline - model) / baseline if baseline > 1e-12 else 0.0
    else:
        s = (model - baseline) / max(abs(baseline), 1e-9)
    return float(np.clip(s, 0, 1))


def dataset_scores(cfg: dict, quick: bool = False) -> pd.DataFrame:
    """One row per (domain, dataset, model) with its 0-100 score."""
    df, _ = load_all(cfg, quick)
    out = []
    for domain, d in df.groupby("domain"):
        for dataset, dd in d.groupby("dataset"):
            pm = primary_metric(cfg, domain, dataset)
            hib = get_metric(pm).higher_is_better
            means = dd[dd["metric"] == pm].groupby(["kind", "model"])["value"].mean().dropna()
            if "baseline" not in means.index.get_level_values(0):
                continue
            bases = means.loc["baseline"]
            best_base = bases.max() if hib else bases.min()
            for model, v in means.get("model", pd.Series(dtype=float)).items():
                out.append({"domain": domain, "dataset": dataset, "model": model, "metric": pm,
                            "value": v, "baseline": best_base, "score": 100 * skill(pm, v, best_base)})
    return pd.DataFrame(out)


def overall_scores(cfg: dict, quick: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """(per-domain table, overall score per model), both 0-100."""
    ds = dataset_scores(cfg, quick)
    # Linear and logistic regression never meet on the same dataset; they share one slot.
    ds["model"] = ds["model"].replace({"linear_regression": "linear/logistic",
                                       "logistic_regression": "linear/logistic"})
    per_domain = ds.groupby(["model", "domain"])["score"].mean().unstack()
    weights = (cfg.get("scoring") or {}).get("domain_weights") or {}
    w = pd.Series({d: float(weights.get(d, 1.0)) for d in per_domain.columns})
    # A method missing from a domain is averaged over the domains it played.
    filled = per_domain.notna()
    overall = (per_domain.fillna(0) * w).sum(axis=1) / (filled * w).sum(axis=1)
    return per_domain.round(1), overall.sort_values(ascending=False).round(1)


def score_text(cfg: dict, quick: bool = False) -> str:
    per_domain, overall = overall_scores(cfg, quick)
    lines = ["", "Overall score (out of 100, 0 = no better than a baseline, 100 = perfect):", ""]
    top = overall.iloc[0] if len(overall) else 1
    for i, (m, s) in enumerate(overall.items(), 1):
        bar = "#" * int(round(30 * s / max(top, 1e-9)))
        lines.append(f"  {i}. {m:<22} {s:5.1f}  {bar}")
    lines += ["", "By domain:", per_domain.to_string(na_rep="-")]
    return "\n".join(lines)
