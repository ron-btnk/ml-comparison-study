"""Every metric, in one registry.

A metric is a function  f(y_true, y_pred, y_score, extra) -> float  where
  y_pred  = predicted class (or number, for regression)
  y_score = confidence that the class is 1 (only needed by ROC-AUC), or None
  extra   = the dataset's `extra` rows for the test set (market metrics use it)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn import metrics as skm

from .errors import StudyError


@dataclass(frozen=True)
class Metric:
    fn: Callable
    higher_is_better: bool
    task: str            # "classification" or "regression"
    scorer: str | None   # the matching scikit-learn scorer name, used during tuning


def _average(y_true) -> str:
    # Recall/F1 are defined for one "positive" class. With 3+ classes we take
    # the plain average over classes ("macro").
    return "binary" if len(np.unique(y_true)) <= 2 else "macro"


def _recall(y, p, s, extra):
    return skm.recall_score(y, p, average=_average(y), zero_division=0)


def _f1(y, p, s, extra):
    return skm.f1_score(y, p, average=_average(y), zero_division=0)


def _roc_auc(y, p, s, extra):
    if s is None or len(np.unique(y)) != 2:
        return float("nan")  # undefined without scores or with one class in the test set
    return skm.roc_auc_score(y, s)


def _rmse(y, p, s, extra):
    return float(np.sqrt(skm.mean_squared_error(y, p)))


def _net_return(y, p, s, extra):
    """Yearly return, after trading costs, of the simplest possible strategy:
    hold the asset for the next period when the model says "up", hold cash
    otherwise. Paper arithmetic only: no orders, no real money.

    A cost is charged every time the position changes (buying or selling), so a
    model that flips its mind daily pays for it. "Always up" is buy-and-hold:
    it pays once.
    """
    if extra is None:
        raise StudyError("The metric 'net_return' only works on market datasets.",
                         "Remove net_return from that dataset's metrics in config.yaml.")
    position = (np.asarray(p) == 1).astype(float)
    net = np.zeros(len(position))
    assets = extra["asset"].to_numpy()
    fwd, cost = extra["fwd_return"].to_numpy(), extra["cost"].to_numpy()
    for a in np.unique(assets):                  # pooled datasets hold several assets
        rows = np.flatnonzero(assets == a)       # this asset's rows, already in date order
        trades = np.abs(np.diff(position[rows], prepend=0.0))   # every test block starts in cash
        net[rows] = position[rows] * fwd[rows] - trades * cost[rows]
    # Average return per period, scaled to one year so that daily and yearly
    # horizons can be compared.
    return float(net.mean() * extra["periods_per_year"].iloc[0])


METRICS: dict[str, Metric] = {
    "net_return": Metric(_net_return, True, "classification", None),
    "accuracy": Metric(lambda y, p, s, e: skm.accuracy_score(y, p), True, "classification", "accuracy"),
    "recall": Metric(_recall, True, "classification", "recall_macro"),
    "f1": Metric(_f1, True, "classification", "f1_macro"),
    "roc_auc": Metric(_roc_auc, True, "classification", "roc_auc"),
    "rmse": Metric(_rmse, False, "regression", "neg_root_mean_squared_error"),
    "mae": Metric(lambda y, p, s, e: skm.mean_absolute_error(y, p), False, "regression", "neg_mean_absolute_error"),
}


def get_metric(name: str) -> Metric:
    if name not in METRICS:
        raise StudyError(
            f"Unknown metric '{name}' in config.yaml.",
            f"Use one of: {', '.join(sorted(METRICS))}.",
        )
    return METRICS[name]


def tuning_scorer(name: str, n_classes: int | None) -> str:
    """scikit-learn scorer string for the metric the search optimises."""
    m = get_metric(name)
    if m.scorer is None:
        raise StudyError(
            f"Metric '{name}' cannot be used for tuning (tune_on).",
            "Pick a standard metric such as accuracy, roc_auc, f1 or rmse for tune_on.",
        )
    if n_classes == 2 and name in ("recall", "f1"):
        return name  # binary version: recall/F1 of the positive class (1)
    return m.scorer
