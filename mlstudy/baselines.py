"""Baselines: the "no learning" reference points.

README: "A model that can't beat these hasn't learned anything."

Each baseline is a function
    f(y_train, n_test, y_prev_test, rng, ds) -> (predictions, scores) or None
`scores` are only used for ROC-AUC. Returning None means "this baseline does
not apply to this dataset" and it is reported as n/a.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import Dataset
from .errors import StudyError


def majority(y_train, n_test, y_prev_test, rng, ds: Dataset):
    """Always predict the same thing.

    classification: the most common training class (markets: "always up")
    regression:     the training mean
    """
    if ds.task == "regression":
        return np.full(n_test, float(np.mean(y_train))), None
    cls = ds.always_class if ds.always_class is not None else pd.Series(y_train).mode().iloc[0]
    # A constant score gives ROC-AUC = 0.5: no ability to rank patients.
    return np.full(n_test, cls), np.zeros(n_test)


def same_as_yesterday(y_train, n_test, y_prev_test, rng, ds: Dataset):
    """Predict the previous time step's value ("persistence").

    Only meaningful when rows are in time order. On a table of patients there
    is no "yesterday": the previous ROW is just another patient, and if the file
    happened to be sorted by diagnosis this baseline would look brilliant for
    the wrong reason. So without y_prev we report n/a instead of a fake number.
    """
    if y_prev_test is None:
        return None
    pred = np.asarray(y_prev_test)
    return pred, (pred.astype(float) if ds.task == "classification" else None)


def random_guess(y_train, n_test, y_prev_test, rng, ds: Dataset):
    """classification: a fair coin/die over the classes seen in training.
    regression: a randomly chosen training target for each test row."""
    if ds.task == "regression":
        return rng.choice(np.asarray(y_train), size=n_test, replace=True), None
    classes = np.unique(y_train)
    return rng.choice(classes, size=n_test, replace=True), rng.random(n_test)


BASELINES = {
    "majority": majority,
    "same_as_yesterday": same_as_yesterday,
    "random": random_guess,
}


def get_baseline(name: str):
    if name not in BASELINES:
        raise StudyError(
            f"Unknown baseline '{name}' in config.yaml.",
            f"Use any of: {', '.join(BASELINES)}.",
        )
    return BASELINES[name]


def display_name(name: str, ds: Dataset) -> str:
    """'majority' is called 'always_up' on market data, as in the README."""
    if name == "majority" and ds.always_class is not None:
        return "always_up"
    return name
