"""How data is divided into train and test.

Two levels:
  outer split: train / test. The test part is touched once, to get the score.
  inner CV:    splits of the TRAIN part only, used to pick hyperparameters.
Keeping tuning inside the train part is what makes the test score honest.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, train_test_split

from .dataset import Dataset
from .errors import StudyError


def outer_splits(ds: Dataset, seed: int, cfg: dict) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_positions, test_positions) pairs for one seed."""
    n = len(ds.X)
    if ds.split == "shuffle":
        test_size = cfg["splits"]["shuffle"]["test_size"]
        # Stratify = keep the class proportions equal in train and test, which
        # matters on small or imbalanced datasets.
        stratify = ds.y if ds.task == "classification" else None
        train, test = train_test_split(np.arange(n), test_size=test_size, random_state=seed, stratify=stratify)
        yield np.sort(train), np.sort(test)
        return

    # Walk-forward: rows are in time order and are NEVER shuffled. The seed does
    # not change the split. It only changes model randomness and the search.
    wf = cfg["splits"]["walk_forward"]
    yield from walk_forward(n, wf["n_folds"], wf["min_train_fraction"], ds.gap, ds.name)


def walk_forward(n: int, n_folds: int, min_train_fraction: float, gap: int = 0, name: str = "dataset"):
    """Expanding-window walk-forward splits.

        fold 1: [train..........][gap][test]
        fold 2: [train.................][gap][test]
        fold 3: [train........................][gap][test]

    Each test block comes strictly after its training rows.
    """
    first_test = int(n * min_train_fraction)
    block = (n - first_test) // n_folds
    if block < 1 or first_test - gap < 2:
        raise StudyError(
            f"'{name}' has only {n} rows, too few for {n_folds} walk-forward folds (gap {gap}).",
            "Lower splits.walk_forward.n_folds in config.yaml, or use a longer date range.",
        )
    for k in range(n_folds):
        start = first_test + k * block
        stop = n if k == n_folds - 1 else start + block  # the last block takes the remainder
        yield np.arange(0, start - gap), np.arange(start, stop)


def inner_cv(ds: Dataset, seed: int, cfg: dict, n_train: int):
    """Cross-validation used on the training part to choose hyperparameters."""
    folds = cfg["tuning"]["cv_folds"]
    if ds.split == "walk_forward":
        # Same idea as the outer split: validate only on rows later than the fit rows.
        if n_train < (folds + 1) * (ds.gap + 2):
            raise StudyError(
                f"'{ds.name}': only {n_train} training rows for {folds}-fold time-series CV (gap {ds.gap}).",
                "Lower tuning.cv_folds in config.yaml, or use a longer date range.",
            )
        return TimeSeriesSplit(n_splits=folds, gap=ds.gap)
    if ds.task == "classification":
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return KFold(n_splits=folds, shuffle=True, random_state=seed)
