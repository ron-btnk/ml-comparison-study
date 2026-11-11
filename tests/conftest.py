"""Shared test helpers: tiny made-up datasets and a tiny config, so the whole
test suite runs in seconds and needs no internet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlstudy.dataset import Dataset  # noqa: E402


@pytest.fixture
def cfg():
    return {
        "seeds": [0, 1],
        "tuning": {"n_candidates": 2, "cv_folds": 3, "n_jobs": 1},
        "splits": {"shuffle": {"test_size": 0.25}, "walk_forward": {"n_folds": 3, "min_train_fraction": 0.5}},
        "baselines": ["majority", "same_as_yesterday", "random"],
        "quick": False,
    }


def make_classification(n=160, seed=0, split="shuffle", **kw) -> Dataset:
    """Two features; the class is decided by their sum, so it is learnable."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] + X["b"] + rng.normal(scale=0.3, size=n) > 0).astype(int))
    return Dataset("toy_cls", X, y, "classification", split, **kw)


def make_regression(n=160, seed=0, split="shuffle", **kw) -> Dataset:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y = pd.Series(3 * X["a"] - 2 * X["b"] + rng.normal(scale=0.1, size=n))
    return Dataset("toy_reg", X, y, "regression", split, **kw)
