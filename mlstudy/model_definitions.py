"""The seven methods of the study.

Each definition says three things only:
  1. how to build the model for classification and/or regression,
  2. which hyperparameter values the search may try (its grid),
  3. whether its features must be scaled.
The tuning budget (how many grid points are tried) is the same for all and
comes from config.yaml. Every grid has at least as many points as the budget,
so each model really gets the same number of tries (a test checks this).
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from .config import load_config
from .models import ModelSpec, register

LIMITS = load_config()["limits"]

# Models run one at a time on one core (n_jobs=1) because the search itself
# already uses all cores. Doing both would make them fight over the CPU.

# 1. Linear regression (regression only) ------------------------------------
# Ridge is linear regression plus a penalty `alpha` on large coefficients.
# alpha = 1e-6 is, for practical purposes, ordinary least squares, so plain
# linear regression is one of the candidates. Scaling makes the penalty treat
# all features alike.
register(ModelSpec(
    name="linear_regression",
    builders={"regression": lambda seed: Ridge()},
    grid={"alpha": list(np.logspace(-6, 4, 21))},
    needs_scaling=True,
))

# 2. Logistic regression (classification only) ------------------------------
# C is the inverse of the penalty strength: small C = simpler model.
register(ModelSpec(
    name="logistic_regression",
    builders={"classification": lambda seed: LogisticRegression(max_iter=2000, random_state=seed)},
    grid={"C": list(np.logspace(-4, 4, 21))},
    needs_scaling=True,
))

# 3. K-nearest neighbours ----------------------------------------------------
# Predicts from the k most similar training rows. "Similar" is a distance, so
# a feature measured in large units would dominate without scaling.
register(ModelSpec(
    name="knn",
    builders={
        "classification": lambda seed: KNeighborsClassifier(),
        "regression": lambda seed: KNeighborsRegressor(),
    },
    grid={
        "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
        "weights": ["uniform", "distance"],   # do closer neighbours count more?
        "p": [1, 2],                          # 1 = city-block distance, 2 = straight-line
    },
    needs_scaling=True,
))

# 4. Support vector machine --------------------------------------------------
# For regression (SVR) the TARGET is standardised too: SVR's `epsilon` and `C`
# are in target units, so house prices in dollars and bike counts would need
# completely different grids otherwise. Predictions are converted back
# automatically, so RMSE is still in the original units.
# max_iter stops the rare settings that would otherwise train for minutes.
_svm_grid = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "gamma": ["scale", 0.001, 0.01, 0.1, 1.0],
    "kernel": ["rbf", "linear"],
}
register(ModelSpec(
    name="svm",
    builders={
        "classification": lambda seed: SVC(random_state=seed, max_iter=LIMITS["svm_max_iter"]),
        "regression": lambda seed: TransformedTargetRegressor(
            regressor=SVR(max_iter=LIMITS["svm_max_iter"]), transformer=StandardScaler()),
    },
    grid=_svm_grid,
    grids_by_task={"regression": {**{f"regressor__{k}": v for k, v in _svm_grid.items()},
                                  "regressor__epsilon": [0.01, 0.1, 0.3]}},
    needs_scaling=True,
))

# 5. Decision tree -----------------------------------------------------------
# Trees split on thresholds, so scaling changes nothing and is skipped.
register(ModelSpec(
    name="decision_tree",
    builders={
        "classification": lambda seed: DecisionTreeClassifier(random_state=seed),
        "regression": lambda seed: DecisionTreeRegressor(random_state=seed),
    },
    grid={
        "max_depth": [None, 2, 3, 5, 8, 12],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "ccp_alpha": [0.0, 0.001, 0.01],      # pruning strength
    },
))

# 6. Random forest -----------------------------------------------------------
# Many trees, each trained on a random resample, averaged together.
register(ModelSpec(
    name="random_forest",
    builders={
        "classification": lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
        "regression": lambda seed: RandomForestRegressor(random_state=seed, n_jobs=1),
    },
    grid={
        "n_estimators": [100, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", 0.5, 1.0],   # features considered at each split
    },
))

# 7. Gradient boosting (XGBoost) --------------------------------------------
# Trees built one after another, each correcting the previous ones' errors.
register(ModelSpec(
    name="gradient_boosting",
    builders={
        "classification": lambda seed: XGBClassifier(random_state=seed, n_jobs=1, verbosity=0, tree_method="hist"),
        "regression": lambda seed: XGBRegressor(random_state=seed, n_jobs=1, verbosity=0, tree_method="hist"),
    },
    grid={
        "n_estimators": [100, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.3],
        "max_depth": [2, 3, 5, 7],
        "subsample": [0.7, 1.0],          # share of rows used per tree
        "colsample_bytree": [0.7, 1.0],   # share of features used per tree
    },
))
