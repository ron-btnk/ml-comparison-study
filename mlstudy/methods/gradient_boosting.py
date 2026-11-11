"""GRADIENT BOOSTING (XGBoost)

The idea
    Also many trees, but built one AFTER another instead of independently.
    Each new small tree is trained on the mistakes the trees so far still
    make, and its correction is added to the running total:
        prediction = tree1 + rate * tree2 + rate * tree3 + ...
    A random forest averages many strong, independent trees. Boosting adds up
    many weak trees that each fix a little of what is left.

What is tuned
    `n_estimators`       number of trees (rounds of correction)
    `learning_rate`      how much of each correction is applied.
                         small = slow and careful; large = fast, may overshoot
    `max_depth`          depth of each small tree
    `subsample`          share of rows each tree sees (randomness fights overfitting)
    `colsample_bytree`   share of features each tree sees

Strengths / weaknesses
    + often the most accurate method on tables
    - more settings to get right, and it WILL overfit if run for too many
      rounds with a high learning rate

Why XGBoost
    The plan allowed XGBoost or LightGBM. XGBoost behaves better on the very
    small medical tables. See DECISIONS.md.

Reuse: other files import the definition below with
    from mlstudy.methods.gradient_boosting import MODEL
"""

from xgboost import XGBClassifier, XGBRegressor

from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MODEL = ModelSpec(
    name="gradient_boosting",
    title="Gradient boosting",
    # tree_method="hist": a fast way of finding split points.
    # verbosity=0: no progress chatter. n_jobs=1: see random_forest.py.
    builders={
        "classification": lambda seed: XGBClassifier(random_state=seed, n_jobs=1, verbosity=0, tree_method="hist"),
        "regression": lambda seed: XGBRegressor(random_state=seed, n_jobs=1, verbosity=0, tree_method="hist"),
    },
    grid={
        "n_estimators": [100, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.3],
        "max_depth": [2, 3, 5, 7],
        "subsample": [0.7, 1.0],
        "colsample_bytree": [0.7, 1.0],
    },
)


def _booster(rounds: int):
    return XGBClassifier(n_estimators=rounds, learning_rate=0.3, max_depth=2, verbosity=0, random_state=0)


def visualise():
    """Each round adds one small correction, so the boundary sharpens step by step."""
    return classifier_panels(
        "gradient_boosting",
        "Gradient boosting: small trees added one by one, each fixing earlier mistakes",
        [("after 1 round", _booster(1)),
         ("after 10 rounds", _booster(10)),
         ("after 500 rounds (starts to overfit)", _booster(500))],
        scale=False,
    )

