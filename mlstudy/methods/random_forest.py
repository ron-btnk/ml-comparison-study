"""RANDOM FOREST

The idea
    One deep decision tree overfits and is unstable. So grow MANY trees, each
    one deliberately a little different, and average their answers:
      * each tree trains on a random resample of the training rows
      * at each question, each tree may only choose among a random subset of
        the features
    Individual trees make different mistakes, and averaging cancels much of
    that out. This is "bagging" (bootstrap aggregating).

What is tuned
    `n_estimators`      number of trees. More is steadier but slower.
    `max_depth`         depth limit of each tree
    `min_samples_leaf`  smallest leaf allowed
    `max_features`      share of features a tree may consider at each question.
                        smaller = more varied trees

Strengths / weaknesses
    + strong out of the box on tables, hard to overfit badly, no scaling needed
    - slower and far less readable than one tree; cannot predict beyond the
      range of values it saw in training (matters for trending time series)

Reuse: other files import the definition below with
    from mlstudy.methods.random_forest import MODEL
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MODEL = ModelSpec(
    name="random_forest",
    title="Random forest",
    # n_jobs=1: the hyperparameter search already uses every CPU core, so the
    # forest itself stays on one. Doing both would make them fight over the CPU.
    builders={
        "classification": lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
        "regression": lambda seed: RandomForestRegressor(random_state=seed, n_jobs=1),
    },
    grid={
        "n_estimators": [100, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", 0.5, 1.0],
    },
)


def visualise():
    """One tree is jagged. Averaging many different trees smooths the boundary."""
    return classifier_panels(
        "random_forest",
        "Random forest: many different trees, averaged",
        [("1 tree", RandomForestClassifier(n_estimators=1, random_state=0)),
         ("10 trees", RandomForestClassifier(n_estimators=10, random_state=0)),
         ("300 trees", RandomForestClassifier(n_estimators=300, random_state=0))],
        scale=False,
    )

