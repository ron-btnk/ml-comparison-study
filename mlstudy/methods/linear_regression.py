"""LINEAR REGRESSION (regression tasks only)

The idea
    Predict a number as a weighted sum of the features:
        prediction = w1 * feature1 + w2 * feature2 + ... + b
    Training finds the weights that make the squared errors on the training
    rows as small as possible. With one feature this is "the best straight
    line through the points".

What is tuned
    `alpha`, a penalty on large weights (this variant is called Ridge).
    alpha close to 0 = ordinary least squares, the classic method.
    Large alpha      = weights are pulled toward zero: a flatter, more cautious line.
    The penalty exists because, with many related features, unpenalised
    weights can become huge and unstable.

Strengths / weaknesses
    + fast, stable, and the weights can be read and explained
    - can only draw straight lines (planes), so it misses curves and thresholds

Why it sits out classification
    It outputs any number, not a class. Logistic regression is its
    classification counterpart.

Reuse: other files import the definition below with
    from mlstudy.methods.linear_regression import MODEL
"""

import numpy as np
from sklearn.linear_model import Ridge

from ..modelspec import ModelSpec
from ._plotting import regressor_panels

MODEL = ModelSpec(
    name="linear_regression",
    title="Linear regression",
    builders={"regression": lambda seed: Ridge()},
    # 21 penalty strengths from 0.000001 to 10,000, evenly spaced on a log scale.
    grid={"alpha": list(np.logspace(-6, 4, 21))},
    # Scaling makes the penalty treat every feature alike, whatever its units.
    needs_scaling=True,
)


def visualise():
    """A straight line through a wave: the penalty changes how steep it dares to be."""
    return regressor_panels(
        "linear_regression",
        "Linear regression: the best straight line, with a penalty on steepness",
        [("alpha = 0.000001 (ordinary least squares)", Ridge(alpha=1e-6)),
         ("alpha = 100 (flatter)", Ridge(alpha=100)),
         ("alpha = 10,000 (almost flat)", Ridge(alpha=10_000))],
        scale=True,
    )

