"""LOGISTIC REGRESSION (classification tasks only)

The idea
    Like linear regression, compute a weighted sum of the features. Then
    squash it through an S-shaped curve so it becomes a probability between
    0 and 1:
        probability of class 1 = 1 / (1 + e^-(w1*f1 + w2*f2 + ... + b))
    Predict class 1 when the probability is above 0.5. The boundary between
    the classes is therefore always a straight line (a flat plane).

What is tuned
    `C`, the INVERSE of the penalty on large weights.
    Small C = strong penalty = cautious probabilities near 0.5.
    Large C = weak penalty  = confident probabilities, fits training data harder.

Strengths / weaknesses
    + fast, gives probabilities, weights are explainable (used a lot in medicine)
    - straight boundary only: it cannot bend around a curved pattern

Why it sits out regression
    It outputs class probabilities, not a free number.

Reuse: other files import the definition below with
    from mlstudy.methods.logistic_regression import MODEL
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MODEL = ModelSpec(
    name="logistic_regression",
    title="Logistic regression",
    # max_iter: allow enough solver steps to finish on every dataset.
    builders={"classification": lambda seed: LogisticRegression(max_iter=2000, random_state=seed)},
    grid={"C": list(np.logspace(-4, 4, 21))},
    needs_scaling=True,
)


def visualise():
    """The boundary is a straight line whatever C is. C changes how hard it fits."""
    return classifier_panels(
        "logistic_regression",
        "Logistic regression: one straight boundary",
        [("C = 0.001 (strong penalty)", LogisticRegression(C=0.001)),
         ("C = 1", LogisticRegression(C=1.0)),
         ("C = 1000 (weak penalty)", LogisticRegression(C=1000.0))],
        scale=True,
    )

