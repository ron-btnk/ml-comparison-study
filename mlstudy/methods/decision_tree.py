"""DECISION TREE

The idea
    A flowchart of yes/no questions about one feature at a time:
        "is glucose > 127?"  yes -> "is BMI > 30?"  yes -> predict diabetic
    Training picks, at every step, the question that best separates the
    classes (or, for regression, best reduces the spread of the target) among
    the rows that reached that point. Each final box (a "leaf") predicts the
    majority class, or the average value, of its training rows.

What is tuned
    `max_depth`         how many questions in a row are allowed.
                        shallow = simple, may miss patterns; deep = can memorise noise
    `min_samples_leaf`  smallest number of training rows a leaf may hold
    `ccp_alpha`         pruning: cut back branches that add little

Strengths / weaknesses
    + readable as rules, handles mixed feature types, needs no scaling
    - unstable: a small change in the data can give a very different tree,
      and a single deep tree overfits easily. Random forests and gradient
      boosting exist to fix exactly this.

Why no scaling
    A question like "feature > threshold" gives the same split whatever the units.

Reuse: other files import the definition below with
    from mlstudy.methods.decision_tree import MODEL
"""

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MODEL = ModelSpec(
    name="decision_tree",
    title="Decision tree",
    builders={
        "classification": lambda seed: DecisionTreeClassifier(random_state=seed),
        "regression": lambda seed: DecisionTreeRegressor(random_state=seed),
    },
    grid={
        "max_depth": [None, 2, 3, 5, 8, 12],      # None = grow until the leaves are pure
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "ccp_alpha": [0.0, 0.001, 0.01],
    },
)


def visualise():
    """Each question cuts the plane with a horizontal or vertical line, so regions are boxes."""
    return classifier_panels(
        "decision_tree",
        "Decision tree: yes/no questions cut the plane into boxes",
        [("depth 1 (one question)", DecisionTreeClassifier(max_depth=1, random_state=0)),
         ("depth 4", DecisionTreeClassifier(max_depth=4, random_state=0)),
         ("unlimited depth (memorises noise)", DecisionTreeClassifier(max_depth=None, random_state=0))],
        scale=False,
    )

