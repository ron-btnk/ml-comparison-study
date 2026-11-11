"""SUPPORT VECTOR MACHINE (SVM)

The idea
    Find the boundary that separates the classes with the widest possible
    empty margin on both sides. Only the points nearest the boundary (the
    "support vectors") decide where it goes.
    The "kernel" lets the boundary bend: the RBF kernel measures similarity
    to training points, so the boundary can curve around clusters. A linear
    kernel keeps it straight.
    For regression (SVR) the same idea is turned around: fit a tube around
    the data and ignore errors smaller than the tube's width, `epsilon`.

What is tuned
    `C`       how much a misclassified training point costs.
              small C = wide margin, tolerates mistakes; large C = fits hard
    `gamma`   (RBF only) how far one training point's influence reaches.
              small = smooth boundary; large = tight bubbles around points
    `kernel`  "rbf" (curved) or "linear" (straight)
    `epsilon` (regression only) width of the no-penalty tube

Strengths / weaknesses
    + strong on small and medium tables with a clear margin
    - slow on large data, sensitive to scaling, gives no natural probabilities

Two practical details in the definition below
    * For regression the TARGET is standardised too. `epsilon` and `C` are in
      target units, so dollars and bike counts would otherwise need different
      grids. Predictions are converted back, so RMSE stays in original units.
    * `max_iter` stops the solver after a fixed number of steps
      (limits.svm_max_iter in config.yaml). Without it, some settings ran for
      minutes on noisy market data. See DECISIONS.md.

Reuse: other files import the definition below with
    from mlstudy.methods.support_vector_machine import MODEL
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from ..config import load_config
from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MAX_ITER = load_config()["limits"]["svm_max_iter"]

_grid = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "gamma": ["scale", 0.001, 0.01, 0.1, 1.0],   # "scale" = a sensible default computed from the data
    "kernel": ["rbf", "linear"],
}

MODEL = ModelSpec(
    name="svm",
    title="Support vector machine",
    builders={
        "classification": lambda seed: SVC(random_state=seed, max_iter=MAX_ITER),
        "regression": lambda seed: TransformedTargetRegressor(
            regressor=SVR(max_iter=MAX_ITER), transformer=StandardScaler()),
    },
    grid=_grid,
    # In regression the SVR sits inside a wrapper, so its settings are
    # addressed as "regressor__C" and so on. Same values, plus epsilon.
    grids_by_task={"regression": {**{f"regressor__{k}": v for k, v in _grid.items()},
                                  "regressor__epsilon": [0.01, 0.1, 0.3]}},
    needs_scaling=True,
)


def visualise():
    """gamma sets how local the boundary is: one smooth curve, or a bubble per point."""
    return classifier_panels(
        "support_vector_machine",
        "Support vector machine (RBF kernel): the widest-margin boundary, allowed to bend",
        [("gamma = 0.01 (almost straight)", SVC(C=1.0, gamma=0.01)),
         ("gamma = 1", SVC(C=1.0, gamma=1.0)),
         ("gamma = 100 (a bubble per point)", SVC(C=1.0, gamma=100.0))],
        scale=True,
    )

