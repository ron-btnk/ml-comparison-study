"""K-NEAREST NEIGHBOURS (KNN)

The idea
    There is no training in the usual sense: the model just remembers every
    training row. To predict for a new row it finds the k most similar
    training rows (its "neighbours") and lets them vote (classification) or
    averages their values (regression).

What is tuned
    `n_neighbours` (k)  small k = follows every single point, noise included
                        large k = smooth, but blurs real detail
    `weights`           "uniform": every neighbour counts equally
                        "distance": closer neighbours count more
    `p`                 how distance is measured: 1 = city-block, 2 = straight line

Strengths / weaknesses
    + no assumptions about the shape of the pattern
    - slow to predict on large data, and struggles when there are many
      features, because then every point is far from every other point

Why features are scaled
    "Similar" is a distance. Without scaling, a feature measured in thousands
    (cholesterol) would drown out one measured in single digits (age in decades).

Reuse: other files import the definition below with
    from mlstudy.methods.k_nearest_neighbours import MODEL
"""

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from ..modelspec import ModelSpec
from ._plotting import classifier_panels

MODEL = ModelSpec(
    name="knn",
    title="K-nearest neighbours",
    builders={
        "classification": lambda seed: KNeighborsClassifier(),
        "regression": lambda seed: KNeighborsRegressor(),
    },
    grid={
        "n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],   # odd numbers avoid tied votes
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    needs_scaling=True,
)


def visualise():
    """k = 1 draws an island around every stray point; a large k smooths them away."""
    return classifier_panels(
        "k_nearest_neighbours",
        "K-nearest neighbours: let the k most similar training points vote",
        [("k = 1 (too flexible)", KNeighborsClassifier(n_neighbors=1)),
         ("k = 15", KNeighborsClassifier(n_neighbors=15)),
         ("k = 120 (too smooth)", KNeighborsClassifier(n_neighbors=120))],
        scale=True,
    )

