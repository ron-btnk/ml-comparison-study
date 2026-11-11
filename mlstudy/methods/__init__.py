"""One file per method.

Each file in this folder contains three things about ONE method:
  1. a plain-language explanation (the text at the top of the file)
  2. `MODEL`: the definition the experiment actually runs
  3. `visualise()`: draws a picture of how the method behaves

`MODEL` is an ordinary Python variable, so any other file can reuse it:

    from mlstudy.methods.k_nearest_neighbours import MODEL as knn
    pipeline = knn.pipeline("classification", seed=0)   # ready to .fit(X, y)

That is exactly what the experiment does: the list below is imported by
mlstudy/models.py, and run.py looks models up by the names in config.yaml.
So the file you read is the thing that runs; there is no second copy.

Draw all the pictures (saved in docs/methods/) with:   python run.py methods
"""

from . import (decision_tree, gradient_boosting, k_nearest_neighbours, linear_regression, logistic_regression,
               random_forest, support_vector_machine)

# The seven methods, in the order of the README.
MODULES = [linear_regression, logistic_regression, k_nearest_neighbours, support_vector_machine,
           decision_tree, random_forest, gradient_boosting]

ALL_MODELS = [module.MODEL for module in MODULES]


def draw_all(log=print) -> list:
    """Run every method's visualise() and return the saved image paths."""
    paths = []
    for module in MODULES:
        path = module.visualise()
        log(f"    {module.MODEL.title:<24} -> {path.relative_to(path.parents[2])}")
        paths.append(path)
    return paths
