"""What a "model definition" is.

A model is described by a small `ModelSpec`: how to build it for each task
type, the hyperparameter grid to search, and whether it needs scaled features.
Everything else (tuning, splitting, scoring) is shared code in evaluate.py.

This class lives in its own file so that both the method files
(mlstudy/methods/*.py) and the registry (mlstudy/models.py) can import it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



@dataclass
class ModelSpec:
    name: str   # short name used in config.yaml and in result files, e.g. "knn"
    # task type -> function(seed) that returns a fresh, untrained estimator.
    # A task missing from this dict means the model sits that track out.
    builders: dict[str, Callable]
    # Hyperparameter grid: for each setting, the values the search may try.
    grid: dict
    # True for models that compare distances or penalise weights (see each file).
    needs_scaling: bool = False
    # A different grid for one task, when the setting names differ there.
    grids_by_task: dict[str, dict] = field(default_factory=dict)
    title: str = ""   # human-readable name for charts and reports

    def supports(self, task: str) -> bool:
        return task in self.builders

    def grid_for(self, task: str) -> dict:
        g = self.grids_by_task.get(task, self.grid)
        # Inside the pipeline the estimator is the step called "model", and
        # scikit-learn addresses a step's setting as "<step>__<setting>".
        return {f"model__{k}": v for k, v in g.items()}

    def n_grid_points(self, task: str) -> int:
        """How many distinct settings the grid contains."""
        return len(ParameterGrid(self.grid_for(task)))

    def pipeline(self, task: str, seed: int) -> Pipeline:
        """imputer -> (scaler) -> model, as ONE object.

        Because the imputer and scaler are inside the pipeline, they are fitted
        on training rows only, in every fold. Scaling the whole dataset before
        splitting would leak test-set statistics into training.
        """
        steps = [("impute", SimpleImputer(strategy="median"))]  # fill gaps with the column's median
        if self.needs_scaling:
            steps.append(("scale", StandardScaler()))           # mean 0, standard deviation 1
        steps.append(("model", self.builders[task](seed)))
        return Pipeline(steps)
