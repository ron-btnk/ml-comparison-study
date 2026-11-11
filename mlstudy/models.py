"""Model definitions.

A model is described by a small `ModelSpec`: how to build it for each task
type, the hyperparameter grid to search, and whether it needs scaled features.
Everything else (tuning, splitting, scoring) is shared code in evaluate.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .errors import StudyError


@dataclass
class ModelSpec:
    name: str
    # task type -> function(seed) that returns a fresh, untrained estimator.
    # A task missing from this dict means the model sits that track out.
    builders: dict[str, Callable]
    # Hyperparameter grid. One grid, or one per task when the names differ.
    grid: dict
    needs_scaling: bool = False
    grids_by_task: dict[str, dict] = field(default_factory=dict)

    def supports(self, task: str) -> bool:
        return task in self.builders

    def grid_for(self, task: str) -> dict:
        g = self.grids_by_task.get(task, self.grid)
        # Parameters live inside a Pipeline step called "model".
        return {f"model__{k}": v for k, v in g.items()}

    def n_grid_points(self, task: str) -> int:
        return len(ParameterGrid(self.grid_for(task)))

    def pipeline(self, task: str, seed: int) -> Pipeline:
        """imputer -> (scaler) -> model, as ONE object.

        Because the imputer and scaler are inside the pipeline, they are fitted
        on training rows only, in every fold. Scaling the whole dataset before
        splitting would leak test-set statistics into training.
        """
        steps = [("impute", SimpleImputer(strategy="median"))]
        if self.needs_scaling:
            steps.append(("scale", StandardScaler()))
        steps.append(("model", self.builders[task](seed)))
        return Pipeline(steps)


# Filled in by model definitions below (Phase 2).
REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> ModelSpec:
    REGISTRY[spec.name] = spec
    return spec


def get_models(names: list[str]) -> list[ModelSpec]:
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise StudyError(
            f"Unknown model name(s) in config.yaml: {', '.join(unknown)}",
            f"Available models: {', '.join(REGISTRY) or '(none defined yet)'}.",
        )
    return [REGISTRY[n] for n in names]


# Importing the definitions fills REGISTRY. It sits at the bottom because the
# definitions need ModelSpec and register from this file.
from . import model_definitions  # noqa: E402,F401
