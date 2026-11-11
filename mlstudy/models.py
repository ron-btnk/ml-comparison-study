"""The registry: every model definition, looked up by name.

The seven definitions live one per file in mlstudy/methods/. Each of those
files exposes its definition as a variable called MODEL. This file collects
them into REGISTRY so the rest of the code can ask for a model by the short
name used in config.yaml.
"""

from __future__ import annotations

from .errors import StudyError
from .methods import ALL_MODELS
from .modelspec import ModelSpec  # noqa: F401  (re-exported for convenience)

REGISTRY: dict[str, ModelSpec] = {spec.name: spec for spec in ALL_MODELS}


def get_models(names: list[str]) -> list[ModelSpec]:
    """The definitions for the model names listed in config.yaml."""
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise StudyError(
            f"Unknown model name(s) in config.yaml: {', '.join(unknown)}",
            f"Available models: {', '.join(REGISTRY)}.",
        )
    return [REGISTRY[n] for n in names]
