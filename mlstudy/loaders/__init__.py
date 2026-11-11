"""Loader registry.

A loader is a small function  f(settings, data_dir) -> Dataset.
`settings` is the dataset's entry in config.yaml. Loaders download their file
into data/ the first time and reuse it afterwards.

To add a dataset: write a loader, decorate it with @loader("name"), and add
an entry to config.yaml. No other code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..dataset import Dataset
from ..errors import StudyError

LOADERS: dict[str, Callable[[dict, Path], Dataset]] = {}


def loader(name: str):
    def wrap(fn):
        LOADERS[name] = fn
        return fn
    return wrap


def load_dataset(name: str, settings: dict, data_dir: Path) -> Dataset:
    key = settings.get("loader", name)
    if key not in LOADERS:
        raise StudyError(
            f"No loader called '{key}' (dataset '{name}' in config.yaml).",
            f"Available loaders: {', '.join(sorted(LOADERS)) or '(none yet)'}.",
        )
    ds = LOADERS[key](settings, data_dir)
    ds.name = name
    return ds
