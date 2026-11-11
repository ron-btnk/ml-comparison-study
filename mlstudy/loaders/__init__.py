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

import numpy as np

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
    return _limit_rows(ds, settings)


def _limit_rows(ds: Dataset, settings: dict) -> Dataset:
    """Optional `max_rows` in config.yaml: use only part of a large dataset.

    Some models (SVM above all) get very slow on tens of thousands of rows.
    The subset is chosen once, with a fixed seed, BEFORE any splitting, so
    every model sees exactly the same rows.
    """
    max_rows = settings.get("max_rows")
    if not max_rows or len(ds.X) <= max_rows:
        return ds
    if ds.split == "walk_forward":
        keep = np.arange(len(ds.X) - max_rows, len(ds.X))  # time series: keep the most recent rows, in order
    else:
        rng = np.random.default_rng(settings.get("max_rows_seed", 0))
        keep = np.sort(rng.choice(len(ds.X), size=max_rows, replace=False))
    print(f"    using {max_rows} of {len(ds.X)} rows (max_rows in config.yaml)")
    return ds.take(keep)


# Importing a loader module registers its loaders (bottom of file for the same
# reason as in models.py: the modules need `loader` from here).
from . import daytoday, games, markets, medical  # noqa: E402,F401
