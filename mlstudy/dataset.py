"""The standard format every loader returns.

The evaluation code only ever sees a `Dataset`. That is what lets seven models
and a dozen datasets share one framework: a new dataset is just a new small
loader function that fills in this structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .errors import StudyError

TASKS = ("classification", "regression")
SPLITS = ("shuffle", "walk_forward")


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame          # features, all numeric (loaders one-hot encode categories)
    y: pd.Series             # target: class ids 0..k-1, or a number for regression
    task: str                # "classification" or "regression"
    split: str               # "shuffle" or "walk_forward" (rows must be in time order)

    # --- optional extras -------------------------------------------------
    # The target's previous value, known at prediction time. Only time-ordered
    # datasets have one. It powers the "same as yesterday" baseline.
    y_prev: pd.Series | None = None
    # Markets: the class meaning "up", so the majority baseline becomes "always up".
    always_class: int | None = None
    # Rows to drop between train and test in walk-forward splits. Needed when a
    # label looks h days ahead: the last h training labels would otherwise
    # overlap the test period (a form of leakage).
    gap: int = 0
    # Extra per-row columns some metrics need (e.g. the realised return, for
    # profit after trading costs). Never shown to the models.
    extra: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise StudyError(f"Dataset '{self.name}': unknown task '{self.task}'.", f"Use one of {TASKS}.")
        if self.split not in SPLITS:
            raise StudyError(f"Dataset '{self.name}': unknown split '{self.split}'.", f"Use one of {SPLITS}.")
        # Use a plain 0..n-1 index everywhere so positions and labels agree.
        self.X = self.X.reset_index(drop=True)
        self.y = pd.Series(np.asarray(self.y), name="y")
        for attr in ("y_prev", "extra"):
            val = getattr(self, attr)
            if val is not None:
                val = val.reset_index(drop=True)
                setattr(self, attr, val)
                if len(val) != len(self.X):
                    raise StudyError(
                        f"Dataset '{self.name}': '{attr}' has {len(val)} rows but X has {len(self.X)}.",
                        "This is a bug in the loader: every per-row array must have the same length.",
                    )
        if len(self.X) != len(self.y):
            raise StudyError(
                f"Dataset '{self.name}': X has {len(self.X)} rows but y has {len(self.y)}.",
                "This is a bug in the loader: X and y must have the same length.",
            )
        if self.y.isna().any():
            raise StudyError(
                f"Dataset '{self.name}': the target has missing values.",
                "The loader should drop rows without a target.",
            )
        non_numeric = [c for c in self.X.columns if not pd.api.types.is_numeric_dtype(self.X[c])]
        if non_numeric:
            raise StudyError(
                f"Dataset '{self.name}': non-numeric feature columns {non_numeric[:5]}.",
                "The loader should one-hot encode text columns (pd.get_dummies).",
            )

    def take(self, positions) -> "Dataset":
        """A new Dataset holding only the given rows (order preserved)."""
        return Dataset(
            self.name, self.X.iloc[positions], self.y.iloc[positions], self.task, self.split,
            y_prev=None if self.y_prev is None else self.y_prev.iloc[positions],
            always_class=self.always_class, gap=self.gap,
            extra=None if self.extra is None else self.extra.iloc[positions],
        )

    @property
    def n_classes(self) -> int | None:
        return int(self.y.nunique()) if self.task == "classification" else None
